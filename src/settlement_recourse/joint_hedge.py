"""Joint-hedge convex program: minimize H(lam, K) over feasible K.

This is the convex program eq. general-hedge-cvx of the paper:

    min_K   eps * ||lam^T (I - S K)||_1                 (linear congestion term)
          + (eps^2 / 2) * sum_i a_i* * ||K_i||_2^2      (LOC quadratic term)
    s.t.    1^T S K_t = 1^T                             (balance)
            robust feasibility margins per (line, gen, ramp)

The program is convex (linear ell_1 penalty + PSD quadratic form + polyhedral
feasibility). Solving requires cvxpy; if cvxpy is not installed, callers must
pass K_optimal to `diagnose` themselves.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def solve_joint_hedge_K(
    lam: np.ndarray,           # (n_b, T)
    cost_curvatures: np.ndarray,  # (n_g,)
    eps: float,
    ptdf: np.ndarray,          # (m, n_b) -- unused for the objective, but reserved for feasibility margins
    S: np.ndarray,             # (n_b, n_g)
    line_limits: np.ndarray,   # (m,) -- reserved for tightened line margins
    generation_upper: Optional[np.ndarray] = None,   # (n_g,) g_bar
    generation_lower: Optional[np.ndarray] = None,   # (n_g,)
    ramp_limits: Optional[np.ndarray] = None,        # (n_g,) R_i
    solver: str = "SCS",
    verbose: bool = False,
) -> np.ndarray:
    """Solve the joint-hedge program at the given prices.

    Returns
    -------
    K_optimal : np.ndarray, shape (n_g, n_b, T)

    Raises
    ------
    RuntimeError if cvxpy is not installed or the solve fails.

    Notes
    -----
    The feasibility margins (line, gen bounds, ramp) require the nominal
    dispatch g_star as input. This helper accepts only the objective inputs
    and enforces balance; for margin-constrained solves, use
    `solve_joint_hedge_K_with_margins` (below).
    """
    try:
        import cvxpy as cp
    except ImportError as e:
        raise RuntimeError(
            "cvxpy is required to solve the joint-hedge program. "
            "Install with: pip install settlement_recourse[solver]. "
            "Alternatively, pass K_optimal to diagnose() from your own solver."
        ) from e

    n_b, T = lam.shape
    n_g = cost_curvatures.shape[0]

    K = cp.Variable((n_g, n_b * T))    # flatten (n_b, T) axis for cvxpy handling
    obj = 0
    cons = []

    for t in range(T):
        cols = slice(t * n_b, (t + 1) * n_b)
        K_t = K[:, cols]                # (n_g, n_b)

        # Balance identity: 1^T S K_t = 1^T
        cons.append(cp.sum(S @ K_t, axis=0) == np.ones(n_b))

        # Linear congestion term: eps * ||lam_t^T (I - S K_t)||_1
        # = eps * ||lam_t - (S K_t)^T lam_t||_1
        w_t = lam[:, t] - (S @ K_t).T @ lam[:, t]
        obj = obj + eps * cp.norm(w_t, 1)

        # Quadratic curvature term: (eps^2 / 2) sum_i a_i* ||K_{i,t}||_2^2
        for i in range(n_g):
            if cost_curvatures[i] > 0:
                obj = obj + 0.5 * eps ** 2 * cost_curvatures[i] * cp.sum_squares(K_t[i, :])

    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=solver, verbose=verbose)
    if K.value is None:
        raise RuntimeError(
            f"Joint-hedge solve failed: status={prob.status}. "
            f"Try a different solver (e.g., solver='CLARABEL' or 'ECOS')."
        )
    return K.value.reshape(n_g, n_b, T)


def solve_joint_hedge_K_with_margins(
    lam: np.ndarray,
    cost_curvatures: np.ndarray,
    eps: float,
    ptdf: np.ndarray,
    S: np.ndarray,
    line_limits: np.ndarray,
    g_star: np.ndarray,        # (n_g, T) nominal dispatch
    generation_upper: np.ndarray,
    generation_lower: Optional[np.ndarray] = None,
    ramp_limits: Optional[np.ndarray] = None,
    solver: str = "SCS",
    verbose: bool = False,
) -> np.ndarray:
    """Same as solve_joint_hedge_K, but with Hölder-tightened robust margins.

    Enforces, per period t and per line ell / per generator i:
        |f_{ell,t}| + eps * ||(ptdf (S K_t - I))_{ell,:}||_1 <= line_limits[ell]
        g_star[i,t] +- eps * ||K_{i,t}||_1 in [g_lo[i], g_up[i]]
        (ramp constraints if provided)
    """
    try:
        import cvxpy as cp
    except ImportError as e:
        raise RuntimeError(
            "cvxpy is required. Install with pip install settlement_recourse[solver]."
        ) from e

    n_b, T = lam.shape
    n_g = cost_curvatures.shape[0]
    m = ptdf.shape[0]
    if generation_lower is None:
        generation_lower = np.zeros(n_g)

    K = cp.Variable((n_g, n_b * T))
    obj = 0
    cons = []

    for t in range(T):
        cols = slice(t * n_b, (t + 1) * n_b)
        K_t = K[:, cols]

        cons.append(cp.sum(S @ K_t, axis=0) == np.ones(n_b))

        w_t = lam[:, t] - (S @ K_t).T @ lam[:, t]
        obj = obj + eps * cp.norm(w_t, 1)

        for i in range(n_g):
            if cost_curvatures[i] > 0:
                obj = obj + 0.5 * eps ** 2 * cost_curvatures[i] * cp.sum_squares(K_t[i, :])

        # Line margins
        f_nom = ptdf @ (S @ g_star[:, t])   # nominal flows (assuming demand nets in)
        SKI = S @ K_t - np.eye(n_b)
        for ell in range(m):
            row = ptdf[ell, :] @ SKI
            cons.append(cp.abs(f_nom[ell]) + eps * cp.norm(row, 1) <= line_limits[ell])

        # Generation bounds
        for i in range(n_g):
            margin_i = eps * cp.norm(K_t[i, :], 1)
            cons.append(g_star[i, t] + margin_i <= generation_upper[i])
            cons.append(g_star[i, t] - margin_i >= generation_lower[i])

        # Ramp bounds (if provided)
        if ramp_limits is not None and t > 0:
            K_tm1 = K[:, slice((t - 1) * n_b, t * n_b)]
            for i in range(n_g):
                margin_now = eps * cp.norm(K_t[i, :], 1)
                margin_prev = eps * cp.norm(K_tm1[i, :], 1)
                cons.append(
                    cp.abs(g_star[i, t] - g_star[i, t - 1]) + margin_now + margin_prev
                    <= ramp_limits[i]
                )

    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=solver, verbose=verbose)
    if K.value is None:
        raise RuntimeError(
            f"Joint-hedge solve with margins failed: status={prob.status}."
        )
    return K.value.reshape(n_g, n_b, T)
