"""The joint-hedge benchmark K*: the minimizer of the aggregate hedge cost H(lam, .).

Gamma_M = H(lam_M, K_M) / H(lam_M, K*) is only meaningful when K* ranges over
the recourse the mechanism itself was allowed to use.  Two feasible sets are
provided:

``solve_joint_hedge_K_matched``
    Balance plus the mechanism's own robust generation, ramp and line margins,
    evaluated at the mechanism's nominal dispatch.  This is the benchmark in
    the definition of Gamma, and the default used by ``diagnose``.

``solve_joint_hedge_K``
    Balance only.  Kept for comparison.  It lets K* use participation factors
    that violate the margins, which on the IEEE test cases overstates Gamma by
    one to two orders of magnitude (the unconstrained K* drives the solvency
    term to zero).  Do not report it as the coordination gap.

Both minimize the functional that ``core.evaluate_H`` scores, per period,

    H_t(K) = sum_b s_b |w_b|  +  1/2 sum_i a_i ( sum_b s_b |K_ib| )^2,
    w      = lam_t - (S K)^T lam_t,

on the box {|delta_b| <= s_b}.  A scalar radius eps is the special case
s_b = eps.  Both separate by period.

Solver notes.  At a robust dispatch the mechanism's own K typically sits on
the boundary of every margin family, which makes the matched feasible set
thin and degenerate.  Gurobi's simplex solves it reliably; interior-point
solvers at default settings stop at ``optimal_inaccurate``.  The default
cascade is Gurobi simplex, then CLARABEL with tightened tolerances (agrees with
Gurobi to ~1e-4 relative on the IEEE cases); only a status of ``optimal`` is
accepted, and the returned K* is checked against the constraints.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

_CLARABEL_TUNED = {
    "tol_gap_abs": 1e-7, "tol_gap_rel": 1e-7, "tol_feas": 1e-7,
    "max_iter": 500, "static_regularization_constant": 1e-7,
}
DEFAULT_CASCADE = (
    ("GUROBI", {"Method": 1}),          # dual simplex
    ("GUROBI", {"Method": 0}),          # primal simplex
    ("CLARABEL", _CLARABEL_TUNED),      # open-source fallback
)


def _require_cvxpy():
    try:
        import cvxpy as cp
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "cvxpy is required to solve for K*. Install with "
            "`pip install settlement_recourse[solver]`, or pass K_optimal to "
            "diagnose() from your own solver."
        ) from e
    return cp


def radii(n_b: int, eps: Optional[float] = None,
          unc_scale: Optional[np.ndarray] = None) -> np.ndarray:
    """Per-bus uncertainty radii s_b.  ``unc_scale`` wins over scalar ``eps``."""
    if unc_scale is not None:
        s = np.asarray(unc_scale, float).reshape(-1)
        if s.shape != (n_b,):
            raise ValueError(f"unc_scale must have shape ({n_b},); got {s.shape}")
    elif eps is not None:
        s = np.full(n_b, float(eps))
    else:
        raise ValueError("Give the uncertainty set: a scalar eps or a per-bus unc_scale.")
    if np.any(s < 0):
        raise ValueError("uncertainty radii must be >= 0.")
    return s


def _period_problem(cp, lam_t, S, s, a):
    """Variables, objective and balance/epigraph constraints for one period."""
    n_b = lam_t.shape[0]
    n_g = S.shape[1]
    K = cp.Variable((n_g, n_b))
    Y = cp.Variable((n_g, n_b), nonneg=True)        # |K| weighted by s
    r = cp.Variable(n_g)                            # weighted row l1 norm
    W = cp.Variable(n_b, nonneg=True)               # |w|
    w = lam_t - K.T @ (S.T @ lam_t)
    scale = max(1.0, float(np.sum(s * np.abs(lam_t))))   # conditioning only
    obj = (s @ W + 0.5 * cp.sum(cp.multiply(a, cp.square(r)))) / scale
    cons = [
        cp.sum(S @ K, axis=0) == np.ones(n_b),      # balance 1^T S K = 1^T
        cp.multiply(K, s[None, :]) <= Y, -cp.multiply(K, s[None, :]) <= Y,
        r == cp.sum(Y, axis=1),
        w <= W, -w <= W,
    ]
    return K, r, obj, cons


def _solve(cp, prob, K, label, cascade):
    tried = []
    for solver, opts in cascade:
        if solver not in cp.installed_solvers():
            continue
        try:
            prob.solve(solver=solver, **opts)
        except Exception as e:  # solver-specific failures: try the next one
            tried.append(f"{solver}:{type(e).__name__}")
            continue
        tried.append(f"{solver}:{prob.status}")
        if K.value is not None and prob.status == "optimal":
            return np.asarray(K.value, float)
    raise RuntimeError(
        f"{label}: no solver returned status 'optimal' ({', '.join(tried) or 'none installed'}). "
        "A non-optimal K* makes Gamma unreliable in an unknown direction, so none is returned."
    )


def solve_joint_hedge_K(
    lam: np.ndarray,
    cost_curvatures: np.ndarray,
    S: np.ndarray,
    *,
    eps: Optional[float] = None,
    unc_scale: Optional[np.ndarray] = None,
    cascade: Sequence = DEFAULT_CASCADE,
    ptdf: Optional[np.ndarray] = None,          # accepted for backward compatibility; unused
    line_limits: Optional[np.ndarray] = None,   # accepted for backward compatibility; unused
) -> np.ndarray:
    """K* over the balance polytope alone -- the relaxed benchmark.

    Returns K* with shape (n_g, n_b, T).  See the module docstring for why this
    overstates Gamma; use ``solve_joint_hedge_K_matched`` for the coordination gap.
    """
    cp = _require_cvxpy()
    lam = np.asarray(lam, float)
    n_b, T = lam.shape
    S = np.asarray(S, float)
    a = np.asarray(cost_curvatures, float)
    s = radii(n_b, eps, unc_scale)
    out = np.zeros((S.shape[1], n_b, T))
    for t in range(T):
        K, _, obj, cons = _period_problem(cp, lam[:, t], S, s, a)
        out[:, :, t] = _solve(cp, cp.Problem(cp.Minimize(obj), cons), K,
                              f"balance-only benchmark, period {t}", cascade)
    return out


def _nominal_flows(ptdf, S, g_star, flows, demand):
    if flows is not None:
        return np.asarray(flows, float)
    if demand is None:
        raise ValueError(
            "The line margins need the mechanism's nominal flows: pass `flows` (m, T), "
            "or `demand` (n_b, T) to compute them as ptdf @ (S g* - d)."
        )
    return np.asarray(ptdf, float) @ (np.asarray(S, float) @ g_star - np.asarray(demand, float))


def _previous_output(g_star, g_prev, g_initial, t):
    """Output the ramp margin is measured from in period t (None: no ramp row)."""
    if g_prev is not None:
        return np.asarray(g_prev, float)[:, t]
    if t > 0:
        return g_star[:, t - 1]
    return None if g_initial is None else np.asarray(g_initial, float)


def solve_joint_hedge_K_matched(
    lam: np.ndarray,
    cost_curvatures: np.ndarray,
    S: np.ndarray,
    ptdf: np.ndarray,
    line_limits: np.ndarray,
    g_star: np.ndarray,
    generation_upper: np.ndarray,
    *,
    eps: Optional[float] = None,
    unc_scale: Optional[np.ndarray] = None,
    generation_lower: Optional[np.ndarray] = None,
    ramp_limits: Optional[np.ndarray] = None,
    g_prev: Optional[np.ndarray] = None,
    g_initial: Optional[np.ndarray] = None,
    flows: Optional[np.ndarray] = None,
    demand: Optional[np.ndarray] = None,
    cascade: Sequence = DEFAULT_CASCADE,
) -> np.ndarray:
    """K* over balance and the mechanism's robust margins at its nominal dispatch.

    Per period t, with row norm r_i = sum_b s_b |K_ib| and nominal (g*, f, g_prev):

        generation   g*_i - r_i >= g_lo_i ,   g*_i + r_i <= g_up_i
        ramp         |g*_i - g_prev_i| + r_i <= R_i          (current-period margin)
        lines        |f_l| + sum_b s_b |[ptdf (S K - I)]_lb| <= F_l

    These are the robust constraints of IR-AD(W=1).  A code with a different
    constraint set needs a different benchmark; ``diagnose`` checks that the
    mechanism's own K satisfies these constraints and refuses to report Gamma
    if it does not.

    Parameters
    ----------
    g_star : (n_g, T) nominal dispatch.
    flows : (m, T) nominal line flows of the mechanism (preferred); otherwise
        computed from ``demand`` as ptdf @ (S g* - d).
    g_prev : (n_g, T) output the ramp margin is measured from in each period.
        Defaults to g_star[:, t-1], and to ``g_initial`` (or no ramp row) at t = 0.

    Returns
    -------
    K* : (n_g, n_b, T)
    """
    cp = _require_cvxpy()
    lam = np.asarray(lam, float)
    n_b, T = lam.shape
    S = np.asarray(S, float)
    n_g = S.shape[1]
    ptdf = np.asarray(ptdf, float)
    F = np.asarray(line_limits, float)
    g_star = np.asarray(g_star, float)
    a = np.asarray(cost_curvatures, float)
    s = radii(n_b, eps, unc_scale)
    g_up = np.asarray(generation_upper, float)
    g_lo = np.zeros(n_g) if generation_lower is None else np.asarray(generation_lower, float)
    f_nom = _nominal_flows(ptdf, S, g_star, flows, demand)
    HS_const = ptdf @ S                               # (m, n_g)

    out = np.zeros((n_g, n_b, T))
    for t in range(T):
        K, r, obj, cons = _period_problem(cp, lam[:, t], S, s, a)
        g = g_star[:, t]
        cons += [g - r >= g_lo, g + r <= g_up]
        gp = _previous_output(g_star, g_prev, g_initial, t)
        if ramp_limits is not None and gp is not None:
            R = np.asarray(ramp_limits, float)
            cons += [g - gp + r <= R, gp - g + r <= R]
        HS = HS_const @ K - ptdf                      # (m, n_b)
        Z = cp.Variable(HS.shape, nonneg=True)
        cons += [cp.multiply(HS, s[None, :]) <= Z, -cp.multiply(HS, s[None, :]) <= Z]
        lrow = cp.sum(Z, axis=1)
        cons += [f_nom[:, t] + lrow <= F, -f_nom[:, t] + lrow <= F]
        out[:, :, t] = _solve(cp, cp.Problem(cp.Minimize(obj), cons), K,
                              f"matched benchmark, period {t}", cascade)
    return out


def margin_residual(
    K: np.ndarray,
    S: np.ndarray,
    ptdf: np.ndarray,
    line_limits: np.ndarray,
    g_star: np.ndarray,
    generation_upper: np.ndarray,
    *,
    eps: Optional[float] = None,
    unc_scale: Optional[np.ndarray] = None,
    generation_lower: Optional[np.ndarray] = None,
    ramp_limits: Optional[np.ndarray] = None,
    g_prev: Optional[np.ndarray] = None,
    g_initial: Optional[np.ndarray] = None,
    flows: Optional[np.ndarray] = None,
    demand: Optional[np.ndarray] = None,
) -> dict:
    """Largest violation of the matched constraints by a recourse K (n_g, n_b, T).

    Violations are relative to the largest limit in each family; balance is
    absolute.  Returns {'balance', 'generation', 'ramp', 'line', 'max'}.
    """
    K = np.asarray(K, float)
    n_g, n_b, T = K.shape
    S = np.asarray(S, float)
    ptdf = np.asarray(ptdf, float)
    F = np.asarray(line_limits, float)
    g_star = np.asarray(g_star, float)
    s = radii(n_b, eps, unc_scale)
    g_up = np.asarray(generation_upper, float)
    g_lo = np.zeros(n_g) if generation_lower is None else np.asarray(generation_lower, float)
    f_nom = _nominal_flows(ptdf, S, g_star, flows, demand)
    v = {"balance": 0.0, "generation": 0.0, "ramp": 0.0, "line": 0.0}
    for t in range(T):
        Kt = K[:, :, t]
        r = np.abs(Kt) @ s
        g = g_star[:, t]
        v["balance"] = max(v["balance"], float(np.abs((S @ Kt).sum(axis=0) - 1).max()))
        gen = max(float(np.max(g_lo - (g - r))), float(np.max(g + r - g_up)))
        v["generation"] = max(v["generation"], max(gen, 0.0) / max(float(g_up.max()), 1.0))
        gp = _previous_output(g_star, g_prev, g_initial, t)
        if ramp_limits is not None and gp is not None:
            R = np.asarray(ramp_limits, float)
            ramp = float(np.max(np.abs(g - gp) + r - R))
            v["ramp"] = max(v["ramp"], max(ramp, 0.0) / max(float(R.max()), 1.0))
        lrow = np.abs((ptdf @ S @ Kt - ptdf) * s[None, :]).sum(axis=1)
        line = float(np.max(np.abs(f_nom[:, t]) + lrow - F))
        v["line"] = max(v["line"], max(line, 0.0) / max(float(F.max()), 1.0))
    v["max"] = max(v.values())
    return v
