"""Aggregate hedge functional H(lam, K) and single-mechanism diagnostic Γ_M.

The functional is
    H(lam, K) = sigma_E(lam) + (1/2) eps^2 * sum_i a_i* ||K_i||_2^2 + o(eps^2)
where the two terms are the ISO-solvency (linear) and LOC (quadratic) hedges
respectively. This module implements evaluation of H and the single-mechanism
diagnostic; the joint-hedge convex program itself lives in `joint_hedge.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from settlement_recourse.joint_hedge import solve_joint_hedge_K


def support_function_box(w: np.ndarray, eps: float) -> float:
    """sigma_E(w) for E = {delta: ||delta||_inf <= eps}. sigma_E(w) = eps * ||w||_1.

    For polyhedral E, replace with the appropriate support function.
    """
    return float(eps * np.sum(np.abs(w)))


def evaluate_H(
    lam: np.ndarray,           # (n_b, T) nodal prices
    K: np.ndarray,             # (n_g, n_b, T) affine recourse
    cost_curvatures: np.ndarray,  # (n_g,) a_i* = C_i''(g_i*)
    eps: float,                # uncertainty radius (same units as delta)
    S: np.ndarray,             # (n_b, n_g) bus-generator map
) -> dict:
    """Evaluate H(lam, K) and return its linear/quadratic decomposition.

    Returns
    -------
    dict with keys:
        linear    : sigma_E(lam) contribution, summed over time
        quadratic : (1/2) eps^2 sum_i a_i* ||K_i||_2^2, summed over time
        total     : linear + quadratic
        per_gen_quadratic : (n_g,) contribution of each generator to LOC
        per_period : list of (linear, quadratic) tuples, one per t
    """
    if K.ndim != 3:
        raise ValueError(f"K must have shape (n_g, n_b, T); got shape {K.shape}")
    if lam.ndim != 2:
        raise ValueError(f"lam must have shape (n_b, T); got shape {lam.shape}")

    n_g, n_b, T = K.shape
    if lam.shape != (n_b, T):
        raise ValueError(
            f"Shape mismatch: lam is {lam.shape}, K implies (n_b={n_b}, T={T})"
        )
    if S.shape != (n_b, n_g):
        raise ValueError(f"S must have shape (n_b, n_g) = ({n_b}, {n_g}); got {S.shape}")
    if cost_curvatures.shape != (n_g,):
        raise ValueError(
            f"cost_curvatures must have shape (n_g,) = ({n_g},); got {cost_curvatures.shape}"
        )
    if np.any(cost_curvatures < 0):
        raise ValueError("cost_curvatures must be nonneg (a_i* = C_i''(g_i*) >= 0).")
    if eps < 0:
        raise ValueError("eps (uncertainty radius) must be >= 0.")

    linear = 0.0
    quadratic = 0.0
    per_gen_quad = np.zeros(n_g)
    per_period = []
    for t in range(T):
        # Linear term: sigma_E of the ISO's ex-post energy-surplus perturbation.
        # For box uncertainty this is eps * ||lam_t - (S K_t)^T lam_t||_1.
        w_t = lam[:, t] - (S @ K[:, :, t]).T @ lam[:, t]
        lin_t = support_function_box(w_t, eps)
        # Quadratic term: (eps^2/2) * sum_i a_i* * ||K_{i,t}||_2^2 (row 2-norm squared)
        quad_t = 0.0
        for i in range(n_g):
            contrib = 0.5 * eps ** 2 * cost_curvatures[i] * float(K[i, :, t] @ K[i, :, t])
            quad_t += contrib
            per_gen_quad[i] += contrib
        linear += lin_t
        quadratic += quad_t
        per_period.append((lin_t, quad_t))
    return {
        "linear": linear,
        "quadratic": quadratic,
        "total": linear + quadratic,
        "per_gen_quadratic": per_gen_quad,
        "per_period": per_period,
    }


@dataclass
class DiagnosticResult:
    """Result of a single-mechanism Γ diagnostic.

    Attributes
    ----------
    gamma : float
        Γ_M = H(lam_M, K_M) / H(lam_M, K_M*), >= 1 with equality iff K_M solves
        the joint-hedge program at lam_M.
    delta_settlement : float
        Absolute settlement gap H(lam_M, K_M) - H(lam_M, K_M*) in $ or MW*price units.
    H_mechanism : dict
        Decomposition of H at (lam_M, K_M).
    H_optimal : dict
        Decomposition of H at (lam_M, K_M*).
    K_optimal : np.ndarray
        The joint-hedge-optimal K used as the benchmark.
    diagnostic_gens : list[int]
        Indices of generators contributing most to the settlement gap (top decile).
    """

    gamma: float
    delta_settlement: float
    H_mechanism: dict
    H_optimal: dict
    K_optimal: np.ndarray
    diagnostic_gens: list = field(default_factory=list)

    def report(self, mechanism_name: str = "mechanism") -> str:
        """Human-readable summary."""
        gap_gen_str = (
            f"top-contributing generators: {self.diagnostic_gens}"
            if self.diagnostic_gens
            else "no generator concentration"
        )
        if self.gamma < 1.001:
            verdict = f"{mechanism_name}'s K-selection is joint-hedge-optimal."
        elif self.gamma < 1.05:
            verdict = f"{mechanism_name}'s K-selection is near-optimal (gap < 5%)."
        elif self.gamma < 1.20:
            verdict = f"{mechanism_name}'s K-selection has moderate settlement gap; {gap_gen_str}."
        else:
            verdict = f"{mechanism_name}'s K-selection has large settlement gap ({(self.gamma - 1) * 100:.1f}%); {gap_gen_str}."
        return (
            f"Γ         : {self.gamma:.4f}\n"
            f"Δ_settle  : {self.delta_settlement:.2f}\n"
            f"H_M       : linear={self.H_mechanism['linear']:.2f}  "
            f"quadratic={self.H_mechanism['quadratic']:.2f}\n"
            f"H_opt     : linear={self.H_optimal['linear']:.2f}  "
            f"quadratic={self.H_optimal['quadratic']:.2f}\n"
            f"Verdict   : {verdict}"
        )

    def to_dict(self) -> dict:
        """Serializable form (K arrays are converted to lists)."""
        return {
            "gamma": self.gamma,
            "delta_settlement": self.delta_settlement,
            "H_mechanism": {k: v for k, v in self.H_mechanism.items() if not isinstance(v, np.ndarray)},
            "H_optimal": {k: v for k, v in self.H_optimal.items() if not isinstance(v, np.ndarray)},
            "K_optimal": self.K_optimal.tolist(),
            "diagnostic_gens": self.diagnostic_gens,
        }


def diagnose(
    lam: np.ndarray,
    K: np.ndarray,
    cost_curvatures: np.ndarray,
    eps: float,
    ptdf: np.ndarray,
    S: np.ndarray,
    line_limits: np.ndarray,
    K_optimal: Optional[np.ndarray] = None,
    diagnostic_gen_cutoff: float = 0.1,
) -> DiagnosticResult:
    """Compute Γ_M and Δ_settlement for a mechanism operating at (lam, K).

    If `K_optimal` is not provided, this solves the joint-hedge convex program
    at the mechanism's `lam` to obtain the benchmark K*. Solving requires cvxpy;
    to skip the solve, pass `K_optimal` obtained from your own solver.

    Parameters
    ----------
    lam : (n_b, T) mechanism's nodal prices.
    K   : (n_g, n_b, T) mechanism's affine recourse.
    cost_curvatures : (n_g,) local cost curvatures a_i* = C_i''(g_i*).
    eps : uncertainty radius (same units as delta).
    ptdf : (m, n_b) PTDF matrix.
    S    : (n_b, n_g) bus-generator map.
    line_limits : (m,) line thermal limits.
    K_optimal : optional (n_g, n_b, T) precomputed joint-hedge-optimal K.
    diagnostic_gen_cutoff : fraction of total LOC gap above which a gen is flagged.

    Returns
    -------
    DiagnosticResult
    """
    if K_optimal is None:
        K_optimal = solve_joint_hedge_K(
            lam=lam,
            cost_curvatures=cost_curvatures,
            eps=eps,
            ptdf=ptdf,
            S=S,
            line_limits=line_limits,
        )
    H_M = evaluate_H(lam, K, cost_curvatures, eps, S)
    H_opt = evaluate_H(lam, K_optimal, cost_curvatures, eps, S)
    denom = max(H_opt["total"], 1e-12)
    gamma = H_M["total"] / denom
    delta = H_M["total"] - H_opt["total"]

    # Identify which generators contribute most to the settlement gap.
    gap_per_gen = H_M["per_gen_quadratic"] - H_opt["per_gen_quadratic"]
    total_gap = float(np.abs(gap_per_gen).sum())
    diagnostic_gens = []
    if total_gap > 0:
        threshold = diagnostic_gen_cutoff * total_gap
        diagnostic_gens = [
            int(i) for i, g in enumerate(gap_per_gen) if abs(g) > threshold
        ]

    return DiagnosticResult(
        gamma=gamma,
        delta_settlement=delta,
        H_mechanism=H_M,
        H_optimal=H_opt,
        K_optimal=K_optimal,
        diagnostic_gens=diagnostic_gens,
    )
