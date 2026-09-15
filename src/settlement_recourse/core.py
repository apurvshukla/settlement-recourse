"""Aggregate hedge functional H(lam, K) and single-mechanism diagnostic Γ_M.

On the box {|delta_b| <= s_b} the functional of Theorem 1 is, per period,

    H_t(lam, K) = sum_b s_b |w_b|  +  1/2 sum_i a_i* ( sum_b s_b |K_ib| )^2,
    w = lam_t - (S K_t)^T lam_t,

the solvency (linear) and curvature (quadratic) terms.  The curvature term uses
the weighted row l1 norm squared: by Hoelder, max_{|delta_b| <= s_b} |K_i delta|
= sum_b s_b |K_ib|, so a transfer covering the deficit at every realization is
sized by that norm.  A scalar radius eps is the case s_b = eps.

The benchmark K* in Γ_M lives in `joint_hedge.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from settlement_recourse.joint_hedge import (
    margin_residual,
    radii,
    solve_joint_hedge_K,
    solve_joint_hedge_K_matched,
)


def support_function_box(w: np.ndarray, eps: float) -> float:
    """sigma_E(w) for E = {delta: ||delta||_inf <= eps}. sigma_E(w) = eps * ||w||_1.

    For polyhedral E, replace with the appropriate support function.
    """
    return float(eps * np.sum(np.abs(w)))


def evaluate_H(
    lam: np.ndarray,              # (n_b, T) nodal prices
    K: np.ndarray,                # (n_g, n_b, T) affine recourse
    cost_curvatures: np.ndarray,  # (n_g,) a_i* = C_i''(g_i*)
    eps: Optional[float] = None,  # scalar radius: s_b = eps for every bus
    S: Optional[np.ndarray] = None,  # (n_b, n_g) bus-generator map
    *,
    unc_scale: Optional[np.ndarray] = None,  # (n_b,) per-bus radii; overrides eps
) -> dict:
    """Evaluate H(lam, K) and its solvency/curvature decomposition.

    Returns
    -------
    dict with keys:
        linear, solvency    : sum_t sum_b s_b |w_b|
        quadratic, curvature: sum_t 1/2 sum_i a_i* (sum_b s_b |K_ib|)^2
        total               : linear + quadratic
        per_gen_quadratic   : (n_g,) each generator's share of the curvature term
        per_period          : list of (linear, quadratic), one per t
    """
    if S is None:
        raise ValueError("S (n_b, n_g) bus-generator map is required.")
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
    if eps is not None and eps < 0:
        raise ValueError("eps (uncertainty radius) must be >= 0.")
    s = radii(n_b, eps, unc_scale)

    linear = 0.0
    quadratic = 0.0
    per_gen_quad = np.zeros(n_g)
    per_period = []
    for t in range(T):
        w_t = lam[:, t] - (S @ K[:, :, t]).T @ lam[:, t]
        lin_t = float(np.sum(s * np.abs(w_t)))
        row = np.abs(K[:, :, t]) @ s                        # sum_b s_b |K_ib|
        contrib = 0.5 * cost_curvatures * row ** 2
        quad_t = float(contrib.sum())
        per_gen_quad += contrib
        linear += lin_t
        quadratic += quad_t
        per_period.append((lin_t, quad_t))
    return {
        "linear": linear,
        "quadratic": quadratic,
        "solvency": linear,
        "curvature": quadratic,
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
    benchmark : str
        'matched' (K* held to the mechanism's robust margins -- the coordination
        gap), 'balance_only' (relaxed; overstates Γ), or 'supplied' (K_optimal
        passed in by the caller).
    margin_residual : float or None
        Largest violation of the matched constraints by the mechanism's own K
        (None when no matched constraint set was given).
    """

    gamma: float
    delta_settlement: float
    H_mechanism: dict
    H_optimal: dict
    K_optimal: np.ndarray
    diagnostic_gens: list = field(default_factory=list)
    benchmark: str = "matched"
    margin_residual: Optional[float] = None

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
        bench = {"matched": "held to the mechanism's robust margins",
                 "balance_only": "BALANCE ONLY -- relaxed, overstates Γ",
                 "supplied": "supplied by caller"}.get(self.benchmark, self.benchmark)
        return (
            f"Benchmark : {bench}\n"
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
            "benchmark": self.benchmark,
            "margin_residual": self.margin_residual,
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
    eps: Optional[float],
    ptdf: np.ndarray,
    S: np.ndarray,
    line_limits: np.ndarray,
    K_optimal: Optional[np.ndarray] = None,
    diagnostic_gen_cutoff: float = 0.1,
    *,
    unc_scale: Optional[np.ndarray] = None,
    g_star: Optional[np.ndarray] = None,
    generation_upper: Optional[np.ndarray] = None,
    generation_lower: Optional[np.ndarray] = None,
    ramp_limits: Optional[np.ndarray] = None,
    g_prev: Optional[np.ndarray] = None,
    g_initial: Optional[np.ndarray] = None,
    flows: Optional[np.ndarray] = None,
    demand: Optional[np.ndarray] = None,
    benchmark: str = "matched",
    feasibility_tol: float = 1e-5,
    cascade=None,
) -> DiagnosticResult:
    """Compute Γ_M and Δ_settlement for a mechanism operating at (lam, K).

    Γ_M compares the mechanism's recourse against the minimizer K* of the
    aggregate hedge cost over the recourse the mechanism was itself allowed
    to use: balance plus its robust generation, ramp and line margins at its
    nominal dispatch (``benchmark='matched'``, the default).  That needs the
    dispatch context -- ``g_star``, ``generation_upper``, and ``flows`` or
    ``demand``; ``ramp_limits`` with ``g_prev``/``g_initial`` add the ramp rows.

    Before solving, the mechanism's own K is checked against those constraints.
    If it violates them by more than ``feasibility_tol`` the constraint set does
    not describe the mechanism, Γ would be meaningless, and a ValueError is
    raised.

    ``benchmark='balance_only'`` drops the margins.  It is kept for comparison
    only: the unconstrained K* uses participation factors the mechanism may not
    use and overstates Γ, by one to two orders of magnitude on the IEEE cases.

    Parameters
    ----------
    lam : (n_b, T) mechanism's nodal prices.
    K   : (n_g, n_b, T) mechanism's affine recourse.
    cost_curvatures : (n_g,) local cost curvatures a_i* = C_i''(g_i*).
    eps : scalar uncertainty radius, or None when ``unc_scale`` is given.
    ptdf : (m, n_b) PTDF matrix.
    S    : (n_b, n_g) bus-generator map.
    line_limits : (m,) line thermal limits.
    K_optimal : optional precomputed benchmark (n_g, n_b, T).  The caller then
        owns its optimality; with a matched constraint set it is still checked
        for feasibility, and Γ >= 1 is still enforced.
    unc_scale : (n_b,) per-bus radii s_b; overrides ``eps``.
    g_star, generation_upper, generation_lower, ramp_limits, g_prev, g_initial,
    flows, demand : the mechanism's dispatch context; see
        ``joint_hedge.solve_joint_hedge_K_matched``.
    benchmark : 'matched' (default) or 'balance_only'.
    feasibility_tol : relative tolerance for the constraint checks.
    cascade : optional solver cascade, a sequence of (solver, options) pairs.

    Returns
    -------
    DiagnosticResult
    """
    from settlement_recourse.joint_hedge import DEFAULT_CASCADE
    cascade = DEFAULT_CASCADE if cascade is None else cascade
    if benchmark not in ("matched", "balance_only"):
        raise ValueError("benchmark must be 'matched' or 'balance_only'.")

    ctx = dict(eps=eps, unc_scale=unc_scale, generation_lower=generation_lower,
               ramp_limits=ramp_limits, g_prev=g_prev, g_initial=g_initial,
               flows=flows, demand=demand)
    residual = None
    if benchmark == "matched":
        missing = [n for n, v in (("g_star", g_star), ("generation_upper", generation_upper))
                   if v is None]
        if flows is None and demand is None:
            missing.append("flows or demand")
        if missing:
            raise ValueError(
                "The matched benchmark needs the mechanism's dispatch context; missing: "
                + ", ".join(missing) + ". Without it K* could use recourse the mechanism "
                "may not, which overstates Γ. Pass benchmark='balance_only' to compute "
                "the relaxed value explicitly."
            )
        res = margin_residual(K, S, ptdf, line_limits, g_star, generation_upper, **ctx)
        residual = res["max"]
        if residual > feasibility_tol:
            worst = max((k for k in res if k != "max"), key=res.get)
            raise ValueError(
                f"The mechanism's own K violates the supplied margins (worst: {worst}, "
                f"{residual:.2e} > {feasibility_tol:.0e}). The constraint set does not "
                f"describe this mechanism, so a benchmark built on it would not contain "
                f"K and Γ would be meaningless."
            )

    if K_optimal is None:
        if benchmark == "matched":
            K_optimal = solve_joint_hedge_K_matched(
                lam, cost_curvatures, S, ptdf, line_limits, g_star, generation_upper,
                cascade=cascade, **ctx)
            res_opt = margin_residual(K_optimal, S, ptdf, line_limits, g_star,
                                      generation_upper, **ctx)["max"]
            if res_opt > feasibility_tol:
                raise RuntimeError(
                    f"The solver's K* violates the margins by {res_opt:.2e}; an "
                    f"infeasible K* can lower H(K*) and inflate Γ, so none is reported."
                )
        else:
            K_optimal = solve_joint_hedge_K(lam, cost_curvatures, S, eps=eps,
                                            unc_scale=unc_scale, cascade=cascade)
        used = benchmark
    else:
        if benchmark == "matched":
            res_opt = margin_residual(K_optimal, S, ptdf, line_limits, g_star,
                                      generation_upper, **ctx)["max"]
            if res_opt > feasibility_tol:
                raise ValueError(
                    f"The supplied K_optimal violates the margins by {res_opt:.2e}.")
        used = "supplied"

    H_M = evaluate_H(lam, K, cost_curvatures, eps, S, unc_scale=unc_scale)
    H_opt = evaluate_H(lam, K_optimal, cost_curvatures, eps, S, unc_scale=unc_scale)
    denom = max(H_opt["total"], 1e-12)
    gamma = H_M["total"] / denom
    # K_M lies in the benchmark's feasible set, so H(lam, K*) <= H(lam, K_M) and
    # Γ >= 1 by construction.  Below 1 the benchmark is not optimal; report
    # nothing rather than a number that cannot be right.
    if gamma < 1.0 - 1e-6:
        raise RuntimeError(
            f"Gamma = {gamma:.6f} < 1, which is impossible when the benchmark is "
            f"solved to optimality over a set containing K_M. The benchmark K* is "
            f"not optimal for the functional being scored."
        )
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
        benchmark=used,
        margin_residual=residual,
    )
