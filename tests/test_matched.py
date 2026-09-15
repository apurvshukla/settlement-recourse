"""The matched benchmark: K* held to the mechanism's own robust margins.

These tests are written to fail on a wrong benchmark, not merely to exercise
the code: Γ >= 1 must hold without being handed K* by the test, the matched
benchmark can never beat the balance-only one, and a mechanism whose own
recourse violates the declared margins must be refused.
"""
from pathlib import Path

import numpy as np
import pytest

from settlement_recourse import diagnose, margin_residual
from settlement_recourse.joint_hedge import (
    solve_joint_hedge_K,
    solve_joint_hedge_K_matched,
)

cp = pytest.importorskip("cvxpy")
if not {"GUROBI", "CLARABEL"} & set(cp.installed_solvers()):
    pytest.skip("needs GUROBI or CLARABEL", allow_module_level=True)

DATA = Path(__file__).parent / "data"


def _ring_case():
    """4-bus ring, 3 generators, 2 periods, non-uniform prices, feasible K_M."""
    n_b, n_g, T = 4, 3, 2
    lines = [(0, 1), (1, 2), (2, 3), (3, 0)]
    x = np.array([0.1, 0.2, 0.15, 0.25])
    A = np.zeros((len(lines), n_b))
    for l, (i, j) in enumerate(lines):
        A[l, i], A[l, j] = 1.0, -1.0
    Ar, Bd = A[:, 1:], np.diag(1 / x)                  # slack = bus 0
    ptdf = np.zeros((len(lines), n_b))
    ptdf[:, 1:] = Bd @ Ar @ np.linalg.inv(Ar.T @ Bd @ Ar)
    S = np.zeros((n_b, n_g))
    for g, b in enumerate([0, 1, 2]):
        S[b, g] = 1.0
    demand = np.array([[0.0, 0.0], [20.0, 22.0], [30.0, 28.0], [50.0, 55.0]])
    g_star = np.array([[40.0, 45.0], [30.0, 32.0], [30.0, 28.0]])
    lam = np.array([[20.0, 21.0], [25.0, 24.0], [30.0, 33.0], [40.0, 45.0]])
    pmax = np.array([80.0, 60.0, 60.0])
    ramp = np.array([20.0, 20.0, 20.0])
    s = np.full(n_b, 2.0)
    a = np.array([0.02, 0.05, 0.10])
    share = pmax / pmax.sum()
    K = np.repeat(np.repeat(share[:, None], n_b, axis=1)[:, :, None], T, axis=2)
    flows = ptdf @ (S @ g_star - demand)
    # line limits: K_M's worst-case flow plus headroom, so K_M is feasible but not pinned
    lrow = np.array([np.abs((ptdf @ S @ K[:, :, t] - ptdf) * s[None, :]).sum(axis=1)
                     for t in range(T)]).T
    line_limits = (np.abs(flows) + lrow).max(axis=1) + 5.0
    return dict(lam=lam, K=K, cost_curvatures=a, eps=None, unc_scale=s, ptdf=ptdf, S=S,
                line_limits=line_limits, g_star=g_star, flows=flows,
                generation_upper=pmax, ramp_limits=ramp, g_initial=g_star[:, 0] - 5.0)


def _ctx(case):
    return {k: v for k, v in case.items() if k not in ("lam", "K")}


class TestMatchedBenchmark:
    def test_mechanism_is_feasible_for_its_own_margins(self):
        c = _ring_case()
        res = margin_residual(c["K"], c["S"], c["ptdf"], c["line_limits"], c["g_star"],
                              c["generation_upper"], unc_scale=c["unc_scale"],
                              ramp_limits=c["ramp_limits"], g_initial=c["g_initial"],
                              flows=c["flows"])
        assert res["max"] <= 1e-9

    def test_gamma_at_least_one_without_help(self):
        """diagnose() solves K* itself; nothing hands it the answer."""
        c = _ring_case()
        d = diagnose(**c)
        assert d.benchmark == "matched"
        assert d.gamma >= 1.0 - 1e-6
        assert d.margin_residual <= 1e-9

    def test_matched_benchmark_never_beats_balance_only(self):
        c = _ring_case()
        m = diagnose(**c)
        u = diagnose(**c, benchmark="balance_only")
        assert m.H_optimal["total"] >= u.H_optimal["total"] * (1 - 1e-6)
        assert u.gamma >= m.gamma * (1 - 1e-6)
        assert u.benchmark == "balance_only"

    def test_matched_optimum_scores_gamma_one(self):
        """Feed the matched K* back in as the mechanism: diagnose re-solves and must agree."""
        c = _ring_case()
        K_star = solve_joint_hedge_K_matched(
            c["lam"], c["cost_curvatures"], c["S"], c["ptdf"], c["line_limits"],
            c["g_star"], c["generation_upper"], unc_scale=c["unc_scale"],
            ramp_limits=c["ramp_limits"], g_initial=c["g_initial"], flows=c["flows"])
        d = diagnose(**{**c, "K": K_star})
        assert d.gamma == pytest.approx(1.0, abs=1e-3)

    def test_rejects_missing_dispatch_context(self):
        c = _ring_case()
        bare = {k: v for k, v in c.items() if k not in ("g_star", "flows", "generation_upper")}
        with pytest.raises(ValueError, match="balance_only"):
            diagnose(**bare)

    def test_rejects_mechanism_outside_declared_margins(self):
        c = _ring_case()
        c["generation_upper"] = c["g_star"].max(axis=1)      # no room for any recourse
        with pytest.raises(ValueError, match="violates the supplied margins"):
            diagnose(**c)

    def test_rejects_infeasible_supplied_benchmark(self):
        """A caller-supplied K* outside the margins must not be used to score Γ."""
        c = _ring_case()
        with pytest.raises(ValueError, match="K_optimal violates the margins"):
            diagnose(**c, K_optimal=0.5 * c["K"])       # breaks balance


class TestIEEE24Regression:
    """One period of the paper's IEEE-24 baseline instance, reference values from Gurobi."""

    def _load(self):
        z = np.load(DATA / "ieee24_baseline_t12.npz")
        return {k: z[k] for k in z.files}

    def test_reproduces_reference(self):
        z = self._load()
        keys = ("lam", "K", "g_star", "flows", "g_prev", "ptdf", "S", "line_limits",
                "generation_upper", "ramp_limits", "unc_scale", "cost_curvatures")
        c = {k: z[k] for k in keys}
        d = diagnose(eps=None, **c)
        assert d.H_mechanism["total"] == pytest.approx(float(z["H_ir"]), rel=1e-9)
        assert d.H_optimal["total"] == pytest.approx(float(z["H_matched"]), rel=1e-3)
        u = diagnose(eps=None, benchmark="balance_only", **c)
        assert u.H_optimal["total"] == pytest.approx(float(z["H_balance"]), rel=1e-3)

    @pytest.mark.skipif("CLARABEL" not in cp.installed_solvers(), reason="needs CLARABEL")
    def test_open_source_solver_reproduces_reference(self):
        """Without Gurobi the tuned CLARABEL fallback must land on the same benchmark."""
        from settlement_recourse.joint_hedge import DEFAULT_CASCADE
        z = self._load()
        keys = ("lam", "K", "g_star", "flows", "g_prev", "ptdf", "S", "line_limits",
                "generation_upper", "ramp_limits", "unc_scale", "cost_curvatures")
        clarabel_only = [c for c in DEFAULT_CASCADE if c[0] == "CLARABEL"]
        d = diagnose(eps=None, cascade=clarabel_only, **{k: z[k] for k in keys})
        assert d.H_optimal["total"] == pytest.approx(float(z["H_matched"]), rel=1e-3)

    def test_solvency_term_unchanged_by_matched_benchmark(self):
        """Sec. VIII-D: the margins pin the solvency term; the gap is curvature."""
        z = self._load()
        assert float(z["solv_matched"]) == pytest.approx(float(z["solv_ir"]), rel=1e-4, abs=1e-6)
