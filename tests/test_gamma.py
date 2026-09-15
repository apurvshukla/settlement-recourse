"""Γ ratio properties: Γ >= 1 with equality iff K solves the joint-hedge program."""
import numpy as np
import pytest

from settlement_recourse.core import DiagnosticResult, diagnose, evaluate_H

try:
    import cvxpy  # noqa: F401
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False


class TestGammaProperties:
    def _case(self, n_g=3, n_b=3, T=1, seed=0):
        rng = np.random.default_rng(seed)
        lam = rng.uniform(30, 80, size=(n_b, T))
        S = np.eye(n_b)[:, :n_g]           # first n_g buses each host one gen
        ptdf = rng.normal(0, 0.3, size=(n_b, n_b))
        line_limits = np.full(n_b, 200.0)
        cost_curvatures = rng.uniform(0.1, 1.0, size=n_g)
        eps = 3.0
        return lam, S, ptdf, line_limits, cost_curvatures, eps

    def _uniform_K(self, n_g, n_b, T):
        """K with k_i = 1/n_g everywhere. Balance holds if S is identity on first n_g cols."""
        K = np.zeros((n_g, n_b, T))
        K[:, :, :] = 1.0 / n_g
        return K

    def test_gamma_geq_one_manual(self):
        """Directly verify Γ >= 1 using an arbitrary K_opt (identity split) as denominator."""
        lam, S, ptdf, line_limits, cost_curvatures, eps = self._case()
        n_b, n_g, T = 3, 3, 1

        K_uniform = self._uniform_K(n_g, n_b, T)
        # Craft a suboptimal K by hand: put nearly all mass on gen 0.
        K_bad = np.zeros((n_g, n_b, T))
        K_bad[0, :, :] = 1.0

        # Use K_uniform as the "optimal" surrogate; Γ should be >= 1 iff
        # H(bad) >= H(uniform). We check by direct evaluation.
        H_bad = evaluate_H(lam, K_bad, cost_curvatures, eps, S)
        H_uniform = evaluate_H(lam, K_uniform, cost_curvatures, eps, S)
        assert H_bad["quadratic"] >= H_uniform["quadratic"] - 1e-9

    @pytest.mark.skipif(not HAS_CVXPY, reason="cvxpy not installed")
    def test_gamma_equals_one_for_optimal_K(self):
        """When K passed to diagnose IS K*_joint, Γ should equal 1."""
        lam, S, ptdf, line_limits, cost_curvatures, eps = self._case()

        # Solve for K*_joint first, then feed it back as the mechanism's K.
        from settlement_recourse.joint_hedge import solve_joint_hedge_K
        K_star = solve_joint_hedge_K(lam, cost_curvatures, S, eps=eps)
        # diagnose re-solves the balance-only benchmark itself: no K_optimal handed in
        result = diagnose(
            lam=lam, K=K_star,
            cost_curvatures=cost_curvatures, eps=eps,
            ptdf=ptdf, S=S, line_limits=line_limits,
            benchmark="balance_only",
        )
        assert result.gamma == pytest.approx(1.0, abs=1e-4)

    def test_diagnose_with_precomputed_K_opt_avoids_solve(self):
        """If K_optimal is supplied, diagnose should not import cvxpy."""
        lam, S, ptdf, line_limits, cost_curvatures, eps = self._case()
        n_b, n_g, T = 3, 3, 1
        K = self._uniform_K(n_g, n_b, T)
        K_opt = self._uniform_K(n_g, n_b, T)

        result = diagnose(
            lam=lam, K=K,
            cost_curvatures=cost_curvatures, eps=eps,
            ptdf=ptdf, S=S, line_limits=line_limits,
            benchmark="balance_only",
            K_optimal=K_opt,
        )
        assert result.gamma == pytest.approx(1.0)
        assert result.benchmark == "supplied"

    def test_result_reporting(self):
        lam, S, ptdf, line_limits, cost_curvatures, eps = self._case()
        n_b, n_g, T = 3, 3, 1
        K = self._uniform_K(n_g, n_b, T)
        result = diagnose(
            lam=lam, K=K,
            cost_curvatures=cost_curvatures, eps=eps,
            ptdf=ptdf, S=S, line_limits=line_limits,
            benchmark="balance_only",
            K_optimal=K,
        )
        report = result.report("test-mech")
        assert "Γ" in report
        assert "test-mech" in report
        assert isinstance(result.to_dict(), dict)
