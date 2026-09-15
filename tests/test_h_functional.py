"""Correctness tests for the aggregate hedge functional H(lam, K).

These tests do NOT require cvxpy.
"""
import numpy as np
import pytest

from settlement_recourse.core import evaluate_H, support_function_box


class TestSupportFunction:
    def test_box_support_reduces_to_ell1(self):
        w = np.array([2.0, -1.0, 3.0])
        eps = 4.0
        assert support_function_box(w, eps) == pytest.approx(4.0 * 6.0)

    def test_zero_vector(self):
        assert support_function_box(np.zeros(5), 3.0) == 0.0

    def test_zero_radius(self):
        assert support_function_box(np.array([1.0, 2.0, 3.0]), 0.0) == 0.0


class TestEvaluateH:
    def _small_case(self):
        n_b, n_g, T = 2, 2, 1
        lam = np.array([[75.0], [105.0]])
        K = np.array([[[0.5]], [[0.5]]])  # (n_g=2, n_b=1... wait)
        # Reshape properly: (n_g=2, n_b=2, T=1)
        K = np.zeros((2, 2, 1))
        K[0, 0, 0] = 0.5  # gen 0, bus 0
        K[0, 1, 0] = 0.5  # gen 0, bus 1
        K[1, 0, 0] = 0.5  # gen 1, bus 0
        K[1, 1, 0] = 0.5  # gen 1, bus 1
        S = np.eye(2)
        a_star = np.array([0.5, 0.5])
        eps = 5.0
        return lam, K, a_star, eps, S

    def test_piecewise_linear_collapse(self):
        """When a_i* = 0 for all i, H reduces to sigma_E(lam) exactly."""
        lam, K, _, eps, S = self._small_case()
        a_pwl = np.zeros(2)
        result = evaluate_H(lam, K, a_pwl, eps, S)
        assert result["quadratic"] == pytest.approx(0.0)
        assert result["total"] == pytest.approx(result["linear"])

    def test_quadratic_nonnegativity(self):
        """LOC quadratic term is >= 0 for any K, any nonneg curvatures."""
        lam, K, a_star, eps, S = self._small_case()
        result = evaluate_H(lam, K, a_star, eps, S)
        assert result["quadratic"] >= 0.0

    def test_scaling_in_epsilon(self):
        """Quadratic term should scale as eps^2 and linear as eps."""
        lam, K, a_star, _, S = self._small_case()
        r1 = evaluate_H(lam, K, a_star, eps=1.0, S=S)
        r2 = evaluate_H(lam, K, a_star, eps=2.0, S=S)
        assert r2["linear"] == pytest.approx(2.0 * r1["linear"])
        assert r2["quadratic"] == pytest.approx(4.0 * r1["quadratic"])

    def test_shape_validation(self):
        with pytest.raises(ValueError, match="K must have shape"):
            evaluate_H(
                lam=np.zeros((2, 1)),
                K=np.zeros((2, 2)),      # wrong: 2D
                cost_curvatures=np.zeros(2),
                eps=1.0,
                S=np.eye(2),
            )
        with pytest.raises(ValueError, match="cost_curvatures must have shape"):
            evaluate_H(
                lam=np.zeros((2, 1)),
                K=np.zeros((2, 2, 1)),
                cost_curvatures=np.zeros(3),   # wrong
                eps=1.0,
                S=np.eye(2),
            )

    def test_per_gen_decomposition_sums_to_quadratic(self):
        lam, K, a_star, eps, S = self._small_case()
        result = evaluate_H(lam, K, a_star, eps, S)
        assert result["per_gen_quadratic"].sum() == pytest.approx(result["quadratic"])

    def test_negative_curvature_rejected(self):
        lam, K, _, eps, S = self._small_case()
        with pytest.raises(ValueError, match="nonneg"):
            evaluate_H(lam, K, np.array([-0.1, 0.5]), eps, S)


class TestTheoremOneFunctional:
    """H must be Theorem 1's functional: weighted row l1 norm squared, per-bus radii."""

    def _case(self):
        lam = np.array([[75.0], [105.0]])
        K = np.full((2, 2, 1), 0.5)
        return lam, K, np.array([0.5, 0.5]), np.eye(2)

    def test_curvature_uses_l1_squared_not_l2_squared(self):
        lam, K, a, S = self._case()
        eps = 5.0
        # row l1 norm of each generator = eps * (0.5 + 0.5) = 5  ->  1/2 * 0.5 * 25 = 6.25 each
        assert evaluate_H(lam, K, a, eps, S)["quadratic"] == pytest.approx(12.5)
        # the old l2^2 form would give 1/2 * 0.5 * 25 * (0.25 + 0.25) = 3.125 each

    def test_per_bus_radii_reduce_to_scalar(self):
        lam, K, a, S = self._case()
        r_scalar = evaluate_H(lam, K, a, 3.0, S)
        r_vector = evaluate_H(lam, K, a, S=S, unc_scale=np.full(2, 3.0))
        assert r_vector["total"] == pytest.approx(r_scalar["total"])

    def test_per_bus_radii_weight_each_bus(self):
        lam, K, a, S = self._case()
        s = np.array([1.0, 4.0])
        r = evaluate_H(lam, K, a, S=S, unc_scale=s)
        row = 0.5 * s.sum()                      # sum_b s_b |K_ib| for every i
        assert r["quadratic"] == pytest.approx(0.5 * a.sum() * row ** 2)
        w = lam[:, 0] - (S @ K[:, :, 0]).T @ lam[:, 0]
        assert r["linear"] == pytest.approx(float(np.sum(s * np.abs(w))))

    def test_solvency_term_vanishes_for_uniform_prices(self):
        """Remark 1: lambda in span(1) makes the solvency term zero for every balanced K."""
        rng = np.random.default_rng(3)
        n_b, n_g = 5, 3
        S = np.zeros((n_b, n_g))
        for g, b in enumerate([0, 2, 4]):
            S[b, g] = 1.0
        for _ in range(5):
            K = rng.random((n_g, n_b, 1))
            K /= K.sum(axis=0, keepdims=True)    # balance: 1^T S K = 1^T
            r = evaluate_H(np.full((n_b, 1), 42.0), K, np.full(n_g, 0.1), S=S,
                           unc_scale=rng.uniform(0.5, 3.0, n_b))
            assert r["linear"] == pytest.approx(0.0, abs=1e-9)

    def test_solvency_term_depends_on_K_for_nonuniform_prices(self):
        rng = np.random.default_rng(4)
        n_b, n_g = 5, 3
        S = np.zeros((n_b, n_g))
        for g, b in enumerate([0, 2, 4]):
            S[b, g] = 1.0
        lam = np.array([[20.0], [20.0], [35.0], [20.0], [50.0]])
        vals = []
        for _ in range(5):
            K = rng.random((n_g, n_b, 1))
            K /= K.sum(axis=0, keepdims=True)
            vals.append(evaluate_H(lam, K, np.zeros(n_g), 1.0, S)["linear"])
        assert max(vals) - min(vals) > 1.0
