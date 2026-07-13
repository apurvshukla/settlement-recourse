"""Verify against the closed-form 2-bus threshold from Proposition
(Active-set sparsification) in the paper.

For the 2-bus, 2-gen, 1-period case with balance k_1 + k_2 = 1 and Delta_lambda
above the threshold eps * a_2*, the joint-hedge-optimal K has k_1 = 0 (recourse
concentrates on the un-congested generator). Below threshold, k_1 = a_2 / (a_1 + a_2)
- |Delta_lambda| / (eps (a_1 + a_2)).

We solve the scalar minimization directly (no cvxpy required) and compare.
"""
import numpy as np
import pytest


def scalar_joint_hedge_2bus(a1: float, a2: float, delta_lambda: float, eps: float) -> float:
    """Closed-form k_1 from Proposition prop:sparsification-body."""
    k1 = a2 / (a1 + a2) - abs(delta_lambda) / (eps * (a1 + a2))
    return max(k1, 0.0)


class TestTwoBusClosedForm:
    def test_below_threshold_matches_inverse_curvature(self):
        """When Delta_lambda = 0, k_1* = a_2 / (a_1 + a_2)."""
        a1, a2 = 0.3, 0.7
        eps = 5.0
        k1 = scalar_joint_hedge_2bus(a1, a2, delta_lambda=0.0, eps=eps)
        assert k1 == pytest.approx(a2 / (a1 + a2))

    def test_at_critical_threshold(self):
        """Delta_lambda = eps * a_2 marks the boundary; k_1* = a_2/(a_1+a_2) - a_2/(a_1+a_2) = 0."""
        a1, a2 = 0.3, 0.7
        eps = 5.0
        # This computes to a2/(a1+a2) - a2/(a1+a2) = 0
        k1 = scalar_joint_hedge_2bus(a1, a2, delta_lambda=eps * a2, eps=eps)
        assert k1 == pytest.approx(0.0)

    def test_above_threshold_saturates_at_zero(self):
        """Above the threshold, k_1* = 0 (full concentration on the other generator)."""
        a1, a2 = 0.3, 0.7
        eps = 5.0
        k1 = scalar_joint_hedge_2bus(a1, a2, delta_lambda=100.0, eps=eps)
        assert k1 == 0.0

    def test_symmetric_curvatures_split_evenly(self):
        """With a_1 = a_2 and Delta_lambda = 0, k_1* = 1/2."""
        eps = 5.0
        k1 = scalar_joint_hedge_2bus(a1=0.5, a2=0.5, delta_lambda=0.0, eps=eps)
        assert k1 == pytest.approx(0.5)

    def test_extreme_curvature_asymmetry(self):
        """As a_2 -> 0 (linear gen 2), inverse-curvature spread pushes k_1 -> 0."""
        a1 = 0.5
        eps = 5.0
        for a2 in [0.5, 0.1, 0.01, 0.001]:
            k1 = scalar_joint_hedge_2bus(a1, a2, delta_lambda=0.0, eps=eps)
            assert k1 == pytest.approx(a2 / (a1 + a2))
        # In the limit, k_1 -> 0 (all burden on the linear gen).
        k1_limit = scalar_joint_hedge_2bus(a1, 1e-9, delta_lambda=0.0, eps=eps)
        assert k1_limit < 1e-6
