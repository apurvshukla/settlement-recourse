"""Example 2: bring your own mechanism.

You've got a custom dispatch code — maybe CVaR-minimizing recourse, or a
learned policy — and want to know: at your operating point, how close is your
implicit K-selection to the joint-hedge optimum?

Pattern:
    1. Run your dispatch and extract (lam, K) and its nominal dispatch g_star
       (plus nominal flows, or put the demand in the case).
    2. Wrap it in a Mechanism (pass g_star/flows if it differs from the case's).
    3. Compare against reference rules with `benchmark`.  The benchmark K* is
       held to your code's robust margins at that dispatch; if your K violates
       the margins you declared, diagnose refuses to report Γ.

Requires: pip install settlement_recourse[solver]
"""
import numpy as np
from settlement_recourse import Mechanism, benchmark
from settlement_recourse.networks import three_bus_ring_case


def cvar_style_K(case, alpha=0.9):
    """A CVaR-flavored K: shift mass away from tail-risky generators.

    Placeholder — real CVaR-minimization would solve a chance-constrained program.
    Here we just weight inversely by capacity_used (proxy for tail risk).
    """
    n_b, n_g = case["S"].shape
    tail_proxy = np.abs(case["cost_curvatures"] - np.median(case["cost_curvatures"])) + 0.1
    k = 1.0 / tail_proxy
    k /= k.sum()
    K = np.zeros((n_g, n_b, case["T"]))
    K[:, :, :] = k[:, None, None]
    return K


def learned_K(case, seed=1):
    """Stub for a learned policy. In practice this is your neural net's output."""
    rng = np.random.default_rng(seed)
    n_b, n_g = case["S"].shape
    K = np.abs(rng.normal(1.0 / n_g, 0.05, size=(n_g, n_b, case["T"])))
    K /= K.sum(axis=0, keepdims=True)   # normalize columns to sum to 1
    return K


def main():
    case = three_bus_ring_case(eps=5.0)
    S = case["S"]

    mechanisms = [
        Mechanism("CVaR-style",  case["lam"], cvar_style_K(case),
                  description="k_i weighted inversely by curvature-distance-from-median."),
        Mechanism("Learned",     case["lam"], learned_K(case),
                  description="Placeholder for a learned recourse policy."),
    ]

    result = benchmark(mechanisms, case=case)
    print(result.summary())
    print()
    print("Best mechanism at this operating point:", result.best().name)


if __name__ == "__main__":
    main()
