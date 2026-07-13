"""Example 1: Γ diagnostic on the paper's 2-bus toy.

Compare three participation-factor rules (all industry-standard "scalar per
generator" K):
    - deployment-cost-minimizing (all mass on the cheapest gen)
    - inverse-curvature spread (default in robust-OPF codes)
    - proportional (uniform participation)

All three are structurally scalar-per-generator: K_{i,b} = k_i regardless of
bus b. The joint-hedge program solves for a bus-dependent K with full
flexibility, and typically finds a much better minimizer. Large Γ values
here are the paper's point: participation-factor rules leave settlement
money on the table because they cannot bus-tailor the recourse response.

To make the comparison structurally fair (both sides constrained to
scalar-per-gen), see how the closed-form 2-bus threshold from Proposition
prop:sparsification-body applies — that's the joint-hedge optimum WITHIN
the scalar class, and Γ against it is O(1) rather than double-digit.

Requires: pip install settlement_recourse[solver]
"""
import numpy as np
from settlement_recourse import benchmark, Mechanism
from settlement_recourse.networks import two_bus_case
from settlement_recourse.mechanisms import (
    deployment_cost_min_K,
    inverse_curvature_K,
    proportional_K,
)


def main():
    # Uneven curvatures + moderate congestion to make the three rules disagree.
    case = two_bus_case(lam=(75.0, 105.0), a_star=(0.3, 0.7), eps=5.0)
    S = case["S"]
    a = case["cost_curvatures"]
    mc = case["marginal_costs"]

    mechanisms = [
        Mechanism(
            name="Deployment-cost-min",
            lam=case["lam"],
            K=deployment_cost_min_K(S, mc, T=case["T"]),
            description="k_i = 1 on argmin(marginal cost). Classic ARO tiebreaker.",
        ),
        Mechanism(
            name="Inverse-curvature",
            lam=case["lam"],
            K=inverse_curvature_K(S, a, T=case["T"]),
            description="k_i proportional to 1/a_i*. Robust-OPF default.",
        ),
        Mechanism(
            name="Proportional",
            lam=case["lam"],
            K=proportional_K(S, T=case["T"]),
            description="k_i = 1/n_g. Naive baseline.",
        ),
    ]

    result = benchmark(mechanisms, case=case)
    print(result.summary())


if __name__ == "__main__":
    main()
