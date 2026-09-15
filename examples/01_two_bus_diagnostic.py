"""Example 1: Γ diagnostic on the paper's 2-bus toy.

Compare three participation-factor rules (all "scalar per generator" K,
K_{i,b} = k_i regardless of bus b):
    - deployment-cost-minimizing (all mass on the cheapest gen)
    - inverse-curvature spread (default in robust-OPF codes)
    - proportional (uniform participation)

Each is scored against the joint-hedge benchmark K* held to the same robust
generation, ramp and line margins at the case's nominal dispatch -- the
recourse the rules themselves were allowed to use.  Γ = 1 means the rule is
already hedge-optimal there; Γ - 1 is the fraction of aggregate hedge cost it
leaves on the table.

On this toy the margins are slack, so K* is free to tailor recourse bus by
bus and drive the solvency term to zero, which no scalar-per-generator rule
can do: the gaps come out large.  At a robust dispatch where the margins
bind -- the IEEE cases in the paper -- they pin the solvency term and the gap
left by a deployment-cost rule is a few percent in most regimes.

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
