# settlement_recourse

The Γ diagnostic for adjustable-robust electricity market clearing.

**One-sentence version.** Given any adjustable-robust dispatch mechanism (prices `λ`, recourse `K`), this package computes `Γ_M = H(λ, K_M) / H(λ, K*_joint)`, the ratio of the mechanism's aggregate hedge cost to the joint-hedge-optimal aggregate cost at the same prices. `Γ_M ≥ 1`, with equality iff the mechanism's implicit `K`-selection solves the joint-hedge convex program.

## Why this exists

Adjustable-robust dispatch codes typically select the recourse matrix `K` by minimizing deployment cost alone, treating settlement as downstream accounting. Under strictly convex offer costs (quadratic bids, convex-hull relaxations, smoothed piecewise-linear approximations — the direction every major ISO is moving in) this is mathematically incorrect: settlement depends on `K` at second order in the uncertainty, and the aggregate hedge cost of any mechanism satisfying realization-independence + individual rationality + budget balance is

```
H(λ, K) = σ_E(λ) + (1/2) ε² Σ_i a_i* ||K_i||₂² + o(ε²).
```

The efficiency ratio `Γ_M` is a **drop-in diagnostic**: computing it requires (i) solving one convex program of the same size as the mechanism's own dispatch, at the mechanism's own prices, and (ii) evaluating `H` at two `K` values. No access to the mechanism's internal optimization objective is needed.

## Quickstart

```bash
pip install settlement_recourse[solver]
```

```python
import numpy as np
from settlement_recourse import diagnose

# Your mechanism's outputs at some operating point:
lam = np.array([[75.0], [105.0]])              # (n_b, T) nodal prices
K   = np.array([[[0.5]], [[0.5]]])             # (n_g, n_b, T) affine recourse
S   = np.eye(2)                                # (n_b, n_g) bus-generator map
H   = np.array([[1.0, -1.0]])                  # (m, n_b) PTDF matrix
F   = np.array([100.0])                        # (m,) line limits
a   = np.array([0.5, 0.5])                     # (n_g,) cost curvatures a_i* = C_i''(g_i*)

result = diagnose(
    lam=lam, K=K,
    cost_curvatures=a,
    eps=5.0,
    ptdf=H, S=S, line_limits=F,
)

print(result.report())
# Γ         : 1.0000
# Δ_settle  : 0.0000
# Verdict   : mechanism's K-selection is joint-hedge-optimal.
```

## Bring-your-own-mechanism

The package assumes you already have a way to produce `(λ, K)` from your own dispatch code. It does not solve your dispatch problem; it only evaluates your dispatch problem's output against the joint-hedge objective forced by the characterization theorem.

Example: benchmarking three published policies on IEEE-24:

```python
from settlement_recourse import benchmark, load_ieee_case

case = load_ieee_case("ieee24")

results = benchmark([
    ("Deployment-cost-min K", deployment_cost_min_K(case)),
    ("Inverse-curvature K",  inverse_curvature_K(case)),
    ("IR-AD (this paper)",   ir_ad_K(case)),
], case=case)

results.summary()
# Mechanism                Γ        Δ_settle ($/hr)   Verdict
# Deployment-cost-min K   1.083     4210.7            gap on 12/24 generators
# Inverse-curvature K     1.024     1245.9            gap concentrated on lines {5, 11}
# IR-AD (this paper)      1.001       48.2            near-optimal
```

## What the package does *not* do

- **Solve your dispatch.** Bring your own `(λ, K)`. The package only evaluates the diagnostic.
- **Verify your axioms.** The theorem assumes A1–A3 hold (realization-independent prices/hedge, IR, budget balance). If your mechanism violates any of these, `Γ` is computed but its interpretation changes; see `docs/theory.md`.
- **Perform sensitivity analysis on ε.** The user supplies `ε`; if `ε` is misspecified, `Γ` reflects the wrong operating point. Add your own sensitivity loop.

## Reference

If you use this package, please cite:

> Shukla, A., Xie, L., & Kumar, P. R. (2026). *Settlement-Aware Affine Recourse*. IEEE Transactions on Power Systems.

BibTeX:

```bibtex
@article{shukla2026settlement,
  title   = {Settlement-Aware Affine Recourse},
  author  = {Shukla, Apurv and Xie, Le and Kumar, P. R.},
  journal = {IEEE Transactions on Power Systems},
  year    = {2026},
}
```

## License

Apache 2.0. See `LICENSE`.
