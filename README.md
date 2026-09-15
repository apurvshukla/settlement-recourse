# settlement_recourse

The Γ diagnostic for adjustable-robust electricity market clearing.

**One-sentence version.** Given an adjustable-robust dispatch mechanism (prices `λ`, recourse `K`, and the dispatch they were produced at), this package computes `Γ_M = H(λ, K_M) / H(λ, K*)`, the ratio of the mechanism's aggregate hedge cost to the smallest aggregate hedge cost achievable at the same prices with recourse the mechanism was itself allowed to use. `Γ_M ≥ 1`, with equality iff the mechanism's `K` is hedge-optimal.

## Why this exists

Adjustable-robust dispatch codes typically select the recourse matrix `K` by minimizing deployment cost alone, treating settlement as downstream accounting. But the aggregate hedge cost of any mechanism satisfying realization-independence, individual rationality and budget balance is, on the box `{|δ_b| ≤ s_b}`,

```
H(λ, K) = σ(λ; K) + ½ Σ_i a_i* (Σ_b s_b |K_ib|)² + o(s²),     σ(λ; K) = Σ_b s_b |[(I − S K)ᵀ λ]_b|
```

and **both** terms depend on `K`. The solvency term `σ(λ; K)` does so whenever nodal prices separate locationally; the curvature term does so whenever offers are strictly convex (`a_i* = C_i''(g_i*) > 0`). Piecewise-linear offers remove only the second.

`Γ_M` is a **drop-in diagnostic**: it needs one convex program per period at the mechanism's own prices, plus two evaluations of `H`. No access to the mechanism's internal objective is needed.

## The benchmark must be held to the mechanism's margins

`K*` ranges over balance **and** the mechanism's robust generation, ramp and line margins, evaluated at its nominal dispatch (`benchmark="matched"`, the default). Dropping the margins (`benchmark="balance_only"`) lets `K*` use participation factors the mechanism may not use; on the IEEE-24/118 cases in the paper that overstates `Γ` by one to two orders of magnitude. The relaxed variant is kept for comparison only.

`diagnose` enforces the conditions under which `Γ` means something:

- the mechanism's own `K` must satisfy the margins you declare, or it raises (the constraint set would not describe your code);
- the benchmark solve must terminate `optimal`, and the returned `K*` must satisfy the margins, or it raises;
- `Γ < 1` is impossible for a correct benchmark, so it raises rather than report one.

Solvers: Gurobi (simplex) if installed, else CLARABEL with tightened tolerances. At a robust dispatch the mechanism's `K` usually sits on the boundary of every margin family, which makes the benchmark degenerate; default-tolerance interior-point solves stop at `optimal_inaccurate` and are rejected.

## Quickstart

```bash
pip install settlement_recourse[solver]
```

```python
import numpy as np
from settlement_recourse import diagnose

# Your mechanism's outputs at an operating point (2 buses, 2 generators, 1 hour):
lam = np.array([[75.0], [105.0]])      # (n_b, T) nodal prices
K   = np.full((2, 2, 1), 0.5)          # (n_g, n_b, T) affine recourse
S   = np.eye(2)                        # (n_b, n_g) bus-generator map
H   = np.array([[1.0, -1.0]])          # (m, n_b) PTDF
F   = np.array([100.0])                # (m,) line limits
a   = np.array([0.3, 0.7])             # (n_g,) curvatures a_i* = C_i''(g_i*)

# ...and the dispatch it was produced at: the benchmark K* is held to the
# same robust margins, evaluated here.
g_star = np.array([[60.0], [40.0]])    # (n_g, T) nominal dispatch
demand = np.array([[40.0], [60.0]])    # (n_b, T) -> nominal flows H (S g* - d)
pmax   = np.array([100.0, 100.0])      # (n_g,) capacities

result = diagnose(lam=lam, K=K, cost_curvatures=a, eps=5.0,
                  ptdf=H, S=S, line_limits=F,
                  g_star=g_star, demand=demand, generation_upper=pmax)
print(result.report("uniform split"))
```

```
Benchmark : held to the mechanism's robust margins
Γ         : 13.0000
Δ_settle  : 150.00
H_M       : linear=150.00  quadratic=12.50
H_opt     : linear=0.00  quadratic=12.50
Verdict   : uniform split's K-selection has large settlement gap (1200.0%); no generator concentration.
```

The margins in this toy are slack, so `K*` assigns each bus's deviation to the generator at that bus and removes the solvency term entirely; the uniform split cannot. Where the margins bind, they limit how far `K*` can move. In the paper's IEEE-24 and IEEE-118 cases they pin the solvency term exactly, and a deployment-cost rule comes within 3–7% of the hedge optimum in five of eight cases.

Pass `unc_scale` (per-bus radii) instead of `eps`, `ramp_limits` with `g_prev`/`g_initial` for ramp margins, and `flows` (the mechanism's nominal flows) instead of `demand` when you have them.

## Comparing mechanisms

`benchmark` scores several mechanisms against one case. Mechanisms that differ only in `K` share the case's nominal dispatch; a `Mechanism` produced at a different dispatch carries its own `g_star` (and `flows`). See `examples/01_two_bus_diagnostic.py` (three participation-factor rules on the 2-bus toy) and `examples/02_custom_mechanism.py` (bring your own `K`). `load_ieee_case` returns network data only; add your dispatch before scoring.

## What the package does *not* do

- **Solve your dispatch.** Bring your own `(λ, K)`. The package only evaluates the diagnostic.
- **Verify your axioms.** The theorem assumes A1–A3 hold (realization-independent prices/hedge, IR, budget balance). If your mechanism violates any of these, `Γ` is computed but its interpretation changes; see `docs/theory.md`.
- **Perform sensitivity analysis on ε.** The user supplies `ε`; if `ε` is misspecified, `Γ` reflects the wrong operating point. Add your own sensitivity loop.

## Reference

If you use this package, please cite:

> Shukla, A., Xie, L., & Kumar, P. R. (2026). *Settlement-Aware Affine Recourse*. Preprint.

BibTeX:

```bibtex
@misc{shukla2026settlement,
  title  = {Settlement-Aware Affine Recourse},
  author = {Shukla, Apurv and Xie, Le and Kumar, P. R.},
  year   = {2026},
  note   = {Preprint},
}
```

## License

Apache 2.0. See `LICENSE`.
