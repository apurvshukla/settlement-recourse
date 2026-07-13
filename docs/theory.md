# Theory reference

This package computes the Γ diagnostic from the paper "Settlement-Aware Affine
Recourse" (Shukla, Xie, Kumar, 2026, *IEEE Transactions on Power Systems*).
Below is a concise summary of what Γ means, when it applies, and what its
values imply. See the paper for full proofs.

## Setting

A dispatch mechanism `M = (λ, U, K, τ)` with

- `λ`  : forecast-time nodal prices
- `U`  : realization-independent load hedge (a scalar surcharge)
- `K`  : affine recourse matrix such that `g_t^+(δ) = g_t^* + K_t δ`
- `τ`  : per-generator make-up transfer schedule

operates on **affine recourse under box uncertainty** `‖δ‖_∞ ≤ ε`, with
strictly convex offer costs `C_i` (curvature `a_i* = C_i''(g_i*)` at the
nominal dispatch).

## The three axiom families

`M ∈ 𝔐_C` iff `M` satisfies:

**A1. Realization-independence.** `λ` and `U` are forecast-measurable
(depend only on the day-ahead forecast, not on the realized `δ`).

**A2. Individual rationality.** ISO solvency `S^en(δ) + τ^net ≥ 0` and
generator compensation `Π_i(δ) + τ_i ≥ Π_i(0)` hold for every `δ ∈ 𝓔`.

**A3. Budget balance.** `λ^T d + U = λ^T S g^+(δ) + Σ_i τ_i` for every `δ`.

## The theorem

Under interior KKT at `δ = 0`, every `M ∈ 𝔐_C` has aggregate hedge cost

```
𝓗(λ, K) = σ_𝓔(λ) + (1/2) ε² Σ_i a_i* ‖K_i‖₂² + o(ε²),
```

independent of the transfer schedule `τ`. This is the object the package
computes as `evaluate_H(lam, K, cost_curvatures, eps, S)`.

Pareto-optimal `M ∈ 𝔐_C` (over `{U, Σ τ_i, ISO surplus}`) selects

```
K_M* ∈ argmin_K 𝓗(λ_M, K)  s.t.  balance + robust feasibility.
```

This is the object `solve_joint_hedge_K(...)` computes.

## The diagnostic

```
Γ_M = 𝓗(λ_M, K_M) / 𝓗(λ_M, K_M*)
```

- `Γ_M ≥ 1` by construction (`K_M*` is the minimizer).
- `Γ_M = 1` iff `K_M` solves the joint-hedge program.
- `Γ_M > 1` measures the fraction of aggregate hedge cost the mechanism
  leaves on the table by selecting `K` from an objective that omits a
  settlement-side term.
- In the piecewise-linear-cost limit (`a_i* → 0`), `Γ_M → 1` for every `M`
  in `𝔐_C`. Settlement dependence on `K` is a strictly-convex-offer
  phenomenon.

## When Γ is well-defined

The diagnostic requires:

1. `M ∈ 𝔐_C` — mechanism must satisfy A1–A3. If A1 or A2 fails (stochastic
   uplift, recourse-conditioned prices, etc.), `M` is outside the class
   and `Γ_M` is computed but not a comparison against a joint-hedge
   optimum inside the same class.
2. **Interior KKT** at the nominal dispatch. If `g_i*` sits at a bound,
   the `a_i*` curvature is not the correct second-order coefficient; use
   the appropriate one-sided derivative.
3. **Twice-differentiable `C_i`**. For piecewise-quadratic offers (kinks
   between segments), the interior-KKT assumption is generic but breaks
   at price-clearing transitions; sample away from kinks.

## What Γ does NOT measure

- Physical regret. Γ is a **settlement** diagnostic. The paper's regret
  bounds decompose total regret as
  `Regret_M = Regret_M^phys(W) + (Γ_M − 1) · U*_joint`.
  Physical regret is a separate quantity requiring a rolling-horizon
  evaluation; this package does not compute it.
- Stochastic performance. Γ is defined for robust (box) uncertainty. Under
  chance-constrained duals (Mieth–Dvorkin regime), a different second-order
  coefficient — variance/covariance-based rather than curvature-based —
  replaces `a_i*`; the pattern is analogous but not the same functional.

## Suggested workflow for a paper using this package

1. Solve your dispatch problem to obtain `(λ_M, K_M)` on your test cases.
2. Call `diagnose(...)` at your operating point to get `Γ_M`.
3. Report Γ_M alongside standard metrics (worst-case cost, expected cost,
   feasibility rate).
4. If `Γ_M > 1`, use `result.diagnostic_gens` to identify which generators
   contribute most to the gap. A tiebreaker correction that solves
   `joint-hedge-cvx` moves K to `K_M*` without changing your dispatch's
   feasibility.

## Citations

Two papers most relevant to correctly interpreting Γ against alternative
mechanism classes:

- Mieth, R., Kim, J., & Dvorkin, Y. (2020). *Risk-aware conic-dual DC-OPF.*
  IEEE Trans. Power Syst. — Variance-based quadratic term under Gaussian
  chance constraints, different functional from `𝓗(λ, K)`.
- Ratha, A., Kazempour, J., Virag, A., & Pinson, P. (2019). *Exploring
  market properties of policy-based reserve procurement for power systems.*
  arXiv:1906.09296. — CC affine-policy pricing verified per-instance
  without axiomatic uniqueness.
