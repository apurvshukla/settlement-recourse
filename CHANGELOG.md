# Changelog

## 0.2.0 (2026-09-10)

Corrects the benchmark and the functional. **Γ values computed with 0.1.0 are
not comparable and should not be reused.**

Breaking changes

- `diagnose()` now holds the benchmark `K*` to the mechanism's robust
  generation, ramp and line margins at its nominal dispatch
  (`benchmark="matched"`, the default). It therefore needs the dispatch
  context: `g_star`, `generation_upper`, and `flows` or `demand` (plus
  `ramp_limits` with `g_prev`/`g_initial` for ramp rows). Without it,
  `diagnose()` raises instead of silently using a relaxed benchmark.
  0.1.0 minimized over the balance polytope alone, which lets `K*` use
  participation factors the mechanism may not use; on the IEEE-24/118 cases
  that overstates `Γ` by one to two orders of magnitude. The relaxed value is
  still available as `benchmark="balance_only"`, for comparison only.
- `evaluate_H()` scores the curvature term with the weighted row ℓ₁ norm
  squared, `½ Σ_i a_i* (Σ_b s_b |K_ib|)²`, as the theorem states. 0.1.0 used
  `‖K_i‖₂²` while the benchmark solver minimized the ℓ₁² form, so the
  benchmark was not optimal for the functional it was scored on and `Γ < 1`
  could occur.
- `solve_joint_hedge_K(lam, cost_curvatures, S, *, eps=..., unc_scale=...)`:
  new signature; `ptdf` and `line_limits` are accepted but unused.
- `solve_joint_hedge_K_with_margins` is removed. It measured ramp margins
  across two periods (a stricter set than IR-AD's, which could exclude the
  mechanism's own `K`) and formed nominal flows from generation alone, without
  netting demand.

Added

- `solve_joint_hedge_K_matched` and `margin_residual`.
- Per-bus uncertainty radii (`unc_scale`) throughout.
- Guards: the mechanism's `K` and the returned `K*` must satisfy the margins;
  solves must terminate `optimal`; `Γ < 1` raises.
- Solver cascade: Gurobi simplex, then CLARABEL with tightened tolerances
  (default-tolerance interior-point solves stop at `optimal_inaccurate` on the
  degenerate matched problem and are rejected).
- `Mechanism` carries optional `g_star`, `flows`, `g_prev`, `g_initial`;
  `benchmark()` caches `K*` per (prices, dispatch), and mechanisms that differ
  only in `K` inherit the case's dispatch. Built-in cases include one.
- CLI: `--dispatch` and `--benchmark`.
- Tests: 33, including a regression fixture from the paper's IEEE-24 instance
  and a CLARABEL-only reproduction of it.

## 0.1.0 (2026-07-13)

Initial release.

- Public API: `diagnose`, `benchmark`, `Mechanism`, `evaluate_H`, `solve_joint_hedge_K`.
- Reference K-selection rules: `deployment_cost_min_K`, `inverse_curvature_K`, `proportional_K`.
- Network case loaders: `two_bus_case`, `three_bus_ring_case`, `load_ieee_case` (IEEE 24/118/300 via pandapower).
- CLI: `settlement-recourse diagnose`, `settlement-recourse benchmark`.
- Tests: 18 tests covering H functional correctness, ε scaling, 2-bus closed-form, Γ = 1 iff K = K*, shape validation.
- Documentation: README, theory reference (`docs/theory.md`).
- License: Apache 2.0.
