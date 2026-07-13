# Changelog

## 0.1.0 (2026-07-13)

Initial release.

- Public API: `diagnose`, `benchmark`, `Mechanism`, `evaluate_H`, `solve_joint_hedge_K`.
- Reference K-selection rules: `deployment_cost_min_K`, `inverse_curvature_K`, `proportional_K`.
- Network case loaders: `two_bus_case`, `three_bus_ring_case`, `load_ieee_case` (IEEE 24/118/300 via pandapower).
- CLI: `settlement-recourse diagnose`, `settlement-recourse benchmark`.
- Tests: 18 tests covering H functional correctness, ε scaling, 2-bus closed-form, Γ = 1 iff K = K*, shape validation.
- Documentation: README, theory reference (`docs/theory.md`).
- License: Apache 2.0.
