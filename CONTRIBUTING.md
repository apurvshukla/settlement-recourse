# Contributing to settlement_recourse

Thanks for the interest. This package is intended as a small, well-scoped
diagnostic tool with an unambiguous specification (Γ_M, Δ^settlement_M from
the referenced paper), not a general dispatch framework.

## Development setup

```bash
git clone https://github.com/apurvshukla/settlement-recourse
cd settlement-recourse
pip install -e ".[dev]"
pytest
```

## Scope

Contributions welcome for:

- Additional reference K-selection rules used in the ARO/robust-OPF literature.
- Additional network case loaders (MATPOWER, PyPSA, etc.).
- Solver backend integrations (Gurobi, MOSEK) alongside CVXPY.
- Performance improvements for large IEEE cases.
- Documentation, examples, tutorial notebooks.

Out of scope:

- Dispatch solvers themselves. This package evaluates the Γ diagnostic on
  the output of external dispatch codes; it does not solve dispatch problems.
- Alternative uncertainty models beyond polyhedral / box. The theory
  extends but the code focuses on box uncertainty.
- Empirical claims about the paper's Theorem 1 or the axioms A1–A3. These
  are proven in the paper.

## Reporting issues

Please include:
- Package version (`python -c "import settlement_recourse; print(settlement_recourse.__version__)"`).
- Python version.
- Minimal reproducer.
- Expected vs. observed behavior.

## Citation

If your work uses this package, please cite the paper (see README).
