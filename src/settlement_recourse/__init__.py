"""settlement_recourse: the Γ diagnostic for adjustable-robust dispatch.

Public API
----------

    from settlement_recourse import (
        diagnose,               # single-mechanism diagnostic
        benchmark,              # cross-mechanism comparison
        Mechanism,              # dataclass wrapping (name, lam, K)
        DiagnosticResult,       # result type with report()/to_dict()
        BenchmarkResult,        # result type for cross-mechanism runs
        evaluate_H,             # low-level: aggregate hedge cost at (lam, K)
        solve_joint_hedge_K,    # low-level: joint-hedge convex program
    )

    from settlement_recourse.networks import load_ieee_case

Theory reference: see docs/theory.md.
"""

from settlement_recourse.core import (
    evaluate_H,
    diagnose,
    DiagnosticResult,
)
from settlement_recourse.joint_hedge import solve_joint_hedge_K
from settlement_recourse.mechanisms import Mechanism
from settlement_recourse.benchmark import benchmark, BenchmarkResult

__version__ = "0.1.0"

__all__ = [
    "diagnose",
    "benchmark",
    "Mechanism",
    "DiagnosticResult",
    "BenchmarkResult",
    "evaluate_H",
    "solve_joint_hedge_K",
    "__version__",
]
