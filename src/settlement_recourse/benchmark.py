"""Cross-mechanism benchmarking API.

Typical use:

    from settlement_recourse import benchmark, Mechanism, load_ieee_case

    case = load_ieee_case("ieee24")
    mechanisms = [
        Mechanism("Deployment-cost-min", lam=lam1, K=K1),
        Mechanism("Inverse-curvature",   lam=lam2, K=K2),
        Mechanism("IR-AD",               lam=lam3, K=K3),
    ]
    result = benchmark(mechanisms, case=case)
    print(result.summary())
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

import numpy as np

from settlement_recourse.core import diagnose, DiagnosticResult
from settlement_recourse.mechanisms import Mechanism


@dataclass
class BenchmarkResult:
    """Result of benchmarking multiple mechanisms against the joint-hedge optimum.

    Attributes
    ----------
    mechanisms : list[Mechanism]
    diagnostics : list[DiagnosticResult]
    case : dict or None
        The Case dict passed to `benchmark`, if any (for provenance).
    """

    mechanisms: list
    diagnostics: list
    case: Optional[dict] = None

    def summary(self, sort_by: str = "gamma") -> str:
        """Table of (name, Γ, Δ_settlement, verdict)."""
        rows = []
        for m, d in zip(self.mechanisms, self.diagnostics):
            rows.append((m.name, d.gamma, d.delta_settlement, d))
        if sort_by == "gamma":
            rows.sort(key=lambda r: r[1])
        elif sort_by == "delta_settlement":
            rows.sort(key=lambda r: r[2])

        name_w = max(20, max(len(r[0]) for r in rows) + 2)
        header = f"{'Mechanism':<{name_w}} {'Γ':>8} {'Δ_settle':>14}  Verdict"
        sep = "-" * (name_w + 8 + 14 + 40)
        lines = [header, sep]
        for name, gamma, delta, d in rows:
            verdict_line = d.report(name).split("Verdict   : ")[-1]
            lines.append(f"{name:<{name_w}} {gamma:>8.4f} {delta:>14.2f}  {verdict_line}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "mechanisms": [
                {"name": m.name, "description": m.description, "metadata": m.metadata}
                for m in self.mechanisms
            ],
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "case": {k: v.tolist() if isinstance(v, np.ndarray) else v
                     for k, v in (self.case or {}).items()},
        }

    def best(self) -> Mechanism:
        """Return the mechanism with lowest Γ."""
        idx = int(np.argmin([d.gamma for d in self.diagnostics]))
        return self.mechanisms[idx]


def benchmark(
    mechanisms: Iterable,
    case: dict,
) -> BenchmarkResult:
    """Run the Γ diagnostic on each mechanism against a shared network case.

    Parameters
    ----------
    mechanisms : iterable of Mechanism (or (name, lam, K) tuples)
    case : dict with keys
        - 'S' : (n_b, n_g) bus-generator map
        - 'ptdf' : (m, n_b) PTDF matrix
        - 'line_limits' : (m,) thermal limits
        - 'cost_curvatures' : (n_g,) a_i*
        - 'eps' (scalar) or 'unc_scale' (n_b,) : uncertainty radii
        and, for the matched benchmark (the default):
        - 'generation_upper' : (n_g,) capacities;  optional 'generation_lower'
        - optional 'ramp_limits' : (n_g,)
        - optional 'demand' : (n_b, T), used when a mechanism carries no flows
        - optional 'benchmark' : 'matched' (default) or 'balance_only'
        Each Mechanism carries its nominal dispatch ``g_star`` (and ``flows``
        unless 'demand' is in the case), or inherits the case's 'g_star' /
        'flows' when it differs from the others only in K.

    Returns
    -------
    BenchmarkResult
    """
    required = {"S", "ptdf", "line_limits", "cost_curvatures"}
    missing = required - set(case.keys())
    if missing:
        raise ValueError(f"case is missing required keys: {sorted(missing)}")
    if "eps" not in case and "unc_scale" not in case:
        raise ValueError("case needs an uncertainty set: 'eps' or 'unc_scale'.")

    mechs = []
    for m in mechanisms:
        if isinstance(m, Mechanism):
            mechs.append(m)
        elif isinstance(m, tuple) and len(m) == 3:
            name, lam, K = m
            mechs.append(Mechanism(name=name, lam=lam, K=K))
        else:
            raise ValueError(
                f"Each mechanism must be a Mechanism or (name, lam, K) tuple; got {type(m)}"
            )

    mode = case.get("benchmark", "matched")
    # The matched K* depends on the prices AND the nominal dispatch the margins
    # are evaluated at, so mechanisms share a benchmark only if both coincide.
    diagnostics = []
    cache = {}
    for m in mechs:
        g_key = m.g_star if m.g_star is not None else case.get("g_star")
        f_key = m.flows if m.flows is not None else case.get("flows")
        key = (m.lam.tobytes(),
               None if g_key is None else np.asarray(g_key).tobytes(),
               None if f_key is None else np.asarray(f_key).tobytes())
        # Mechanisms that differ only in K share the case's nominal dispatch.
        disp = {k: (getattr(m, k) if getattr(m, k) is not None else case.get(k))
                for k in ("g_star", "flows", "g_prev", "g_initial")}
        diag = diagnose(
            lam=m.lam, K=m.K,
            cost_curvatures=case["cost_curvatures"],
            eps=case.get("eps"), unc_scale=case.get("unc_scale"),
            ptdf=case["ptdf"], S=case["S"], line_limits=case["line_limits"],
            K_optimal=cache.get(key),
            **disp,
            generation_upper=case.get("generation_upper"),
            generation_lower=case.get("generation_lower"),
            ramp_limits=case.get("ramp_limits"),
            demand=case.get("demand"),
            benchmark=mode,
        )
        cache.setdefault(key, diag.K_optimal)
        diagnostics.append(diag)

    return BenchmarkResult(mechanisms=mechs, diagnostics=diagnostics, case=case)
