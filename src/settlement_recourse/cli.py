"""Command-line interface: run a Γ diagnostic from a JSON case file.

Usage:
    settlement-recourse diagnose --case case.json --K K.npy
    settlement-recourse benchmark --case case.json --mechanisms mechs.json

Where the case JSON has the fields matching the `case` dict of `benchmark()`
with NumPy arrays serialized as nested lists.  The default (matched) benchmark
also needs the mechanism's nominal dispatch: put `g_star` (and `flows`, or
`demand` in the case) in the case file, or pass `--dispatch dispatch.npz` with
arrays g_star [, flows, g_prev, g_initial].  `--benchmark balance_only` gives
the relaxed value, which overstates Γ.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _load_case(path: Path) -> dict:
    with open(path) as f:
        data = json.load(f)
    for key in ("S", "ptdf", "line_limits", "cost_curvatures", "lam", "unc_scale",
                "generation_upper", "generation_lower", "ramp_limits", "demand",
                "g_star", "flows", "g_prev", "g_initial"):
        if key in data:
            data[key] = np.asarray(data[key], dtype=float)
    return data


def _dispatch(args, case: dict) -> dict:
    d = {k: case.get(k) for k in ("g_star", "flows", "g_prev", "g_initial")}
    if getattr(args, "dispatch", None):
        z = np.load(args.dispatch)
        for k in d:
            if k in z.files:
                d[k] = np.asarray(z[k], dtype=float)
    return d


def cmd_diagnose(args) -> int:
    from settlement_recourse import diagnose

    case = _load_case(Path(args.case))
    K = np.load(args.K) if args.K.endswith(".npy") else np.asarray(json.loads(Path(args.K).read_text()))
    lam = case["lam"]
    result = diagnose(
        lam=lam, K=K,
        cost_curvatures=case["cost_curvatures"],
        eps=case.get("eps"), unc_scale=case.get("unc_scale"),
        ptdf=case["ptdf"],
        S=case["S"],
        line_limits=case["line_limits"],
        generation_upper=case.get("generation_upper"),
        generation_lower=case.get("generation_lower"),
        ramp_limits=case.get("ramp_limits"),
        demand=case.get("demand"),
        benchmark=args.benchmark,
        **_dispatch(args, case),
    )
    print(result.report(mechanism_name=args.name or "mechanism"))
    if args.json:
        print()
        print(json.dumps(result.to_dict(), indent=2))
    return 0


def cmd_benchmark(args) -> int:
    from settlement_recourse import benchmark, Mechanism

    case = _load_case(Path(args.case))
    with open(args.mechanisms) as f:
        mechs_data = json.load(f)
    mechs = []
    for m in mechs_data:
        mechs.append(Mechanism(
            name=m["name"],
            lam=np.asarray(m.get("lam", case["lam"]), dtype=float),
            K=np.asarray(m["K"], dtype=float),
            description=m.get("description", ""),
            metadata=m.get("metadata", {}),
            **{k: (None if m.get(k) is None else np.asarray(m[k], dtype=float))
               for k in ("g_star", "flows", "g_prev", "g_initial")},
        ))
    case["benchmark"] = args.benchmark
    result = benchmark(mechs, case=case)
    print(result.summary())
    if args.json:
        print()
        print(json.dumps(result.to_dict(), indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="settlement-recourse",
        description="Γ diagnostic for adjustable-robust dispatch mechanisms.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("diagnose", help="Diagnose a single mechanism.")
    d.add_argument("--case", required=True, help="Path to case JSON.")
    d.add_argument("--K", required=True, help="Path to K (.npy or .json array).")
    d.add_argument("--name", default=None, help="Mechanism name for the report.")
    d.add_argument("--json", action="store_true", help="Also emit machine-readable JSON.")
    d.add_argument("--dispatch", default=None,
                   help="npz with the mechanism's nominal dispatch: g_star [, flows, g_prev, g_initial].")
    d.add_argument("--benchmark", choices=("matched", "balance_only"), default="matched",
                   help="matched (default) holds K* to the mechanism's margins; balance_only overstates Γ.")
    d.set_defaults(func=cmd_diagnose)

    b = sub.add_parser("benchmark", help="Benchmark multiple mechanisms.")
    b.add_argument("--case", required=True, help="Path to case JSON.")
    b.add_argument("--mechanisms", required=True, help="Path to mechanisms JSON.")
    b.add_argument("--json", action="store_true", help="Also emit machine-readable JSON.")
    b.add_argument("--benchmark", choices=("matched", "balance_only"), default="matched")
    b.set_defaults(func=cmd_benchmark)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
