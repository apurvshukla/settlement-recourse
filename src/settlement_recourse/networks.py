"""Small network case builders and IEEE case loaders.

For quickstart demos we ship in-code definitions of a 2-bus and 3-bus case;
larger cases (IEEE-24, 118, 300) are loaded lazily from pandapower if
installed. If pandapower is not installed, `load_ieee_case` raises with an
actionable message.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def two_bus_case(
    lam: tuple = (75.0, 105.0),
    a_star: tuple = (0.5, 0.5),
    eps: float = 5.0,
    line_limit: float = 100.0,
    T: int = 1,
) -> dict:
    """A minimal 2-bus, 2-generator, 1-line testbed matching the paper's toy example.

    Includes a nominal dispatch (demand, g_star, generation_upper) so the
    matched benchmark can be evaluated: recourse rules that differ only in K
    share it.
    """
    n_b, n_g, m = 2, 2, 1
    S = np.eye(2)                    # gen i at bus i
    ptdf = np.array([[1.0, -1.0]])   # single line, PTDF row
    lam_arr = np.array(list(lam)).reshape(n_b, 1).repeat(T, axis=1)
    return {
        "name": "2bus-2gen",
        "n_b": n_b,
        "n_g": n_g,
        "S": S,
        "ptdf": ptdf,
        "line_limits": np.array([line_limit]),
        "cost_curvatures": np.array(a_star),
        "marginal_costs": np.array([50.0, 80.0]),
        "eps": eps,
        "lam": lam_arr,
        "T": T,
        "demand": np.array([[40.0], [60.0]]).repeat(T, axis=1),
        "g_star": np.array([[60.0], [40.0]]).repeat(T, axis=1),
        "generation_upper": np.array([100.0, 100.0]),
    }


def three_bus_ring_case(eps: float = 5.0) -> dict:
    """A 3-bus ring for testing congestion sparsification behavior."""
    n_b, n_g, m = 3, 3, 3
    S = np.eye(3)
    # PTDF rows for a symmetric ring (approx). Only sign structure matters here.
    ptdf = np.array([
        [ 2/3, -1/3, -1/3],
        [-1/3,  2/3, -1/3],
        [-1/3, -1/3,  2/3],
    ])
    return {
        "name": "3bus-ring",
        "n_b": n_b, "n_g": n_g,
        "S": S,
        "ptdf": ptdf,
        "line_limits": np.array([50.0, 50.0, 50.0]),
        "cost_curvatures": np.array([0.5, 0.7, 0.3]),
        "marginal_costs": np.array([40.0, 60.0, 30.0]),
        "eps": eps,
        "lam": np.array([[50.0], [80.0], [40.0]]),
        "T": 1,
        "demand": np.array([[30.0], [50.0], [20.0]]),
        "g_star": np.array([[40.0], [20.0], [40.0]]),
        "generation_upper": np.array([80.0, 60.0, 80.0]),
    }


def load_ieee_case(name: str, eps: float = 5.0) -> dict:
    """Load an IEEE test case as a settlement_recourse case dict.

    Requires pandapower. Supported: 'ieee24', 'ieee118', 'ieee300'.

    Raises RuntimeError if pandapower is not installed.
    """
    try:
        import pandapower as pp
        import pandapower.networks as pn
    except ImportError as e:
        raise RuntimeError(
            "pandapower is required for IEEE test cases. "
            "Install with: pip install settlement_recourse[network]"
        ) from e

    if name == "ieee24":
        net = pn.case24_ieee_rts()
    elif name == "ieee118":
        net = pn.case118()
    elif name == "ieee300":
        net = pn.case300()
    else:
        raise ValueError(f"Unknown IEEE case: {name}. Supported: ieee24, ieee118, ieee300.")

    # Extract the linear network primitives we need.
    # pandapower does not expose PTDF directly; call the internal DC helper.
    try:
        from pandapower.pypower.makePTDF import makePTDF
        from pandapower.pd2ppc import _pd2ppc
    except ImportError as e:
        raise RuntimeError(
            "Could not import pandapower's PTDF helpers. Update pandapower."
        ) from e

    ppc = _pd2ppc(net)[1]
    ptdf = makePTDF(ppc["baseMVA"], ppc["bus"], ppc["branch"])

    n_b = len(net.bus)
    n_g = len(net.gen)
    S = np.zeros((n_b, n_g))
    bus_index = {int(b): i for i, b in enumerate(net.bus.index)}
    for gi, gen_row in net.gen.iterrows():
        S[bus_index[int(gen_row["bus"])], list(net.gen.index).index(gi)] = 1.0

    line_limits = np.asarray(net.line["max_i_ka"].fillna(1.0)) * 1e3   # rough MVA proxy
    if len(line_limits) < ptdf.shape[0]:
        # Extend with a default limit; not exact but keeps demos runnable.
        pad = np.full(ptdf.shape[0] - len(line_limits), 1e3)
        line_limits = np.concatenate([line_limits, pad])

    # Cost curvatures: parse polynomial coefficients if quadratic, else default
    a_star = np.full(n_g, 0.05)
    marginal_costs = np.full(n_g, 40.0)
    try:
        for gi_row_idx, gi in enumerate(net.gen.index):
            poly = net.poly_cost.query("element == @gi and et == 'gen'")
            if not poly.empty:
                a_star[gi_row_idx] = 2.0 * float(poly["cp2_eur_per_mw2"].iloc[0])
                marginal_costs[gi_row_idx] = float(poly["cp1_eur_per_mw"].iloc[0])
    except Exception:
        pass

    # Approximate nodal LMPs: constant marginal-cost proxy per bus.
    lam = np.zeros((n_b, 1))
    for gi_row_idx in range(n_g):
        bus_idx = int(np.argmax(S[:, gi_row_idx]))
        lam[bus_idx, 0] = max(lam[bus_idx, 0], marginal_costs[gi_row_idx])

    return {
        "name": name,
        "n_b": n_b, "n_g": n_g,
        "S": S,
        "ptdf": np.asarray(ptdf),
        "line_limits": line_limits[: ptdf.shape[0]],
        "cost_curvatures": a_star,
        "marginal_costs": marginal_costs,
        "eps": eps,
        "lam": lam,
        "T": 1,
    }
