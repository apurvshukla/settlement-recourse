"""Mechanism dataclass and reference K-selection rules.

The `Mechanism` class is the minimal wrapper this package needs to compute Γ:
a name, prices `lam`, recourse `K`, and (optionally) metadata about how K was
selected.

The reference rules are provided as convenience helpers for benchmarking:
    - deployment_cost_min_K : classic ARO tiebreaker, ignores settlement
    - inverse_curvature_K   : robust-OPF default, ignores congestion coupling
    - proportional_K        : equal split across generators, no optimization

Each returns a K of shape (n_g, n_b, T) meeting the balance identity
1^T S K_t = 1^T. None of them claims to be joint-hedge-optimal; that is what
the diagnostic tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Mechanism:
    """A dispatch mechanism's public outputs, sufficient to compute Γ.

    Attributes
    ----------
    name : str
        Short label for reports.
    lam : np.ndarray, shape (n_b, T)
        Forecast-time nodal prices.
    K : np.ndarray, shape (n_g, n_b, T)
        Affine recourse: g_t^+ = g_t^star + K_t delta_t.
    description : str
        Free-text: how was K selected? Which axiom family is at risk?
    metadata : dict
        Anything else (solver, walltime, ISO region, ...).
    """

    name: str
    lam: np.ndarray
    K: np.ndarray
    description: str = ""
    metadata: dict = field(default_factory=dict)
    # Dispatch context for the matched benchmark (margins are evaluated at the
    # mechanism's own nominal dispatch).  Shapes: g_star (n_g, T), flows (m, T),
    # g_prev (n_g, T), g_initial (n_g,).
    g_star: Optional[np.ndarray] = None
    flows: Optional[np.ndarray] = None
    g_prev: Optional[np.ndarray] = None
    g_initial: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.lam.ndim != 2:
            raise ValueError(f"lam must be 2D (n_b, T); got shape {self.lam.shape}")
        if self.K.ndim != 3:
            raise ValueError(f"K must be 3D (n_g, n_b, T); got shape {self.K.shape}")
        n_b_lam, T_lam = self.lam.shape
        n_g, n_b_K, T_K = self.K.shape
        if n_b_lam != n_b_K or T_lam != T_K:
            raise ValueError(
                f"Shape mismatch: lam is (n_b={n_b_lam}, T={T_lam}), "
                f"K is (n_g={n_g}, n_b={n_b_K}, T={T_K})."
            )


def _flatten_scalar_balance_K(k_scalar_per_gen: np.ndarray, n_b: int, T: int) -> np.ndarray:
    """Broadcast a per-generator scalar K_i (participation-factor style) into (n_g, n_b, T).

    Used as a common structural pattern in industry codes: K_{i,b,t} = k_i for all b, t,
    with sum_i k_i = 1 enforcing balance.
    """
    n_g = k_scalar_per_gen.shape[0]
    K = np.zeros((n_g, n_b, T))
    for i in range(n_g):
        K[i, :, :] = k_scalar_per_gen[i]
    return K


def deployment_cost_min_K(
    S: np.ndarray,
    marginal_costs: np.ndarray,
    T: int = 1,
) -> np.ndarray:
    """Classic ARO tiebreaker: put all recourse on the cheapest generator.

    This is what most existing adjustable-robust codes do: select K by
    minimizing deployment cost of the recourse, ignoring settlement.
    Returns K with all mass on argmin(marginal_costs).
    """
    n_b, n_g = S.shape
    if marginal_costs.shape != (n_g,):
        raise ValueError(f"marginal_costs must have shape (n_g,) = ({n_g},).")
    k_scalar = np.zeros(n_g)
    k_scalar[int(np.argmin(marginal_costs))] = 1.0
    return _flatten_scalar_balance_K(k_scalar, n_b, T)


def inverse_curvature_K(
    S: np.ndarray,
    cost_curvatures: np.ndarray,
    T: int = 1,
) -> np.ndarray:
    """Robust-OPF default: k_i proportional to 1/a_i* (inverse curvature).

    Minimizes generator-side LOC alone, ignoring the congestion (linear) term.
    """
    n_b, n_g = S.shape
    if cost_curvatures.shape != (n_g,):
        raise ValueError(f"cost_curvatures must have shape (n_g,) = ({n_g},).")
    inv = np.where(cost_curvatures > 0, 1.0 / cost_curvatures, 0.0)
    if inv.sum() == 0:
        raise ValueError("All cost_curvatures are zero; inverse-curvature K undefined.")
    k_scalar = inv / inv.sum()
    return _flatten_scalar_balance_K(k_scalar, n_b, T)


def proportional_K(
    S: np.ndarray,
    T: int = 1,
) -> np.ndarray:
    """Uniform participation factors k_i = 1/n_g. Sanity baseline."""
    n_b, n_g = S.shape
    return _flatten_scalar_balance_K(np.ones(n_g) / n_g, n_b, T)
