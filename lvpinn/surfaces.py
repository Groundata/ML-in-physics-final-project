"""Ground-truth local volatility surfaces in (y, T) coordinates.

Surface A: two-component lognormal mixture (Brigo–Mercurio), closed-form price and local vol.
Surface B: parametric equity skew, no closed-form price (priced with the CN solver).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .black_scholes import c_bs

# Surface A parameters: mixture weights and component vols
MIX_WEIGHTS = np.array([0.7, 0.3])
MIX_VOLS = np.array([0.15, 0.40])

# Surface B parameters: level, skew, width, term-structure size and decay, smile curvature
SKEW_PARAMS = dict(sigma0=0.20, beta=0.5, ell=0.25, gamma=0.3, tau=0.5, delta=0.3)


def surface_a_price(y: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Price of the mixture: the weighted sum of the Black–Scholes prices of the components."""
    y, T = np.broadcast_arrays(np.asarray(y, float), np.asarray(T, float))
    return sum(weight * c_bs(y, T, vol) for weight, vol in zip(MIX_WEIGHTS, MIX_VOLS))


def surface_a_sigma(y: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Local vol of the mixture.

    The component densities are combined in log space: at small T and |y| ~ 3 they underflow
    to 0 and the naive ratio becomes 0/0, yet the solver queries exactly that region.
    """
    y, T = np.broadcast_arrays(np.asarray(y, float), np.asarray(T, float))
    # sigma(y, 0) is the T -> 0+ limit; the MC pricer evaluates sigma at exactly T = 0
    T = np.maximum(T, 1e-12)
    # log of (weight * density) for each component
    log_weighted_density = []
    for weight, vol in zip(MIX_WEIGHTS, MIX_VOLS):
        var = vol**2 * T
        log_weighted_density.append(
            np.log(weight) - ((y + 0.5 * var) ** 2) / (2.0 * var) - 0.5 * np.log(2.0 * np.pi * var)
        )
    log_weighted_density = np.stack(log_weighted_density)
    # local variance = sum of the component variances weighted by each component's share of the density
    posterior = np.exp(log_weighted_density - logsumexp(log_weighted_density, axis=0))
    variance = np.tensordot(MIX_VOLS**2, posterior, axes=1)
    return np.sqrt(variance)


def surface_b_sigma(y: np.ndarray, T: np.ndarray, params: dict | None = None) -> np.ndarray:
    """Local vol of the equity skew: a tanh skew in y times a term structure that decays in T."""
    p = SKEW_PARAMS if params is None else params
    y, T = np.broadcast_arrays(np.asarray(y, float), np.asarray(T, float))
    u = np.tanh(y / p["ell"])
    return p["sigma0"] * (1.0 - p["beta"] * u + p["delta"] * u**2) * (1.0 + p["gamma"] * np.exp(-T / p["tau"]))


SIGMA_FUNCTIONS = {"A": surface_a_sigma, "B": surface_b_sigma}
