"""Black–Scholes in forward-normalised coordinates.

c(y, T; s) = C / (S0 e^{-qT}) with y = ln(K / F(T)), so c = E[(e^Y - e^y)^+] where
Y ~ N(-s^2 T / 2, s^2 T). Rates and dividends never appear here.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


def _d1_d2(y: np.ndarray, T: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The usual Black–Scholes d1 and d2 in normalised coordinates."""
    total_std = s * np.sqrt(T)
    d1 = (-y + 0.5 * total_std**2) / total_std
    return d1, d1 - total_std


def c_bs(y: np.ndarray, T: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Normalised Black–Scholes call price N(d1) - e^y N(d2)."""
    y, T, s = np.broadcast_arrays(np.asarray(y, float), np.asarray(T, float), np.asarray(s, float))
    d1, d2 = _d1_d2(y, T, s)
    return ndtr(d1) - np.exp(y) * ndtr(d2)


def vega_c(y: np.ndarray, T: np.ndarray, s: np.ndarray) -> np.ndarray:
    """dc/ds = sqrt(T) phi(d1), in normalised-price units per unit of vol (not per vol point)."""
    y, T, s = np.broadcast_arrays(np.asarray(y, float), np.asarray(T, float), np.asarray(s, float))
    d1, _ = _d1_d2(y, T, s)
    return np.sqrt(T) * np.exp(-0.5 * d1**2) / SQRT_2PI


def lognormal_density(y: np.ndarray, T: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Density of Y = ln(S_T / F) under BS with vol s: N(-s^2 T/2, s^2 T)."""
    var = s**2 * T
    return np.exp(-((y + 0.5 * var) ** 2) / (2.0 * var)) / np.sqrt(2.0 * np.pi * var)


def _implied_vol_scalar(c: float, y: float, T: float, lower: float, upper: float) -> float:
    """Implied vol of one price by root finding; NaN if the price is outside the no-arbitrage bounds."""
    # the price must be above intrinsic value and below 1
    intrinsic = max(1.0 - np.exp(y), 0.0)
    if not (intrinsic < c < 1.0):
        return np.nan
    # find the vol s where the Black–Scholes price matches c
    objective = lambda s: c_bs(y, T, s) - c  # noqa: E731
    f_low, f_high = objective(lower), objective(upper)
    if f_low > 0.0 or f_high < 0.0:
        return np.nan
    return brentq(objective, lower, upper, xtol=1e-14, rtol=1e-14, maxiter=200)


def implied_vol(
    c: np.ndarray, y: np.ndarray, T: np.ndarray, lower: float = 1e-4, upper: float = 5.0
) -> np.ndarray:
    """Invert c -> s by Brent's method; NaN where c violates the no-arbitrage bounds."""
    c, y, T = np.broadcast_arrays(np.asarray(c, float), np.asarray(y, float), np.asarray(T, float))
    # loop over all prices and invert them one by one
    out = np.empty(c.shape)
    for index in np.ndindex(c.shape):
        out[index] = _implied_vol_scalar(c[index], y[index], T[index], lower, upper)
    return out
