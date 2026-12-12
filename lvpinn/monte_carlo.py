"""Monte Carlo pricer for the normalised local-vol model, independent of the PDE solver.

Y = ln(S/F) follows dY = -sigma^2/2 dt + sigma dW with sigma = sigma(Y, t). Log-Euler with sigma
frozen at the start of each step keeps e^Y an exact discrete martingale, so the only bias is
the O(dt) error from freezing sigma.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

SigmaFunction = Callable[[np.ndarray, float], np.ndarray]


def mc_prices(
    sigma_fn: SigmaFunction,
    T_out: Sequence[float],
    y_strikes: Sequence[np.ndarray],
    n_pairs: int = 100_000,
    dt: float = 1.0 / 1000.0,
    seed: int = 12345,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return (prices, standard errors) per maturity for normalised calls E[(e^Y - e^y)^+].

    y_strikes[k] holds the log-moneyness strikes for maturity T_out[k]. Antithetic pairs are
    averaged before computing the standard error, so the SE accounts for the pairing.
    """
    # all paths start at y = 0 (at the money); the second half are the antithetic copies
    rng = np.random.default_rng(seed)
    T_out = np.asarray(T_out, float)
    log_moneyness = np.zeros(2 * n_pairs)
    T_now = 0.0
    prices, std_errors = [], []
    for k, T_target in enumerate(T_out):
        # step the paths from the previous maturity to this one
        n_steps = max(int(np.ceil((T_target - T_now) / dt - 1e-12)), 1)
        step = (T_target - T_now) / n_steps
        sqrt_step = np.sqrt(step)
        for _ in range(n_steps):
            # one log-Euler step with sigma frozen at the start of the step
            sigma = sigma_fn(log_moneyness, T_now)
            normals = rng.standard_normal(n_pairs)
            shocks = np.concatenate([normals, -normals])
            log_moneyness += -0.5 * sigma**2 * step + sigma * sqrt_step * shocks
            T_now += step
        T_now = T_target
        # payoff of every strike on every path
        terminal = np.exp(log_moneyness)
        strikes = np.exp(np.asarray(y_strikes[k], float))
        payoff = np.maximum(terminal[:, None] - strikes[None, :], 0.0)
        # average each antithetic pair, then take the mean and its standard error
        pair_mean = 0.5 * (payoff[:n_pairs] + payoff[n_pairs:])
        prices.append(pair_mean.mean(axis=0))
        std_errors.append(pair_mean.std(axis=0, ddof=1) / np.sqrt(n_pairs))
    return prices, std_errors
