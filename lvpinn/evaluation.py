"""Metrics for one calibrated method (R0, Strong, WF or STWF), all errors in vol points (vp).

A method is described by a sigma callable and the price network it uses (the stage-1 net for
R0, the joint price net for the PINNs). Callables take numpy arrays (y, T) and return numpy arrays,
so the true surfaces, the networks and the Crank–Nicolson solver all share one interface.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .black_scholes import implied_vol
from .data_generation import MATURITIES, SPLIT_CODES
from .pinn import RESIDUAL_TO_VOLPTS, PriceNet, VolNet, price_derivatives
from .solver import DupireCNSolver
from .training import evaluation_grid, prepare_data, r0_sigma

SigmaCallable = Callable[[np.ndarray, np.ndarray], np.ndarray]

# solver resolution for repricing: a smooth sigma reprices to ~0.003 vp here; 601 points is not enough
REPRICE_N_Y, REPRICE_DT = 2401, 1.0 / 2000.0
SMOOTHNESS_STEP = 1e-4


def _as_tensors(y: np.ndarray, T: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, tuple]:
    """Broadcast y and T, flatten them to tensors and return the original shape."""
    y, T = np.broadcast_arrays(np.asarray(y, float), np.asarray(T, float))
    return torch.as_tensor(y.ravel().copy()), torch.as_tensor(T.ravel().copy()), y.shape


def vol_net_sigma(vol_net: VolNet) -> SigmaCallable:
    """Wrap a vol network as a numpy function sigma(y, T)."""
    def sigma(y: np.ndarray, T: np.ndarray) -> np.ndarray:
        y_t, T_t, shape = _as_tensors(y, T)
        with torch.no_grad():
            return vol_net(y_t, T_t).numpy().reshape(shape)
    return sigma


def r0_net_sigma(stage1_net: PriceNet) -> SigmaCallable:
    """Wrap Dupire's formula on a price network as a numpy function sigma(y, T)."""
    def sigma(y: np.ndarray, T: np.ndarray) -> np.ndarray:
        y_t, T_t, shape = _as_tensors(y, T)
        return r0_sigma(stage1_net, y_t, T_t).numpy().reshape(shape)
    return sigma


def price_net_prices(price_net: PriceNet, y: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Prices of the price network as a numpy array."""
    y_t, T_t, shape = _as_tensors(y, T)
    with torch.no_grad():
        return price_net(y_t, T_t).numpy().reshape(shape)


def iv_errors(c_pred: np.ndarray, data: dict, mask: np.ndarray) -> dict:
    """RMSE of true implied vols of predicted prices, against the clean and the observed quotes."""
    # convert the predicted prices to implied vols and compare with the quotes
    iv_pred = implied_vol(c_pred, data["y"][mask], data["T"][mask])
    valid = np.isfinite(iv_pred)
    err_clean = 100.0 * (iv_pred - data["iv_clean"][mask])[valid]
    err_obs = 100.0 * (iv_pred - data["iv_obs"][mask])[valid]
    return dict(clean=float(np.sqrt(np.mean(err_clean**2))), obs=float(np.sqrt(np.mean(err_obs**2))),
                n_invalid=int((~valid).sum()))


def reprice_with_solver(sigma_fn: SigmaCallable, data: dict) -> dict[str, np.ndarray]:
    """Solve Dupire from the payoff with this sigma and read off every quote."""
    solver = DupireCNSolver(n_y=REPRICE_N_Y)
    grid = solver.solve(lambda y, T: sigma_fn(y, np.full_like(y, T)), MATURITIES, dT=REPRICE_DT)
    return solver.evaluate(grid, MATURITIES, data["y"], data["T"])


def mean_squared_gradient(sigma_fn: SigmaCallable, YY: np.ndarray, TT: np.ndarray) -> float:
    """Mean |grad sigma|^2 in (vp per unit y or T)^2, by central differences at fixed y (not fixed z)."""
    h = SMOOTHNESS_STEP
    grad_y = 100.0 * (sigma_fn(YY + h, TT) - sigma_fn(YY - h, TT)) / (2.0 * h)
    grad_T = 100.0 * (sigma_fn(YY, TT + h) - sigma_fn(YY, TT - h)) / (2.0 * h)
    return float(np.mean(grad_y**2 + grad_T**2))


def arbitrage_fraction(price_net: PriceNet, YY: np.ndarray, TT: np.ndarray) -> float:
    """Fraction of grid points with calendar (c_T < 0) or butterfly (c_yy - c_y < 0) arbitrage."""
    y_t, T_t, _ = _as_tensors(YY, TT)
    d = price_derivatives(price_net, y_t, T_t)
    violated = (d["c_T"] < 0) | (d["c_yy"] - d["c_y"] < 0)
    return float(violated.detach().numpy().mean())


def evaluate_method(sigma_fn: SigmaCallable, price_net: PriceNet, data: dict, true_sigma: SigmaCallable,
                    vega_floor_fraction: float = 0.05) -> dict:
    """All metrics of one method on one data set, as one row for results.csv."""
    # sigma error on a grid that is 0.5 wider in z than the quotes; "inside" is the quoted region
    prepared = prepare_data(data, vega_floor_fraction)
    z_lo, z_hi = prepared["z_range"]
    YY, TT, ZZ = evaluation_grid(prepared["z_range"], prepared["T_range"], n=100, z_pad=0.5)
    inside = (ZZ >= z_lo) & (ZZ <= z_hi)
    sigma_err = 100.0 * (sigma_fn(YY, TT) - true_sigma(YY, TT))
    YY_in, TT_in, _ = evaluation_grid(prepared["z_range"], prepared["T_range"], n=100)

    # sigma errors inside and outside the quoted band, smoothness and arbitrage
    row = dict(
        sigma_rmse=float(np.sqrt(np.mean(sigma_err[inside] ** 2))),
        sigma_max=float(np.abs(sigma_err[inside]).max()),
        sigma_rmse_outer=float(np.sqrt(np.mean(sigma_err[~inside] ** 2))),
        smoothness=mean_squared_gradient(sigma_fn, YY_in, TT_in),
        smoothness_true=mean_squared_gradient(true_sigma, YY_in, TT_in),
        arbitrage_fraction=arbitrage_fraction(price_net, YY_in, TT_in),
    )
    # reprice with the solver, then implied-vol errors on the two held-out sets
    c_solver = reprice_with_solver(sigma_fn, data)
    for split in ("test_strike", "test_maturity"):
        mask = data["split"] == SPLIT_CODES[split]
        direct = iv_errors(price_net_prices(price_net, data["y"][mask], data["T"][mask]), data, mask)
        solver = iv_errors(c_solver[mask], data, mask)
        row[f"direct_{split}_clean"], row[f"direct_{split}_obs"] = direct["clean"], direct["obs"]
        row[f"reprice_{split}_clean"], row[f"reprice_{split}_obs"] = solver["clean"], solver["obs"]
        row[f"reprice_{split}_invalid"] = solver["n_invalid"] + direct["n_invalid"]
    return row


def true_sigma_monitor(data: dict, true_sigma: SigmaCallable, vega_floor_fraction: float = 0.05):
    """Diagnostic only: true-sigma RMSE (vp) on the evaluation region, logged into the training history.

    Training never reads it; it exists to test whether validation price error tracks sigma quality.
    Stage 1 logs R0's sigma (Dupire on the price net), later stages the vol network's sigma.
    """
    prepared = prepare_data(data, vega_floor_fraction)
    YY, TT, _ = evaluation_grid(prepared["z_range"], prepared["T_range"], n=100)
    truth = true_sigma(YY, TT)

    def monitor(price_net: PriceNet, vol_net: VolNet, stage: str) -> dict:
        sigma_fn = r0_net_sigma(price_net) if stage in ("stage1", "lbfgs_stage1") else vol_net_sigma(vol_net)
        return dict(sigma_rmse=float(np.sqrt(np.mean((100.0 * (sigma_fn(YY, TT) - truth)) ** 2))))

    return monitor


# ---- sigma error against maturity, and how well each method satisfies the strong PDE ----

# Log-spaced so the short maturities, where STWF's T = 0 treatment should matter, are resolved
PROFILE_MATURITIES = np.geomspace(1.0 / 52.0, 2.0, 60)
# The first band lies below the first quote (T_1 = 1/12): outside Omega_eval, sigma is not identified there
MATURITY_BANDS = {"unquoted": (1.0 / 52.0, 1.0 / 12.0), "short": (1.0 / 12.0, 0.25), "mid": (0.25, 1.0), "long": (1.0, 2.0)}


def sigma_error_by_maturity(sigma_fn: SigmaCallable, true_sigma: SigmaCallable, z_range: tuple[float, float],
                            maturities: np.ndarray, n_z: int = 100) -> np.ndarray:
    """RMS sigma error (vp) over the quoted z-band, at each maturity."""
    z = np.linspace(z_range[0], z_range[1], n_z)
    TT, ZZ = np.meshgrid(maturities, z, indexing="ij")
    YY = 0.2 * np.sqrt(TT) * ZZ
    error = 100.0 * (sigma_fn(YY, TT) - true_sigma(YY, TT))
    return np.sqrt(np.mean(error**2, axis=1))


def sigma_error_bands(sigma_fn: SigmaCallable, true_sigma: SigmaCallable, z_range: tuple[float, float],
                      n_T: int = 50) -> dict[str, float]:
    """sigma-RMSE (vp) per maturity band, uniform in T within each band like the Omega_eval metric."""
    out = {}
    for band, (T_lo, T_hi) in MATURITY_BANDS.items():
        per_T = sigma_error_by_maturity(sigma_fn, true_sigma, z_range, np.linspace(T_lo, T_hi, n_T))
        out[f"sigma_rmse_{band}"] = float(np.sqrt(np.mean(per_T**2)))
    return out


def pde_residual_stats(price_net: PriceNet, vol_net: VolNet, YY: np.ndarray, TT: np.ndarray) -> dict[str, float]:
    """Strong Dupire residual of a (price net, vol net) pair in vol points, on a grid that includes
    maturities between the quotes: what each PINN actually enforces pointwise."""
    y_t, T_t, _ = _as_tensors(YY, TT)
    d = price_derivatives(price_net, y_t, T_t)
    sigma = vol_net(y_t, T_t)
    residual = RESIDUAL_TO_VOLPTS * torch.sqrt(T_t) * (d["c_T"] - 0.5 * sigma**2 * (d["c_yy"] - d["c_y"]))
    residual = residual.detach().numpy()
    return dict(pde_residual_rms=float(np.sqrt(np.mean(residual**2))), pde_residual_max=float(np.abs(residual).max()))
