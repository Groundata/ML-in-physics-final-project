"""Synthetic quote data sets.

Every file contains the training pool for its sparsity level plus the *same* test set:
test strikes (full-grid index i % 4 == 1) at all 8 maturities and the whole T = 9/12 slice.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

from .black_scholes import c_bs, implied_vol, vega_c
from .solver import DupireCNSolver
from .surfaces import MIX_VOLS, MIX_WEIGHTS, SIGMA_FUNCTIONS, SKEW_PARAMS, surface_a_price

PACKAGE_DIR = Path(__file__).resolve().parent

# the quote grid: maturities in years, strikes in standardised moneyness z, market parameters, noise levels
MATURITIES = np.array([1, 2, 3, 6, 9, 12, 18, 24]) / 12.0
Z_GRID = np.linspace(-2.5, 1.5, 21)
Z_SCALE_VOL = 0.2
S0, RATE, DIVIDEND = 100.0, 0.03, 0.01
TICK = 0.01
ETAS = (0.0, 0.25, 0.5, 1.0)
SEEDS = (0, 1, 2, 3, 4)
SURFACES = ("A", "B")

# which strikes and maturities are kept at each sparsity level, and the held-out maturity
STRIKE_SUBSETS = {21: np.arange(21), 11: np.arange(0, 21, 2), 6: np.arange(0, 21, 4)}
MATURITY_SUBSETS = {8: np.arange(8), 4: np.array([0, 2, 5, 7])}
TEST_MATURITY_INDEX = 4  # T = 9/12
VALIDATION_FRACTION = 0.15

SPLIT_CODES = {"train": 0, "val": 1, "test_strike": 2, "test_maturity": 3}

# B prices: Richardson extrapolation of two 2nd-order CN solutions (grid points, time step)
B_SOLVER_LEVELS = ((2401, 1.0 / 2000.0), (4801, 1.0 / 4000.0))


def code_version() -> str:
    """Short hash of the generating source files, stored in each data set's metadata ("unavailable" in a notebook)."""
    paths = [PACKAGE_DIR / name for name in ("black_scholes.py", "surfaces.py", "solver.py", "data_generation.py")]
    if not all(path.exists() for path in paths):
        return "unavailable"
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def full_grid() -> dict[str, np.ndarray]:
    """Maturity-major flattened 8 x 21 quote grid."""
    # every (maturity, strike) pair, then y, the forward, the discount factor and the strike K
    mat_idx, strike_idx = np.meshgrid(np.arange(MATURITIES.size), np.arange(Z_GRID.size), indexing="ij")
    mat_idx, strike_idx = mat_idx.ravel(), strike_idx.ravel()
    T = MATURITIES[mat_idx]
    z = Z_GRID[strike_idx]
    y = Z_SCALE_VOL * np.sqrt(T) * z
    forward = S0 * np.exp((RATE - DIVIDEND) * T)
    discount = np.exp(-RATE * T)
    return dict(mat_idx=mat_idx, strike_idx=strike_idx, T=T, z=z, y=y, F=forward, D=discount, K=forward * np.exp(y))


def clean_normalised_prices(surface: str, y: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Noise-free prices: closed form for A, the CN solver with Richardson extrapolation for B."""
    if surface == "A":
        return surface_a_price(y, T)
    # solve on a coarse and a fine grid and combine them to cancel the leading error
    solutions = []
    for n_y, dT in B_SOLVER_LEVELS:
        solver = DupireCNSolver(n_y=n_y)
        grid = solver.solve(SIGMA_FUNCTIONS["B"], MATURITIES, dT=dT)
        solutions.append(solver.evaluate(grid, MATURITIES, y, T))
    coarse, fine = solutions
    return (4.0 * fine - coarse) / 3.0


def price_scale(T: np.ndarray) -> np.ndarray:
    """C = S0 e^{-qT} c."""
    return S0 * np.exp(-DIVIDEND * T)


def noisy_quotes(clean: dict[str, np.ndarray], eta: float, standard_normals: np.ndarray) -> dict[str, np.ndarray]:
    """Perturb implied vol, reprice, round to the tick (eta > 0 only), recompute everything observable."""
    # perturb the implied vol, with more noise in the wings
    y, T, z = clean["y"], clean["T"], clean["z"]
    scale = price_scale(T)
    wing_factor = 1.0 + 0.5 * np.abs(z)
    iv_perturbed = clean["iv_clean"] + 0.01 * eta * wing_factor * standard_normals
    if eta == 0.0:
        # eta = 0 is exactly clean by design: no tick rounding
        c_obs = clean["c_clean"].copy()
        n_clipped = 0
    else:
        # reprice, round to the tick, and keep every price above intrinsic value
        C_unrounded = scale * c_bs(y, T, iv_perturbed)
        C_obs = np.round(C_unrounded / TICK) * TICK
        intrinsic = scale * np.maximum(1.0 - np.exp(y), 0.0)
        below = C_obs <= intrinsic
        n_clipped = int(below.sum())
        C_obs[below] = np.ceil(intrinsic[below] / TICK) * TICK + TICK
        c_obs = C_obs / scale
    # what an observer would compute from the rounded price: implied vol, vega and a half-spread
    iv_obs = implied_vol(c_obs, y, T)
    vega_obs_c = vega_c(y, T, iv_obs)
    half_spread_c = 0.01 * max(eta, 0.1) * wing_factor * vega_obs_c
    return dict(
        c=c_obs,
        C=c_obs * scale,
        iv_perturbed=iv_perturbed,
        iv_obs=iv_obs,
        vega_c=vega_obs_c,
        vega_C=vega_obs_c * scale,
        half_spread_c=half_spread_c,
        half_spread_C=half_spread_c * scale,
        n_clipped=np.array(n_clipped),
    )


def assign_splits(grid: dict[str, np.ndarray], n_strikes: int, n_mats: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (row mask into the full grid, split code per kept row)."""
    # test sets: the whole 9-month slice and every 4th strike at the other maturities
    is_test_maturity = grid["mat_idx"] == TEST_MATURITY_INDEX
    is_test_strike = (grid["strike_idx"] % 4 == 1) & ~is_test_maturity
    # the pool (train + validation): the quotes of this sparsity level that are not test quotes
    in_pool = (
        np.isin(grid["strike_idx"], STRIKE_SUBSETS[n_strikes])
        & np.isin(grid["mat_idx"], MATURITY_SUBSETS[n_mats])
        & ~is_test_maturity
        & ~is_test_strike
    )
    keep = in_pool | is_test_strike | is_test_maturity
    split = np.full(grid["T"].size, -1)
    split[is_test_maturity] = SPLIT_CODES["test_maturity"]
    split[is_test_strike] = SPLIT_CODES["test_strike"]
    # pick 15% of the pool at random as validation, the rest is training
    pool_rows = np.flatnonzero(in_pool)
    rng = np.random.default_rng([seed, 1000 + n_strikes, n_mats])
    n_val = int(round(VALIDATION_FRACTION * pool_rows.size))
    val_rows = rng.choice(pool_rows, size=n_val, replace=False)
    split[pool_rows] = SPLIT_CODES["train"]
    split[val_rows] = SPLIT_CODES["val"]
    return keep, split[keep]


def dataset_name(surface: str, eta: float, n_strikes: int, n_mats: int, seed: int) -> str:
    """File name of a data set, e.g. A_eta0.5_n21x8_seed0."""
    return f"{surface}_eta{eta:g}_n{n_strikes}x{n_mats}_seed{seed}"


def save_dataset(directory: Path, name: str, arrays: dict[str, np.ndarray], metadata: dict) -> None:
    """Save the arrays as .npz and the metadata as .json."""
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / f"{name}.npz", **arrays)
    (directory / f"{name}.json").write_text(json.dumps(metadata, indent=2))


def load_dataset(path: str | Path) -> dict[str, np.ndarray]:
    """Load a data set as a dict of arrays."""
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


# ---------------------------------------------------------------- generating every data set
SURFACE_STREAM = {"A": 0, "B": 1}
ARRAY_FIELDS_FROM_CLEAN = ("mat_idx", "strike_idx", "T", "z", "y", "F", "D", "K", "c_clean", "C_clean", "iv_clean", "sigma_true")
ARRAY_FIELDS_FROM_NOISY = ("c", "C", "iv_perturbed", "iv_obs", "vega_c", "vega_C", "half_spread_c", "half_spread_C")


def clean_surface(surface: str) -> dict[str, np.ndarray]:
    """The full grid with clean prices, clean implied vols and the true local vol."""
    grid = full_grid()
    c_clean = clean_normalised_prices(surface, grid["y"], grid["T"])
    grid.update(
        c_clean=c_clean,
        C_clean=c_clean * price_scale(grid["T"]),
        iv_clean=implied_vol(c_clean, grid["y"], grid["T"]),
        sigma_true=SIGMA_FUNCTIONS[surface](grid["y"], grid["T"]),
    )
    if np.isnan(grid["iv_clean"]).any():
        raise RuntimeError(f"clean implied vol failed on surface {surface}")
    return grid


def dataset_metadata(surface: str, eta: float, n_strikes: int, n_mats: int, seed: int, split: np.ndarray,
                     n_clipped: int, version: str) -> dict:
    """Everything needed to know how a data set was made."""
    return dict(
        surface=surface,
        eta_volpts=eta,
        n_strikes=n_strikes,
        n_maturities=n_mats,
        seed=seed,
        noise_stream=[seed, SURFACE_STREAM[surface]],
        validation_stream=[seed, 1000 + n_strikes, n_mats],
        S0=S0, r=RATE, q=DIVIDEND, tick=TICK,
        tick_rounding_applied=eta > 0.0,
        n_quotes_clipped_to_intrinsic_plus_tick=n_clipped,
        maturities=MATURITIES.tolist(),
        z_grid=Z_GRID.tolist(),
        z_scale_vol=Z_SCALE_VOL,
        strike_subset_indices=STRIKE_SUBSETS[n_strikes].tolist(),
        maturity_subset_indices=MATURITY_SUBSETS[n_mats].tolist(),
        test_strike_rule="strike_idx % 4 == 1, at all 8 maturities",
        test_maturity_index=TEST_MATURITY_INDEX,
        validation_fraction=VALIDATION_FRACTION,
        split_codes=SPLIT_CODES,
        split_counts={name: int(np.sum(split == code)) for name, code in SPLIT_CODES.items()},
        noise_model="iv += 0.01*eta*(1+0.5|z|)*N(0,1); half_spread = 0.01*max(eta,0.1)*(1+0.5|z|)*vega(iv_obs)",
        surface_params=(dict(weights=MIX_WEIGHTS.tolist(), vols=MIX_VOLS.tolist()) if surface == "A" else SKEW_PARAMS),
        clean_price_source=("closed form" if surface == "A" else f"CN Richardson of (n_y, dT) = {B_SOLVER_LEVELS}"),
        code_version=version,
        generated=date.today().isoformat(),
    )


def generate_all_datasets(data_dir: Path) -> dict:
    """Write every (surface, eta, sparsity, seed) data set. One noise draw per (surface, seed) is shared by all
    eta and sparsity levels (common random numbers), so sweeps are paired and sparse sets are exact subsets."""
    version = code_version()
    summary: dict = dict(code_version=version, files=0, noise=[])
    for surface in SURFACES:
        clean = clean_surface(surface)
        for seed in SEEDS:
            # one noise draw per (surface, seed), reused for every noise level
            standard_normals = np.random.default_rng([seed, SURFACE_STREAM[surface]]).standard_normal(clean["T"].size)
            for eta in ETAS:
                noisy = noisy_quotes(clean, eta, standard_normals)
                if np.isnan(noisy["iv_obs"]).any():
                    raise RuntimeError(f"implied vol failed: {surface} eta={eta} seed={seed}")
                # keep a summary of how large the noise and the tick rounding are
                tick_error_volpts = 100.0 * (noisy["iv_obs"] - noisy["iv_perturbed"])
                total_error_volpts = 100.0 * (noisy["iv_obs"] - clean["iv_clean"])
                summary["noise"].append(dict(
                    surface=surface, seed=seed, eta=eta,
                    n_clipped=int(noisy["n_clipped"]),
                    tick_err_volpts_rms=float(np.sqrt(np.mean(tick_error_volpts**2))),
                    tick_err_volpts_max=float(np.abs(tick_error_volpts).max()),
                    tick_err_volpts_max_at=dict(T=float(clean["T"][np.abs(tick_error_volpts).argmax()]),
                                                z=float(clean["z"][np.abs(tick_error_volpts).argmax()])),
                    total_err_volpts_rms=float(np.sqrt(np.mean(total_error_volpts**2))),
                ))
                # write one file per sparsity level
                for n_strikes in STRIKE_SUBSETS:
                    for n_mats in MATURITY_SUBSETS:
                        keep, split = assign_splits(clean, n_strikes, n_mats, seed)
                        arrays = {key: clean[key][keep] for key in ARRAY_FIELDS_FROM_CLEAN}
                        arrays.update({key: noisy[key][keep] for key in ARRAY_FIELDS_FROM_NOISY})
                        arrays["split"] = split
                        arrays.update(S0=np.array(S0), r=np.array(RATE), q=np.array(DIVIDEND), eta=np.array(eta), seed=np.array(seed))
                        name = dataset_name(surface, eta, n_strikes, n_mats, seed)
                        save_dataset(data_dir, name, arrays,
                                     dataset_metadata(surface, eta, n_strikes, n_mats, seed, split, int(noisy["n_clipped"]), version))
                        summary["files"] += 1
    return summary
