"""Phase 1 verification: steps 1.1 sanity, 1.2 (Dupire in y and K form), 1.4 (solver, MC).

Writes results/phase1_checks.json and prints a summary. Run from finalproject/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.black_scholes import c_bs, implied_vol, vega_c  # noqa: E402
from lvpinn.data_generation import B_SOLVER_LEVELS, DIVIDEND, MATURITIES, RATE, S0, full_grid  # noqa: E402
from lvpinn.monte_carlo import mc_prices  # noqa: E402
from lvpinn.solver import DupireCNSolver  # noqa: E402
from lvpinn.surfaces import surface_a_price, surface_a_sigma, surface_b_sigma  # noqa: E402

T_START_SMOOTH = 1.0 / 52.0
RESOLUTIONS = ((601, 1.0 / 500.0), (1201, 1.0 / 1000.0), (2401, 1.0 / 2000.0), (4801, 1.0 / 4000.0))


def vol_points(price_error: np.ndarray, y: np.ndarray, T: np.ndarray, iv: np.ndarray) -> np.ndarray:
    return 100.0 * price_error / vega_c(y, T, iv)


def check_black_scholes() -> dict:
    # Sample within 3 total std devs of the money: further in, vega ~ 1e-11 and the implied vol
    # is numerically undefined, which says nothing about the code.
    rng = np.random.default_rng(0)
    T = rng.uniform(1 / 12, 2, 200)
    s = rng.uniform(0.1, 0.5, 200)
    y = rng.uniform(-3, 3, 200) * s * np.sqrt(T)
    c = c_bs(y, T, s)
    put = c - (1.0 - np.exp(y))
    put_direct = np.exp(y) * c_bs(-y, T, s)  # BS put–call symmetry, independent of the parity line above
    h = 1e-6
    vega_fd = (c_bs(y, T, s + h) - c_bs(y, T, s - h)) / (2 * h)
    return dict(
        iv_roundtrip_max_abs=float(np.nanmax(np.abs(implied_vol(c, y, T) - s))),
        put_call_symmetry_max_abs=float(np.max(np.abs(put - put_direct))),
        vega_vs_fd_max_rel=float(np.max(np.abs(vega_fd / vega_c(y, T, s) - 1.0))),
    )


def check_dupire_coordinates() -> dict:
    """Step 1.2: closed-form Surface A satisfies (3) in y and (2) in K (r = 3%, q = 1%)."""
    result = _dupire_residuals(h=1e-4, h_K=1e-2, h_T=1e-4)
    # Halving every step should cut a pure truncation error by ~4x; otherwise the residual is not FD error
    halved = _dupire_residuals(h=5e-5, h_K=5e-3, h_T=5e-5)
    result["y_form_ratio_when_h_halved"] = result["y_form_max_abs_residual"] / halved["y_form_max_abs_residual"]
    result["K_form_ratio_when_h_halved"] = result["K_form_max_abs_residual"] / halved["K_form_max_abs_residual"]
    return result


def _dupire_residuals(h: float, h_K: float, h_T: float) -> dict:
    T_pts = MATURITIES
    z_pts = np.array([-2.5, -1.5, -0.5, 0.0, 0.5, 1.5])
    TT, ZZ = np.meshgrid(T_pts, z_pts, indexing="ij")
    YY = 0.2 * np.sqrt(TT) * ZZ
    c = surface_a_price
    c_T = (c(YY, TT + h) - c(YY, TT - h)) / (2 * h)
    c_y = (c(YY + h, TT) - c(YY - h, TT)) / (2 * h)
    c_yy = (c(YY + h, TT) - 2 * c(YY, TT) + c(YY - h, TT)) / h**2
    residual_y = c_T - 0.5 * surface_a_sigma(YY, TT) ** 2 * (c_yy - c_y)

    def call_price(K: np.ndarray, T: np.ndarray) -> np.ndarray:
        forward = S0 * np.exp((RATE - DIVIDEND) * T)
        return S0 * np.exp(-DIVIDEND * T) * surface_a_price(np.log(K / forward), T)

    KK = S0 * np.exp((RATE - DIVIDEND) * TT) * np.exp(YY)
    C = call_price(KK, TT)
    C_T = (call_price(KK, TT + h_T) - call_price(KK, TT - h_T)) / (2 * h_T)
    C_K = (call_price(KK + h_K, TT) - call_price(KK - h_K, TT)) / (2 * h_K)
    C_KK = (call_price(KK + h_K, TT) - 2 * C + call_price(KK - h_K, TT)) / h_K**2
    sigma_K = surface_a_sigma(np.log(KK / (S0 * np.exp((RATE - DIVIDEND) * TT))), TT)
    residual_K = C_T - (0.5 * sigma_K**2 * KK**2 * C_KK - (RATE - DIVIDEND) * KK * C_K - DIVIDEND * C)
    return dict(
        n_points=int(YY.size),
        y_form_max_abs_residual=float(np.abs(residual_y).max()),
        y_form_max_abs_c_T=float(np.abs(c_T).max()),
        K_form_max_abs_residual=float(np.abs(residual_K).max()),
        K_form_max_abs_C_T=float(np.abs(C_T).max()),
        y_form_wrong_sigma_max_abs_residual=float(np.abs(c_T - 0.5 * (1.05 * surface_a_sigma(YY, TT)) ** 2 * (c_yy - c_y)).max()),
    )


def convergence_study(grid: dict, exact_c: np.ndarray, iv: np.ndarray, start_smooth: bool) -> list[dict]:
    rows, previous = [], None
    for n_y, dT in RESOLUTIONS:
        solver = DupireCNSolver(n_y=n_y)
        t0 = time.perf_counter()
        if start_smooth:
            solution = solver.solve(surface_a_sigma, MATURITIES, dT=dT, n_rannacher=0,
                                    T_start=T_START_SMOOTH, c_start=surface_a_price(solver.y, T_START_SMOOTH))
        else:
            solution = solver.solve(surface_a_sigma, MATURITIES, dT=dT)
        elapsed = time.perf_counter() - t0
        error = solver.evaluate(solution, MATURITIES, grid["y"], grid["T"]) - exact_c
        max_err = float(np.abs(error).max())
        rows.append(dict(
            n_y=n_y, dT=dT, seconds=round(elapsed, 3),
            max_abs_err_c=max_err,
            max_abs_err_volpts=float(np.abs(vol_points(error, grid["y"], grid["T"], iv)).max()),
            max_abs_err_c_T_1m=float(np.abs(error[grid["mat_idx"] == 0]).max()),
            observed_order=None if previous is None else float(np.log2(previous / max_err)),
        ))
        previous = max_err
    return rows


def surface_b_self_convergence(grid: dict) -> dict:
    values = {}
    for n_y, dT in RESOLUTIONS:
        solver = DupireCNSolver(n_y=n_y)
        values[n_y] = solver.evaluate(solver.solve(surface_b_sigma, MATURITIES, dT=dT), MATURITIES, grid["y"], grid["T"])
    diffs = {f"{a}->{b}": float(np.abs(values[b] - values[a]).max()) for (a, _), (b, _) in zip(RESOLUTIONS[:-1], RESOLUTIONS[1:])}
    richardson_coarse = (4 * values[2401] - values[1201]) / 3
    (n_coarse, _), (n_fine, _) = B_SOLVER_LEVELS
    richardson_used = (4 * values[n_fine] - values[n_coarse]) / 3
    return dict(
        successive_max_diffs=diffs,
        richardson_1201_2401_vs_2401_4801_max_abs=float(np.abs(richardson_coarse - richardson_used).max()),
        plain_4801_vs_richardson_max_abs=float(np.abs(values[4801] - richardson_used).max()),
    ), richardson_used


def mc_comparison(sigma_fn, reference_c: np.ndarray, grid: dict, seeds: tuple[int, ...] = (2026,)) -> dict:
    """Plan step 1.4(b) uses one batch of 2e5 paths. With several seeds, batches are pooled:
    all strikes of one batch share paths, so per-batch z-scores are strongly correlated and a
    single batch can show a common offset; independent batches separate that from real bias."""
    y_by_maturity = [grid["y"][grid["mat_idx"] == k] for k in range(MATURITIES.size)]
    t0 = time.perf_counter()
    batch_means, batch_ses = [], []
    for seed in seeds:
        prices, std_errors = mc_prices(sigma_fn, MATURITIES, y_by_maturity, n_pairs=100_000, dt=1 / 1000, seed=seed)
        batch_means.append(np.concatenate(prices))
        batch_ses.append(np.concatenate(std_errors))
    elapsed = time.perf_counter() - t0
    mc = np.mean(batch_means, axis=0)
    se = np.sqrt(np.sum(np.square(batch_ses), axis=0)) / len(seeds)
    z = (mc - reference_c) / se
    per_batch_frac_within_3se = [float(np.mean(np.abs((m - reference_c) / s) < 3)) for m, s in zip(batch_means, batch_ses)]
    return dict(
        n_batches_of_2e5_paths=len(seeds),
        per_batch_frac_within_3se=per_batch_frac_within_3se,
        seconds=round(elapsed, 1),
        n_quotes=int(z.size),
        frac_within_3se=float(np.mean(np.abs(z) < 3)),
        n_beyond_3se=int(np.sum(np.abs(z) >= 3)),
        max_abs_z=float(np.abs(z).max()),
        mean_z=float(z.mean()),
        frac_positive_z=float(np.mean(z > 0)),
        se_range=[float(se.min()), float(se.max())],
        max_abs_diff_c=float(np.abs(mc - reference_c).max()),
        z_by_maturity_mean=[float(z[grid["mat_idx"] == k].mean()) for k in range(MATURITIES.size)],
    )


def main() -> None:
    grid = full_grid()
    exact_a = surface_a_price(grid["y"], grid["T"])
    iv_a = implied_vol(exact_a, grid["y"], grid["T"])

    results = dict(black_scholes=check_black_scholes(), dupire_coordinates=check_dupire_coordinates())
    results["solver_A_from_payoff"] = convergence_study(grid, exact_a, iv_a, start_smooth=False)
    results["solver_A_from_T0_1_52"] = convergence_study(grid, exact_a, iv_a, start_smooth=True)
    results["solver_B_self_convergence"], c_b = surface_b_self_convergence(grid)
    iv_b = implied_vol(c_b, grid["y"], grid["T"])
    results["mc_vs_closed_form_A"] = mc_comparison(surface_a_sigma, exact_a, grid)
    results["mc_vs_solver_B"] = mc_comparison(surface_b_sigma, c_b, grid, seeds=(2026, 2027, 2028, 2029, 2030))
    results["surface_ranges_on_quote_grid"] = dict(
        A_sigma=[float(surface_a_sigma(grid["y"], grid["T"]).min()), float(surface_a_sigma(grid["y"], grid["T"]).max())],
        B_sigma=[float(surface_b_sigma(grid["y"], grid["T"]).min()), float(surface_b_sigma(grid["y"], grid["T"]).max())],
        A_iv=[float(np.nanmin(iv_a)), float(np.nanmax(iv_a))],
        B_iv=[float(np.nanmin(iv_b)), float(np.nanmax(iv_b))],
        A_sigma_atm_by_T=[float(v) for v in surface_a_sigma(np.zeros_like(MATURITIES), MATURITIES)],
    )

    out = ROOT / "results" / "phase1_checks.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
