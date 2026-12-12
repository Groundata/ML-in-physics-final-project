"""Phase 6 post-processing from saved models and logs (no training).

For every Phase 3 data set (and the lambda_s ablation): R0 and Strong from models/phase3, and, on the main
runs covered by the weak-form sweep, WF and STWF from models/phase5/*_sweep.pt. Computes:
- sigma-RMSE against maturity (60 log-spaced T on [1/52, 2], RMS over the quoted z-band)   -> F8
- sigma-RMSE per maturity band (unquoted [1/52, 1/12], short, mid, long)
- the strong Dupire residual (RMS, max) on the 100 x 100 Omega_eval grid (PINNs only)
- the runtime split: stage 1 from the Phase 3 log of the same data set (stage 1 is shared), stages
  2 + 3 from the method's own log. All runs used 4 in parallel x 3 threads.

Run from finalproject/ after the sweep:  python3 scripts/phase6_postprocess.py
Writes results/phase6_extra.csv and results/phase6_profiles.csv.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.data_generation import dataset_name, load_dataset  # noqa: E402
from lvpinn.evaluation import (  # noqa: E402
    PROFILE_MATURITIES, pde_residual_stats, r0_net_sigma, sigma_error_bands, sigma_error_by_maturity, vol_net_sigma,
)
from lvpinn.experiments import job_list, load_models, load_phase5_models, phase5_jobs, phase5_run_name, run_name  # noqa: E402
from lvpinn.surfaces import SIGMA_FUNCTIONS  # noqa: E402
from lvpinn.training import DEFAULT_CONFIG, evaluation_grid, prepare_data  # noqa: E402

KEYS = ["surface", "eta", "n_strikes", "n_mats", "seed", "variant", "method"]
LOG_TIME = re.compile(r"\] (\w+)(?: \((\w+)\))?: .*?, (\d+)s$")


def stage_times(log_path: Path) -> dict[str, float]:
    """Cumulative seconds at the end of each stage, from a training log."""
    times = {}
    for line in log_path.read_text().splitlines():
        match = LOG_TIME.search(line)
        if match:
            times[match.group(1)] = float(match.group(3))
    return times


def main() -> None:
    extra, profiles = [], []
    sweep = {(job["surface"], job["eta"], job["n_strikes"], job["n_mats"], job["seed"], job["method"]): job
             for job in phase5_jobs("sweep")}
    for job in job_list():
        dataset = dataset_name(job["surface"], job["eta"], job["n_strikes"], job["n_mats"], job["seed"])
        data = load_dataset(ROOT / "data" / f"{dataset}.npz")
        prepared = prepare_data(data, DEFAULT_CONFIG["vega_floor_fraction"])
        YY, TT, _ = evaluation_grid(prepared["z_range"], prepared["T_range"], n=100)
        true_sigma = SIGMA_FUNCTIONS[job["surface"]]
        price_net, vol_net, stage1_net = load_models(ROOT, job)
        phase3_times = stage_times(ROOT / "results" / "phase3" / "logs" / f"{run_name(job)}.txt")
        stage1_seconds = phase3_times["lbfgs_stage1"]

        methods = {"Strong": (vol_net_sigma(vol_net), price_net, vol_net, phase3_times["lbfgs"] - stage1_seconds)}
        if job["variant"] == "default":
            methods["R0"] = (r0_net_sigma(stage1_net), None, None, 0.0)
            for method in ("WF", "STWF"):
                key = (job["surface"], job["eta"], job["n_strikes"], job["n_mats"], job["seed"], method)
                if key not in sweep:  # the weak-form sweep covers the main runs only
                    continue
                name = phase5_run_name(sweep[key])
                if not (ROOT / "models" / "phase5" / f"{name}.pt").exists():
                    print(f"  missing (sweep not finished?): {name}", flush=True)
                    continue
                weak_price, weak_vol = load_phase5_models(ROOT / "models" / "phase5" / f"{name}.pt")
                methods[method] = (vol_net_sigma(weak_vol), weak_price, weak_vol,
                                   stage_times(ROOT / "results" / "phase5" / "logs" / f"{name}.txt")["lbfgs"])

        for method, (sigma_fn, method_price, method_vol, later_seconds) in methods.items():
            keys = dict(surface=job["surface"], eta=job["eta"], n_strikes=job["n_strikes"], n_mats=job["n_mats"],
                        seed=job["seed"], variant=job["variant"], method=method)
            row = dict(keys, **sigma_error_bands(sigma_fn, true_sigma, prepared["z_range"]),
                       stage1_seconds=stage1_seconds, later_stages_seconds=later_seconds,
                       total_seconds=stage1_seconds + later_seconds)
            if method_vol is not None:
                row.update(pde_residual_stats(method_price, method_vol, YY, TT))
            extra.append(row)
            per_T = sigma_error_by_maturity(sigma_fn, true_sigma, prepared["z_range"], PROFILE_MATURITIES)
            profiles.extend(dict(keys, T=float(T), sigma_rmse_at_T=float(value)) for T, value in zip(PROFILE_MATURITIES, per_T))
        print(f"{run_name(job)}: {', '.join(methods)}", flush=True)

    pd.DataFrame(extra).to_csv(ROOT / "results" / "phase6_extra.csv", index=False)
    pd.DataFrame(profiles).to_csv(ROOT / "results" / "phase6_profiles.csv", index=False)
    print(f"wrote {len(extra)} rows to results/phase6_extra.csv")


if __name__ == "__main__":
    main()
