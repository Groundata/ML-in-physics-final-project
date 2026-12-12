"""Collect Phase 5 runs into results/phase5_results.csv and compare with Phase 3 Strong/R0 on the same data and seed.

Also prints sigma-RMSE by maturity band (where STWF's exact T = 0 treatment could matter). Single seeds:
descriptive only, no significance claims. Run from finalproject/: python3 scripts/phase5_summary.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.data_generation import load_dataset  # noqa: E402
from lvpinn.evaluation import r0_net_sigma, vol_net_sigma  # noqa: E402
from lvpinn.experiments import load_models, load_phase5_models  # noqa: E402
from lvpinn.surfaces import SIGMA_FUNCTIONS  # noqa: E402
from lvpinn.training import evaluation_grid, prepare_data  # noqa: E402

BANDS = ((1 / 12, 0.25), (0.25, 1.0), (1.0, 2.0))
COLUMNS = ["surface", "eta", "seed", "method", "tag", "lambda_r", "lambda_s", "sigma_rmse", "sigma_max", "sigma_rmse_outer",
           "val_iv_rmse", "reprice_test_strike_clean", "reprice_test_maturity_clean", "smoothness", "smoothness_true",
           "arbitrage_fraction", "train_seconds", "lbfgs_status"]


def rmse_by_band(sigma_fn, surface: str, data: dict) -> list[float]:
    prepared = prepare_data(data, 0.05)
    YY, TT, _ = evaluation_grid(prepared["z_range"], prepared["T_range"], n=100)
    err = 100.0 * (sigma_fn(YY, TT) - SIGMA_FUNCTIONS[surface](YY, TT))
    return [float(np.sqrt(np.mean(err[(TT >= lo) & (TT <= hi)] ** 2))) for lo, hi in BANDS]


def main() -> None:
    rows = [json.loads(path.read_text())["row"] for path in sorted((ROOT / "results" / "phase5" / "runs").glob("*.json"))]
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "results" / "phase5_results.csv", index=False)
    phase3 = pd.read_csv(ROOT / "results" / "results.csv")
    phase3 = phase3[(phase3.variant == "default") & (phase3.n_strikes == 21) & (phase3.n_mats == 8)]

    print("Non-tuning runs, with Phase 3 Strong and R0 on the same data set and seed (vp):")
    band_names = [f"σ T∈[{lo:.2f},{hi:.2f}]" for lo, hi in BANDS]
    table = []
    for row in rows:
        if row["tag"].startswith("tune"):
            continue
        key = dict(surface=row["surface"], eta=row["eta"], seed=row["seed"])
        data = load_dataset(ROOT / "data" / f"{row['surface']}_eta{row['eta']:g}_n21x8_seed{row['seed']}.npz")
        price_net, vol_net = load_phase5_models(ROOT / "models" / "phase5" / f"{row['surface']}_eta{row['eta']:g}_n21x8_seed{row['seed']}_{row['method']}_{row['tag']}.pt")
        table.append({**{c: row[c] for c in COLUMNS}, **dict(zip(band_names, rmse_by_band(vol_net_sigma(vol_net), row["surface"], data)))})
        if row["tag"] == "regress":
            continue
        reference = phase3[(phase3.surface == key["surface"]) & (phase3.eta == key["eta"]) & (phase3.seed == key["seed"])]
        if any(entry["tag"] == "phase3" and entry["surface"] == key["surface"] and entry["eta"] == key["eta"] for entry in table):
            continue
        job = dict(surface=key["surface"], eta=key["eta"], n_strikes=21, n_mats=8, seed=key["seed"], variant="default")
        p3_price, p3_vol, p3_stage1 = load_models(ROOT, job)
        for method, sigma_fn in (("Strong", vol_net_sigma(p3_vol)), ("R0", r0_net_sigma(p3_stage1))):
            ref = reference[reference.method == method].iloc[0].to_dict()
            ref.update(tag="phase3", lambda_r=1.0, lambda_s=0.0, val_iv_rmse=np.nan)
            table.append({**{c: ref.get(c) for c in COLUMNS}, **dict(zip(band_names, rmse_by_band(sigma_fn, key["surface"], data)))})
    out = pd.DataFrame(table).sort_values(["surface", "eta", "tag", "method"])
    out.to_csv(ROOT / "results" / "phase5_comparison.csv", index=False)
    show = ["surface", "eta", "method", "tag", "sigma_rmse", "sigma_max", *band_names, "reprice_test_strike_clean",
            "reprice_test_maturity_clean", "arbitrage_fraction", "train_seconds", "lbfgs_status"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out[show].round(3).to_string(index=False))
    lines = ["| " + " | ".join(show) + " |", "|" + "---|" * len(show)]
    for _, entry in out[show].round(3).iterrows():
        lines.append("| " + " | ".join(str(value) for value in entry.tolist()) + " |")
    (ROOT / "results" / "phase5_comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
