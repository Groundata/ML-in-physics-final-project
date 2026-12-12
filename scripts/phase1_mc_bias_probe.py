"""Is MC minus solver on Surface B a bias or noise? Ten independent 2e5-path batches per dt.

A real Euler bias would grow ~linearly with dt; a solver bias would not depend on dt at all.
Run from finalproject/. Output: results/phase1_mc_bias_probe.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.data_generation import MATURITIES, clean_normalised_prices, full_grid  # noqa: E402
from lvpinn.monte_carlo import mc_prices  # noqa: E402
from lvpinn.surfaces import surface_b_sigma  # noqa: E402

BATCH_SEEDS = range(10, 20)


def main() -> None:
    grid = full_grid()
    reference = clean_normalised_prices("B", grid["y"], grid["T"])
    y_by_maturity = [grid["y"][grid["mat_idx"] == k] for k in range(MATURITIES.size)]
    rows = []
    for dt in (1 / 1000, 1 / 250, 1 / 62.5):
        batches = np.array([np.concatenate(mc_prices(surface_b_sigma, MATURITIES, y_by_maturity, dt=dt, seed=s)[0]) for s in BATCH_SEEDS])
        diff = batches.mean(axis=0) - reference
        # The across-quote mean of diff is one number per batch; its spread across batches is its SE
        per_batch_mean_diff = (batches - reference).mean(axis=1)
        rows.append(dict(
            dt=dt,
            n_paths=int(2e5 * len(BATCH_SEEDS)),
            mean_diff=float(diff.mean()),
            se_of_mean_diff=float(per_batch_mean_diff.std(ddof=1) / np.sqrt(len(BATCH_SEEDS))),
            max_abs_diff=float(np.abs(diff).max()),
        ))
        print(rows[-1])
    (ROOT / "results" / "phase1_mc_bias_probe.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
