"""Does validation IV-RMSE track sigma quality? Uses the true-sigma trajectory logged in the v3 runs.

For each run and method (R0 = stage 1 + its L-BFGS, PINN = stage 2 + its L-BFGS), across all
recorded checkpoints:
- Spearman correlation between validation IV-RMSE and true sigma-RMSE, over the whole trajectory
  and over the late half only (after the fit has reached the noise level, where selection happens);
- sigma-RMSE at the final state (the v3 rule), at the best-validation checkpoint (the old rule),
  and the oracle minimum (needs the truth, so unavailable in practice).

Output: results/phase2_selection_diagnostic.json. Run from finalproject/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.data_generation import dataset_name  # noqa: E402

TAG = "_frozen_v3"
RUNS = (("A", 0.0), ("A", 0.5), ("B", 0.0), ("B", 0.5))
METHOD_STAGES = {"R0": ("stage1", "lbfgs_stage1"), "PINN": ("stage2", "lbfgs")}


def summarise(checkpoints: list[dict]) -> dict:
    val = [c["val_iv_rmse"] for c in checkpoints]
    sigma = [c["sigma_rmse"] for c in checkpoints]
    late = checkpoints[len(checkpoints) // 2:]
    best_val = min(checkpoints, key=lambda c: c["val_iv_rmse"])
    oracle = min(checkpoints, key=lambda c: c["sigma_rmse"])
    return dict(
        n_checkpoints=len(checkpoints),
        spearman_all=float(spearmanr(val, sigma).statistic),
        spearman_late=float(spearmanr([c["val_iv_rmse"] for c in late], [c["sigma_rmse"] for c in late]).statistic),
        sigma_final=sigma[-1],
        sigma_at_best_val=best_val["sigma_rmse"],
        best_val_checkpoint=f"{best_val['stage']}:{best_val['step']}",
        sigma_oracle=oracle["sigma_rmse"],
        oracle_checkpoint=f"{oracle['stage']}:{oracle['step']}",
        val_final=val[-1],
        val_best=best_val["val_iv_rmse"],
    )


def main() -> None:
    out = {}
    print(f"{'run':22s} {'method':5s} {'rho_all':>8s} {'rho_late':>9s} {'sig_final':>10s} {'sig@bestval':>12s} {'sig_oracle':>11s}")
    for surface, eta in RUNS:
        name = dataset_name(surface, eta, 21, 8, 0)
        history = json.loads((ROOT / "results" / "phase2" / f"{name}{TAG}.json").read_text())["history"]
        out[name] = {}
        for method, stages in METHOD_STAGES.items():
            row = summarise([c for c in history if c["stage"] in stages])
            out[name][method] = row
            print(f"{name:22s} {method:5s} {row['spearman_all']:8.2f} {row['spearman_late']:9.2f} "
                  f"{row['sigma_final']:10.2f} {row['sigma_at_best_val']:12.2f} {row['sigma_oracle']:11.2f}")
    (ROOT / "results" / "phase2_selection_diagnostic.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
