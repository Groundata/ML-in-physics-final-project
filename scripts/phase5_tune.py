"""Plan 5.3: choose lambda_r, lambda_s for WF and STWF by the Phase 2 one-SE rule, then freeze them.

Needs the 24 'tune' runs:  python3 scripts/phase5_run_all.py --group tune
Then (from finalproject/):  python3 scripts/phase5_tune.py

Selection uses the validation IV-RMSE only (identical rule to scripts/phase2_tune.py): among configs
within one SE of the best, take the smallest lambda_s, then lambda_r closest to 1. The true-sigma
error is printed for the report but never used to choose.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.experiments import phase5_jobs, phase5_run_name  # noqa: E402

N_VALIDATION = 17  # validation points in the n21x8 data sets (notes/phase1_report.md)


def main() -> None:
    frozen, table = {}, []
    for method in ("WF", "STWF"):
        rows = []
        for job in phase5_jobs("tune"):
            if job["method"] != method:
                continue
            row = json.loads((ROOT / "results" / "phase5" / "runs" / f"{phase5_run_name(job)}.json").read_text())["row"]
            rows.append(dict(method=method, lambda_r=job["lambda_r"], lambda_s=job["lambda_s"], val_iv_rmse=row["val_iv_rmse"],
                             train_iv_rmse=row["train_iv_rmse"], sigma_rmse=row["sigma_rmse"], seconds=row["train_seconds"],
                             lbfgs_status=row["lbfgs_status"]))
        best = min(rows, key=lambda row: row["val_iv_rmse"])
        standard_error = best["val_iv_rmse"] / math.sqrt(2 * N_VALIDATION)
        within = [row for row in rows if row["val_iv_rmse"] <= best["val_iv_rmse"] + standard_error]
        chosen = min(within, key=lambda row: (row["lambda_s"], abs(math.log10(row["lambda_r"]))))
        frozen[method] = dict(lambdas=dict(lambda_r=chosen["lambda_r"], lambda_s=chosen["lambda_s"]),
                              best_val=dict(lambda_r=best["lambda_r"], lambda_s=best["lambda_s"], val_iv_rmse=best["val_iv_rmse"]),
                              standard_error=standard_error, n_within_one_se=len(within))
        table += rows
        print(f"\n{method}:")
        for row in sorted(rows, key=lambda row: row["val_iv_rmse"]):
            mark = "*" if row is chosen else ("~" if row in within else " ")
            print(f" {mark} lr={row['lambda_r']:<5g} ls={row['lambda_s']:<6g} val {row['val_iv_rmse']:.4f}  train {row['train_iv_rmse']:.4f}"
                  f"  [sigma {row['sigma_rmse']:.3f}]  {row['seconds']:.0f}s  {row['lbfgs_status']}")
        print(f" best val {best['val_iv_rmse']:.4f}, SE {standard_error:.4f}, {len(within)} within 1 SE (~), chosen *")
    frozen["chosen_by"] = ("one-SE rule on validation IV-RMSE (simplest config within 1 SE of best), Surface A, eta=0.5, seed 0, "
                           "stage 1 reused from Phase 3; same grid and rule as Strong (results/phase2_tuning.json)")
    frozen["grid"] = table
    (ROOT / "results" / "phase5_frozen_config.json").write_text(json.dumps(frozen, indent=2))
    print("written results/phase5_frozen_config.json")


if __name__ == "__main__":
    main()
