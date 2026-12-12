"""Step 2.7: grid over lambda_r x lambda_s on Surface A, eta = 0.5, seed 0. Selection uses the
validation IV-RMSE only; the true-sigma error is printed for the report but never used to choose.

Selection rule (one-standard-error rule): among configs whose validation IV-RMSE is within one SE
of the best, take the simplest, i.e. smallest lambda_s, then lambda_r closest to 1. SE of an RMSE
from n points ~ RMSE / sqrt(2n). Adopted after a first pass showed that all 12 configs lie within
noise (17 validation points); see notes/phase2_report.md.
Runs the configurations as parallel single-threaded processes. Run from finalproject/.
"""
from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase2"
LAMBDA_R = (0.1, 1.0, 10.0)
# PDF grid was (0, 1e-4, 1e-3); 1e-4 already over-smooths Surface A at eta=0 (notes/phase2_report.md)
LAMBDA_S = (0.0, 1e-6, 1e-5, 1e-4)
SURFACE, ETA, SEED = "A", 0.5, 0
N_VALIDATION = 17  # validation points in the n21x8 data sets (see notes/phase1_report.md)


def tag(lambda_r: float, lambda_s: float) -> str:
    return f"_tune_lr{lambda_r:g}_ls{lambda_s:g}"


def result_path(lambda_r: float, lambda_s: float) -> Path:
    return RESULTS / f"{SURFACE}_eta{ETA:g}_n21x8_seed{SEED}{tag(lambda_r, lambda_s)}.json"


def main() -> None:
    processes = []
    for lambda_r, lambda_s in itertools.product(LAMBDA_R, LAMBDA_S):
        if result_path(lambda_r, lambda_s).exists():
            continue  # resumable: finished runs are kept, only missing ones are rerun
        command = [sys.executable, str(ROOT / "scripts" / "phase2_run.py"), "--surface", SURFACE, "--eta", str(ETA),
                   "--seed", str(SEED), "--threads", "1", "--lambda_r", str(lambda_r), "--lambda_s", str(lambda_s),
                   "--tag", tag(lambda_r, lambda_s)]
        log = open(RESULTS / f"log{tag(lambda_r, lambda_s)}.txt", "w")
        processes.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log))
    for process, log in processes:
        process.wait()
        log.close()

    rows = []
    for lambda_r, lambda_s in itertools.product(LAMBDA_R, LAMBDA_S):
        record = json.loads(result_path(lambda_r, lambda_s).read_text())
        metrics = record["metrics"]
        rows.append(dict(lambda_r=lambda_r, lambda_s=lambda_s, val_iv_rmse=metrics["iv_rmse_pinn"]["val"],
                         train_iv_rmse=metrics["iv_rmse_pinn"]["train"], sigma_rmse=metrics["sigma_pinn"]["rmse"],
                         seconds=metrics["seconds"]))
    best = min(rows, key=lambda row: row["val_iv_rmse"])
    n_val = N_VALIDATION
    standard_error = best["val_iv_rmse"] / math.sqrt(2 * n_val)
    within = [row for row in rows if row["val_iv_rmse"] <= best["val_iv_rmse"] + standard_error]
    chosen = min(within, key=lambda row: (row["lambda_s"], abs(math.log10(row["lambda_r"]))))
    frozen = dict(lambda_r=chosen["lambda_r"], lambda_s=chosen["lambda_s"],
                  chosen_by="one-SE rule on validation IV-RMSE (simplest config within 1 SE of best), Surface A, eta=0.5, seed 0",
                  best_val=dict(lambda_r=best["lambda_r"], lambda_s=best["lambda_s"], val_iv_rmse=best["val_iv_rmse"]),
                  standard_error=standard_error, n_within_one_se=len(within), grid=rows)
    (ROOT / "results" / "phase2_tuning.json").write_text(json.dumps(frozen, indent=2))
    for row in sorted(rows, key=lambda row: row["val_iv_rmse"]):
        print(row)
    print(f"best val: {best['lambda_r']}, {best['lambda_s']}; SE {standard_error:.3f}; {len(within)} configs within 1 SE")
    print("chosen (one-SE rule):", chosen["lambda_r"], chosen["lambda_s"])


if __name__ == "__main__":
    main()
