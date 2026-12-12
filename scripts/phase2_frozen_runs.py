"""Freeze the tuned hyperparameters and run them on A and B at eta=0 and eta=0.5 (seed 0).

v2: stage 1 (the R0 baseline) now gets the same cosine-Adam + L-BFGS recipe as the PINN.
Current = v2 (best-validation checkpoints). The v3 experiment (final state, no selection) was
rejected; its outputs are kept as *_frozen_v3.* and *_v3.json. v1 outputs: *_frozen.* / *_v1.json.

Reads results/phase2_tuning.json, writes results/phase2_frozen_config.json and
results/phase2_frozen_summary.json. Run from finalproject/.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.training import DEFAULT_CONFIG  # noqa: E402

RUNS = (("A", 0.0), ("A", 0.5), ("B", 0.0), ("B", 0.5))
TAG = "_frozen_v2"


def main() -> None:
    tuning = json.loads((ROOT / "results" / "phase2_tuning.json").read_text())
    frozen = {**DEFAULT_CONFIG, "lambda_r": tuning["lambda_r"], "lambda_s": tuning["lambda_s"]}
    frozen.pop("seed")
    (ROOT / "results" / "phase2_frozen_config.json").write_text(json.dumps(
        dict(config=frozen, chosen_by=tuning["chosen_by"],
             architecture="price 4x64 tanh, vol 3x32 tanh, inputs (z/2.5, 2 sqrt(T/2) - 1)"), indent=2))

    processes = []
    for surface, eta in RUNS:
        if (ROOT / "results" / "phase2" / f"{surface}_eta{eta:g}_n21x8_seed0{TAG}.json").exists():
            continue  # resumable
        command = [sys.executable, str(ROOT / "scripts" / "phase2_run.py"), "--surface", surface, "--eta", str(eta),
                   "--seed", "0", "--threads", "3", "--tag", TAG,
                   "--lambda_r", str(frozen["lambda_r"]), "--lambda_s", str(frozen["lambda_s"])]
        log = open(ROOT / "results" / "phase2" / f"log{TAG}_{surface}_eta{eta:g}.txt", "w")
        processes.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log))
    for process, log in processes:
        process.wait()
        log.close()

    summary = []
    for surface, eta in RUNS:
        metrics = json.loads((ROOT / "results" / "phase2" / f"{surface}_eta{eta:g}_n21x8_seed0{TAG}.json").read_text())["metrics"]
        summary.append(dict(surface=surface, eta=eta, sigma_rmse_pinn=metrics["sigma_pinn"]["rmse"],
                            sigma_max_pinn=metrics["sigma_pinn"]["max_abs"], sigma_rmse_r0=metrics["sigma_r0"]["rmse"],
                            sigma_max_r0=metrics["sigma_r0"]["max_abs"],
                            outer_band_rmse_pinn=metrics["sigma_pinn_outer_band"]["rmse"],
                            outer_band_rmse_r0=metrics["sigma_r0_outer_band"]["rmse"],
                            iv_rmse_pinn=metrics["iv_rmse_pinn"], iv_rmse_stage1=metrics["iv_rmse_stage1"],
                            arbitrage_fraction=metrics["arbitrage_fraction"], seconds=metrics["seconds"],
                            lbfgs_stage1_status=metrics.get("lbfgs_stage1_status"), lbfgs_status=metrics["lbfgs_status"]))
    (ROOT / "results" / "phase2_frozen_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
