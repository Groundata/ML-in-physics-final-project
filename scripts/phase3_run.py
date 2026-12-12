"""One Phase 3 experiment, selected by its index in lvpinn.experiments.job_list(). Run from finalproject/:

    python3 scripts/phase3_run.py --job 0 --threads 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.experiments import job_list, run_experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=int, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    # Results are bit-reproducible only at a fixed thread count (summation order), so it is always set
    torch.set_num_threads(args.threads)
    out = run_experiment(job_list()[args.job], ROOT, log=lambda message: print(message, flush=True))
    for row in out["rows"]:
        print(f"{row['method']:6s} sigma-RMSE {row['sigma_rmse']:.3f} vp, reprice test-strike {row['reprice_test_strike_clean']:.3f} vp")


if __name__ == "__main__":
    main()
