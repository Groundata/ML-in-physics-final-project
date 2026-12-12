"""Run one group of Phase 5 jobs (regress | sanity | tune | stab) in parallel, resumably.

Run from finalproject/:  python3 scripts/phase5_run_all.py --group tune [--parallel 4 --threads 3]
A single job:            python3 scripts/phase5_run_all.py --group tune --job 5
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.experiments import phase5_jobs, phase5_run_name, run_phase5  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    parser.add_argument("--job", type=int, default=None)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    jobs = phase5_jobs(args.group)
    if args.job is not None:
        # Results are bit-reproducible only at a fixed thread count (summation order), so it is always set
        torch.set_num_threads(args.threads)
        row = run_phase5(jobs[args.job], ROOT, log=lambda message: print(message, flush=True))
        print(f"{row['method']} sigma-RMSE {row['sigma_rmse']:.4f} vp, val IV-RMSE {row['val_iv_rmse']:.4f} vp, "
              f"reprice test-strike {row['reprice_test_strike_clean']:.3f} vp, {row['train_seconds']:.0f}s", flush=True)
        return
    log_dir = ROOT / "results" / "phase5" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = [i for i, job in enumerate(jobs) if not (ROOT / "results" / "phase5" / "runs" / f"{phase5_run_name(job)}.json").exists()]
    print(f"{args.group}: {len(jobs)} jobs, {len(pending)} to run", flush=True)
    running, failures, t_start = [], [], time.time()
    while pending or running:
        while pending and len(running) < args.parallel:
            index = pending.pop(0)
            log = open(log_dir / f"{phase5_run_name(jobs[index])}.txt", "w")
            command = [sys.executable, str(Path(__file__).resolve()), "--group", args.group, "--job", str(index),
                       "--threads", str(args.threads)]
            running.append((index, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log))
        time.sleep(5)
        for entry in list(running):
            index, process, log = entry
            if process.poll() is not None:
                log.close()
                running.remove(entry)
                if process.returncode != 0:
                    failures.append(phase5_run_name(jobs[index]))
                status = "ok" if process.returncode == 0 else f"FAILED ({process.returncode})"
                print(f"[{(time.time() - t_start) / 60:6.1f} min] {phase5_run_name(jobs[index])}: {status}", flush=True)
    print(f"failures: {failures or 'none'}")


if __name__ == "__main__":
    main()
