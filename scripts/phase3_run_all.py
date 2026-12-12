"""Run every Phase 3 experiment (resumable, 4 at a time, 3 threads each) and build results/results.csv.

Run from finalproject/:  python3 scripts/phase3_run_all.py [--parallel 4]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.experiments import aggregate, job_list, run_name  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    jobs = job_list()
    log_dir = ROOT / "results" / "phase3" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = [i for i, job in enumerate(jobs) if not (ROOT / "results" / "phase3" / "runs" / f"{run_name(job)}.json").exists()]
    print(f"{len(jobs)} jobs, {len(pending)} to run", flush=True)
    running: list[tuple[int, subprocess.Popen, object]] = []
    failures = []
    t_start = time.time()
    while pending or running:
        while pending and len(running) < args.parallel:
            index = pending.pop(0)
            log = open(log_dir / f"{run_name(jobs[index])}.txt", "w")
            command = [sys.executable, str(ROOT / "scripts" / "phase3_run.py"), "--job", str(index), "--threads", str(args.threads)]
            running.append((index, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log))
        time.sleep(5)
        for entry in list(running):
            index, process, log = entry
            if process.poll() is not None:
                log.close()
                running.remove(entry)
                status = "ok" if process.returncode == 0 else f"FAILED ({process.returncode})"
                if process.returncode != 0:
                    failures.append(run_name(jobs[index]))
                print(f"[{(time.time() - t_start) / 60:6.1f} min] {run_name(jobs[index])}: {status}", flush=True)
    frame = aggregate(ROOT)
    print(f"results.csv: {len(frame)} rows; failures: {failures or 'none'}")


if __name__ == "__main__":
    main()
