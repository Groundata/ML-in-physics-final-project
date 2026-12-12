"""One strong-form PINN run. Example (from finalproject/):

    python3 scripts/phase2_run.py --surface A --eta 0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.data_generation import dataset_name, load_dataset  # noqa: E402
from lvpinn.surfaces import SIGMA_FUNCTIONS  # noqa: E402
from lvpinn.evaluation import true_sigma_monitor as _true_sigma_monitor  # noqa: E402
from lvpinn.training import DEFAULT_CONFIG, evaluate, train_pinn  # noqa: E402


def true_sigma_monitor(data: dict, surface: str, vega_floor_fraction: float):
    return _true_sigma_monitor(data, SIGMA_FUNCTIONS[surface], vega_floor_fraction)


def run(surface: str, eta: float, seed: int, n_strikes: int = 21, n_mats: int = 8, tag: str = "",
        overrides: dict | None = None, out_dir: Path = ROOT / "results" / "phase2") -> dict:
    name = dataset_name(surface, eta, n_strikes, n_mats, seed)
    data = load_dataset(ROOT / "data" / f"{name}.npz")
    config = {**(overrides or {}), "seed": seed}
    floor = config.get("vega_floor_fraction", DEFAULT_CONFIG["vega_floor_fraction"])
    result = train_pinn(data, config, log=lambda message: print(f"[{name}{tag}] {message}", flush=True),
                        monitor=true_sigma_monitor(data, surface, floor))
    metrics = evaluate(result, SIGMA_FUNCTIONS[surface])
    run_name = f"{name}{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / "models" / "phase2"
    model_dir.mkdir(parents=True, exist_ok=True)
    # Write to a temp file and rename (atomic), model first: a crash mid-write never leaves a
    # truncated file, and an existing JSON always means the run fully finished.
    model_tmp = model_dir / f"{run_name}.pt.tmp"
    torch.save(dict(price_net=result["price_net"].state_dict(), vol_net=result["vol_net"].state_dict(),
                    stage1_net=result["stage1_net"].state_dict(), sigma_bar=result["prepared"]["sigma_bar"]), model_tmp)
    model_tmp.replace(model_dir / f"{run_name}.pt")
    json_tmp = out_dir / f"{run_name}.json.tmp"
    json_tmp.write_text(json.dumps(
        dict(dataset=name, surface=surface, eta=eta, seed=seed, config=result["config"], metrics=metrics,
             history=result["history"]), indent=2))
    json_tmp.replace(out_dir / f"{run_name}.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", default="A")
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--threads", type=int, default=0)
    for key, value in DEFAULT_CONFIG.items():
        if key != "seed":
            parser.add_argument(f"--{key}", type=type(value), default=None)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    overrides = {key: getattr(args, key) for key in DEFAULT_CONFIG if key != "seed" and getattr(args, key) is not None}
    metrics = run(args.surface, args.eta, args.seed, tag=args.tag, overrides=overrides)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
