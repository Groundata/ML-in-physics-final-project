"""The list of experiments, the code that runs one experiment, and the collection into results/results.csv.

One training run gives two methods: R0 (Dupire's formula on the stage-1 price net) and Strong
(the joint PINN). Each run writes results/phase3/runs/{run}.json and models/phase3/{run}.pt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import torch

from .data_generation import dataset_name, load_dataset
from .evaluation import evaluate_method, r0_net_sigma, true_sigma_monitor, vol_net_sigma
from .pinn import PriceNet, VolNet
from .surfaces import SIGMA_FUNCTIONS
from .training import DEFAULT_CONFIG, iv_rmse_volpts, train_pinn

# loss weights chosen by the one-standard-error rule on validation data; all other settings are DEFAULT_CONFIG
FROZEN_OVERRIDES = dict(lambda_r=1.0, lambda_s=0.0)
# the second variant turns the smoothness prior on (the raw validation arg-min, not chosen on the truth)
VARIANTS = {"default": {}, "ls1e-05": dict(lambda_s=1e-5)}
SEEDS_MAIN, SEEDS_SPARSITY = (0, 1, 2, 3, 4), (0, 1, 2)


def job_list() -> list[dict]:
    """All R0 + Strong runs: main, noise sweep, sparsity sweep and the smoothness-prior variant."""
    jobs = []

    def add(surface: str, eta: float, n_strikes: int, n_mats: int, seed: int, variant: str = "default") -> None:
        job = dict(surface=surface, eta=eta, n_strikes=n_strikes, n_mats=n_mats, seed=seed, variant=variant)
        if job not in jobs:
            jobs.append(job)

    for seed in SEEDS_MAIN:  # main runs
        for surface in ("A", "B"):
            add(surface, 0.5, 21, 8, seed)
    for eta in (0.0, 0.25, 1.0):  # noise sweep; eta = 0.5 comes from the main runs
        for seed in SEEDS_MAIN:
            add("A", eta, 21, 8, seed)
    for n_strikes in (21, 11, 6):  # sparsity sweep
        for n_mats in (8, 4):
            for seed in SEEDS_SPARSITY:
                add("A", 0.5, n_strikes, n_mats, seed)
    for seed in SEEDS_MAIN:  # smoothness prior on (the frozen lambda_s is 0)
        for surface in ("A", "B"):
            add(surface, 0.5, 21, 8, seed, "ls1e-05")
    return jobs


def run_name(job: dict) -> str:
    """Name of a run: the data set name plus the variant."""
    return f"{dataset_name(job['surface'], job['eta'], job['n_strikes'], job['n_mats'], job['seed'])}_{job['variant']}"


def run_experiment(job: dict, root: Path, config_overrides: dict | None = None,
                   log: Callable[[str], None] = print) -> dict:
    """Train one run, evaluate R0 and Strong, and save the models and the results."""
    # load the data and train
    name = run_name(job)
    data = load_dataset(root / "data" / f"{dataset_name(job['surface'], job['eta'], job['n_strikes'], job['n_mats'], job['seed'])}.npz")
    true_sigma = SIGMA_FUNCTIONS[job["surface"]]
    config = {**FROZEN_OVERRIDES, **VARIANTS[job["variant"]], **(config_overrides or {}), "seed": job["seed"]}
    cfg = {**DEFAULT_CONFIG, **config}
    result = train_pinn(data, config, log=lambda message: log(f"[{name}] {message}"),
                        monitor=true_sigma_monitor(data, true_sigma, cfg["vega_floor_fraction"]))

    # evaluate each method: one results row per method
    methods = {"Strong": (vol_net_sigma(result["vol_net"]), result["price_net"])}
    if job["variant"] == "default":  # stage 1 does not depend on lambda_s, so R0 is identical across variants
        methods["R0"] = (r0_net_sigma(result["stage1_net"]), result["stage1_net"])
    rows = []
    for method, (sigma_fn, price_net) in methods.items():
        t_eval = time.perf_counter()
        metrics = evaluate_method(sigma_fn, price_net, data, true_sigma, cfg["vega_floor_fraction"])
        rows.append(dict(method=method, **job, n_train=int((data["split"] == 0).sum()),
                         train_seconds=result["seconds"], eval_seconds=time.perf_counter() - t_eval,
                         lbfgs_stage1_status=result["lbfgs_stage1_status"], lbfgs_status=result["lbfgs_status"],
                         threads=torch.get_num_threads(), **metrics))

    # save the networks and the results
    run_dir, model_dir = root / "results" / "phase3" / "runs", root / "models" / "phase3"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    # Model first, both via temp file + rename: an existing run JSON always means a complete run
    model_tmp = model_dir / f"{name}.pt.tmp"
    torch.save(dict(price_net=result["price_net"].state_dict(), vol_net=result["vol_net"].state_dict(),
                    stage1_net=result["stage1_net"].state_dict(), sigma_bar=result["prepared"]["sigma_bar"]), model_tmp)
    model_tmp.replace(model_dir / f"{name}.pt")
    json_tmp = run_dir / f"{name}.json.tmp"
    json_tmp.write_text(json.dumps(dict(job=job, config=result["config"], rows=rows, history=result["history"]), indent=1))
    json_tmp.replace(run_dir / f"{name}.json")
    return dict(rows=rows, result=result)


def load_models(root: Path, job: dict) -> tuple[PriceNet, VolNet, PriceNet]:
    """Load the saved networks of a run: (price net, vol net, stage-1 price net)."""
    state = torch.load(root / "models" / "phase3" / f"{run_name(job)}.pt")
    price_net, vol_net, stage1_net = PriceNet(state["sigma_bar"]), VolNet(state["sigma_bar"]), PriceNet(state["sigma_bar"])
    price_net.load_state_dict(state["price_net"])
    vol_net.load_state_dict(state["vol_net"])
    stage1_net.load_state_dict(state["stage1_net"])
    return price_net, vol_net, stage1_net


RESULT_KEYS = ["surface", "eta", "n_strikes", "n_mats", "seed", "variant", "method"]


def aggregate(root: Path) -> pd.DataFrame:
    """results/results.csv: the R0 and Strong rows, the weak-form rows (WF, STWF), and
    the post-processed columns of results/phase6_extra.csv when it exists (scripts/phase6_postprocess.py)."""
    # rows of the R0 + Strong runs
    rows = []
    for path in sorted((root / "results" / "phase3" / "runs").glob("*.json")):
        rows.extend(json.loads(path.read_text())["rows"])
    phase3_columns = list(rows[0])
    # rows of the weak-form runs
    in_scope = {phase5_run_name(job) for job in phase5_jobs("sweep", root)}
    for path in sorted((root / "results" / "phase5" / "runs").glob("*_sweep.json")):
        if path.stem not in in_scope:  # sparse STWF runs finished before the scope was cut: kept, not analysed
            continue
        row = json.loads(path.read_text())["row"]
        # Stage 1 is the strong run's net of the same data set, so train_seconds here covers stages 2 and 3 only
        row = dict(row, variant="default", lbfgs_stage1_status="reused")
        rows.append({key: row.get(key) for key in phase3_columns})
    frame = pd.DataFrame(rows)
    # add the post-processed columns (error by maturity band, PDE residual, timings) and save
    extra_path = root / "results" / "phase6_extra.csv"
    if extra_path.exists():
        frame = frame.merge(pd.read_csv(extra_path), on=RESULT_KEYS, how="left")
    frame = frame.sort_values(["variant", "surface", "eta", "n_strikes", "n_mats", "method", "seed"])
    frame.to_csv(root / "results" / "results.csv", index=False)
    return frame


# ---- weak-form runs: one residual family per run, stage 1 reused from the strong run --------------

METHOD_RESIDUAL = {"Strong": "strong", "WF": "wf", "STWF": "stwf"}
PHASE5_LAMBDA_R, PHASE5_LAMBDA_S = (0.1, 1.0, 10.0), (0.0, 1e-6, 1e-5, 1e-4)  # same grid as for Strong


def phase5_jobs(group: str, root: Path | None = None) -> list[dict]:
    """Job lists of the weak-form work. regress: Strong with the reused stage 1 must reproduce the strong run.
    sanity: clean data. tune: the lambda grid. stab: the frozen config on A and B. sweep: the runs of the notebook."""
    base = dict(eta=0.5, n_strikes=21, n_mats=8, seed=0)
    if group == "regress":
        return [dict(base, surface="A", method="Strong", tag="regress", lambda_r=1.0, lambda_s=0.0)]
    if group == "sanity":
        return [dict(base, surface="A", eta=0.0, method=method, tag="sanity", lambda_r=1.0, lambda_s=0.0)
                for method in ("WF", "STWF")]
    if group == "tune":
        return [dict(base, surface="A", method=method, tag=f"tune_lr{lambda_r:g}_ls{lambda_s:g}",
                     lambda_r=lambda_r, lambda_s=lambda_s)
                for method in ("WF", "STWF") for lambda_r in PHASE5_LAMBDA_R for lambda_s in PHASE5_LAMBDA_S]
    # root is passed explicitly in the notebook, where the inlined module has no __file__
    root = root if root is not None else Path(__file__).resolve().parents[1]
    frozen = json.loads((root / "results" / "phase5_frozen_config.json").read_text())
    if group == "stab":
        return [dict(base, surface=surface, method=method, tag="stab", **frozen[method]["lambdas"])
                for method in ("WF", "STWF") for surface in ("A", "B")]
    if group == "sweep":
        # scope, cut for time: the main runs (A and B, eta = 0.5, full grid, 5 seeds), then A at eta = 0
        # (clean data: both ends of the noise range). The other noise and sparsity sweeps are Strong/R0-only.
        # The eta = 0 jobs are appended, not interleaved, so the indices of the main jobs never change.
        def full_grid(eta: float) -> list[dict]:
            return [job for job in job_list() if job["variant"] == "default" and job["eta"] == eta
                    and job["n_strikes"] == 21 and job["n_mats"] == 8 and (eta == 0.5 or job["surface"] == "A")]

        return [dict(surface=job["surface"], eta=job["eta"], n_strikes=job["n_strikes"], n_mats=job["n_mats"],
                     seed=job["seed"], method=method, tag="sweep", **frozen[method]["lambdas"])
                for eta in (0.5, 0.0) for method in ("STWF", "WF") for job in full_grid(eta)]
    raise ValueError(group)


def phase5_run_name(job: dict) -> str:
    """Name of a weak-form run: data set, method and tag."""
    return f"{dataset_name(job['surface'], job['eta'], job['n_strikes'], job['n_mats'], job['seed'])}_{job['method']}_{job['tag']}"


def run_phase5(job: dict, root: Path, log: Callable[[str], None] = print) -> dict:
    """Train one weak-form (or strong) run from the saved stage-1 network, evaluate it and save it."""
    # load the data and the stage-1 network of the strong run on the same data set
    name = phase5_run_name(job)
    dataset = dataset_name(job["surface"], job["eta"], job["n_strikes"], job["n_mats"], job["seed"])
    data = load_dataset(root / "data" / f"{dataset}.npz")
    stage1_state = torch.load(root / "models" / "phase3" / f"{dataset}_default.pt")["stage1_net"]
    true_sigma = SIGMA_FUNCTIONS[job["surface"]]
    # train stages 2 and 3 with the chosen residual
    config = dict(lambda_r=job["lambda_r"], lambda_s=job["lambda_s"], residual=METHOD_RESIDUAL[job["method"]], seed=job["seed"])
    cfg = {**DEFAULT_CONFIG, **config}
    result = train_pinn(data, config, log=lambda message: log(f"[{name}] {message}"),
                        monitor=true_sigma_monitor(data, true_sigma, cfg["vega_floor_fraction"]), stage1_state=stage1_state)
    # evaluate against the true sigma
    t_eval = time.perf_counter()
    metrics = evaluate_method(vol_net_sigma(result["vol_net"]), result["price_net"], data, true_sigma, cfg["vega_floor_fraction"])
    iv_rmse = {split: iv_rmse_volpts(result["price_net"], subset) for split, subset in result["prepared"]["sets"].items()
               if subset["y"].numel()}
    row = dict(**job, n_train=int((data["split"] == 0).sum()), train_seconds=result["seconds"],
               eval_seconds=time.perf_counter() - t_eval, lbfgs_status=result["lbfgs_status"],
               threads=torch.get_num_threads(), val_iv_rmse=iv_rmse["val"], train_iv_rmse=iv_rmse["train"], **metrics)

    # save the networks and the results
    run_dir, model_dir = root / "results" / "phase5" / "runs", root / "models" / "phase5"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_tmp = model_dir / f"{name}.pt.tmp"
    torch.save(dict(price_net=result["price_net"].state_dict(), vol_net=result["vol_net"].state_dict(),
                    sigma_bar=result["prepared"]["sigma_bar"], job=job), model_tmp)
    model_tmp.replace(model_dir / f"{name}.pt")
    json_tmp = run_dir / f"{name}.json.tmp"
    json_tmp.write_text(json.dumps(dict(job=job, config=result["config"], row=row, history=result["history"]), indent=1))
    json_tmp.replace(run_dir / f"{name}.json")
    return row


def load_phase5_models(path: Path) -> tuple[PriceNet, VolNet]:
    """Load the saved networks of a weak-form run: (price net, vol net)."""
    state = torch.load(path)
    price_net, vol_net = PriceNet(state["sigma_bar"]), VolNet(state["sigma_bar"])
    price_net.load_state_dict(state["price_net"])
    vol_net.load_state_dict(state["vol_net"])
    return price_net, vol_net
