"""Three-stage training of the strong-form inverse PINN, the R0 baseline, and evaluation."""
from __future__ import annotations

import copy
import math
import time
from typing import Callable

import numpy as np
import torch

from .data_generation import SPLIT_CODES
from .weak_form import STWFQuadrature, WFQuadrature, sample_wf_times, stwf_residuals, wf_residuals
from .pinn import (
    SIGMA_MAX,
    SIGMA_MIN,
    PriceNet,
    VolNet,
    data_loss,
    physics_losses,
    price_derivatives,
    sample_collocation,
)

# default settings of one training run (the experiments override the lambdas with the frozen values)
DEFAULT_CONFIG = dict(
    lambda_r=1.0,
    lambda_a=10.0,
    lambda_s=1e-4,
    stage1_steps=15000,
    stage2_steps=15000,
    lbfgs_max_iterations=1000,
    lbfgs_iterations_per_check=20,
    lbfgs_patience_iterations=100,
    n_collocation=2048,
    n_collocation_lbfgs=4096,
    resample_every=100,
    validate_every=250,
    lr=1e-3,
    lr_min=1e-5,
    vega_floor_fraction=0.05,
    seed=0,
    # which PDE residual to use: "strong", "wf" or "stwf" (the weak forms replace only the PDE term)
    residual="strong",
    n_hats=20,
    # Quadrature sizes: smallest with error < 1% of max |R| on the truth test and on trained nets
    # (scripts/phase5_check_residuals.py, check 1b)
    wf_n_per_half=4,
    wf_n_times=64,
    wf_n_times_lbfgs=128,
    stwf_n_y=8,
    stwf_n_t=8,
    stwf_n_y_first=16,
    stwf_n_t_first=16,
    stwf_max_window_step=1,
)


def _tensor(array: np.ndarray) -> torch.Tensor:
    """Numpy array to a float64 torch tensor."""
    return torch.as_tensor(np.asarray(array, dtype=np.float64))


def prepare_data(data: dict[str, np.ndarray], vega_floor_fraction: float) -> dict:
    """Turn a data set into tensors per split, plus sigma_bar and the quoted z and T ranges."""
    # sigma_bar = at-the-money implied vol of the shortest training maturity
    split = data["split"]
    train = split == SPLIT_CODES["train"]
    shortest = data["T"][train].min()
    on_slice = train & np.isclose(data["T"], shortest)
    order = np.argsort(data["z"][on_slice])
    sigma_bar = float(np.interp(0.0, data["z"][on_slice][order], data["iv_obs"][on_slice][order]))
    # weight of each quote in the data loss: its vega, with a floor so deep wings don't blow up
    atm_vega = np.sqrt(data["T"]) * np.exp(-0.5 * (0.5 * sigma_bar * np.sqrt(data["T"])) ** 2) / math.sqrt(2 * math.pi)
    weight = np.maximum(data["vega_c"], vega_floor_fraction * atm_vega)
    # one set of tensors per split (train, val, test_strike, test_maturity)
    tensors = {name: dict(y=_tensor(data["y"][split == code]), T=_tensor(data["T"][split == code]),
                          c=_tensor(data["c"][split == code]), w=_tensor(weight[split == code]))
               for name, code in SPLIT_CODES.items()}
    # the z and T ranges covered by the training and validation quotes
    pool = split <= SPLIT_CODES["val"]
    return dict(sigma_bar=sigma_bar, sets=tensors,
                z_range=(float(data["z"][pool].min()), float(data["z"][pool].max())),
                T_range=(float(data["T"][pool].min()), float(data["T"][pool].max())))


def iv_rmse_volpts(price_net: PriceNet, subset: dict) -> float:
    """Implied-vol RMSE (vol points) of the price network on one split."""
    with torch.no_grad():
        return float(torch.sqrt(data_loss(price_net, subset["y"], subset["T"], subset["c"], subset["w"])))


def r0_sigma(price_net: PriceNet, y: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """Dupire's formula applied to the stage-1 price network ("fit, then differentiate")."""
    # sigma^2 = 2 c_T / (c_yy - c_y), clipped to the same bounds as the vol network
    d = price_derivatives(price_net, y, T)
    density = (d["c_yy"] - d["c_y"]).detach()
    variance = 2.0 * d["c_T"].detach() / density
    variance = torch.where(density > 0, variance, torch.full_like(variance, SIGMA_MAX**2))
    return torch.sqrt(variance.clamp(SIGMA_MIN**2, SIGMA_MAX**2))


Monitor = Callable[[PriceNet, VolNet, str], dict]


def train_pinn(data: dict[str, np.ndarray], config: dict | None = None, log: Callable[[str], None] = print,
               monitor: Monitor | None = None, stage1_state: dict | None = None) -> dict:
    """Three-stage training; every stage keeps its best-validation checkpoint (course convention).

    stage1_state: a saved stage-1 price-net state (same data, seed and stage-1 settings). Stage 1
    does not depend on the residual family, so the weak-form runs reuse the strong run's stage 1: the
    three methods then share it exactly, and a run takes half the time.

    We also tested keeping the final state instead; validation selection was better or equal in 7 of 8
    runs, so it was kept. `monitor` adds diagnostic fields
    (e.g. true-sigma error) to each history record; it must never influence training.
    """
    # settings, seeds, data and the two networks
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    prepared = prepare_data(data, cfg["vega_floor_fraction"])
    train, val = prepared["sets"]["train"], prepared["sets"]["val"]
    price_net, vol_net = PriceNet(prepared["sigma_bar"]), VolNet(prepared["sigma_bar"])
    # build the quadrature of the weak forms once
    residual = cfg["residual"]
    if residual == "wf":
        wf_quad = WFQuadrature(prepared["z_range"], cfg["n_hats"], cfg["wf_n_per_half"])
    elif residual == "stwf":
        pool_maturities = np.unique(data["T"][data["split"] <= SPLIT_CODES["val"]])
        stwf_quad = STWFQuadrature(pool_maturities, prepared["z_range"], cfg["n_hats"], cfg["stwf_n_y"], cfg["stwf_n_t"],
                                   cfg["stwf_n_y_first"], cfg["stwf_n_t_first"], cfg["stwf_max_window_step"])
    elif residual != "strong":
        raise ValueError(f"unknown residual {residual!r}")
    history: list[dict] = []
    t_start = time.perf_counter()

    def total_loss(y_col: torch.Tensor, T_col: torch.Tensor, with_vol: bool,
                   T_weak: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        """The loss and its parts; with_vol=False is stage 1 (price network only, no PDE term)."""
        # arbitrage and smoothness terms (and the strong PDE term), then the weak PDE term if used
        parts = physics_losses(price_net, vol_net if with_vol else None, y_col, T_col, with_pde=residual == "strong")
        if with_vol and residual == "wf":
            parts["pde"] = torch.mean(wf_residuals(price_net, vol_net, T_weak, wf_quad) ** 2)
        elif with_vol and residual == "stwf":
            parts["pde"] = torch.mean(stwf_residuals(price_net, vol_net, stwf_quad) ** 2)
        # data term, then the weighted sum
        parts["data"] = data_loss(price_net, train["y"], train["T"], train["c"], train["w"])
        loss = parts["data"] + cfg["lambda_a"] * parts["arb"]
        if with_vol:
            loss = loss + cfg["lambda_r"] * parts["pde"] + cfg["lambda_s"] * parts["smooth"]
        return loss, parts

    def record(stage: str, step: int, loss: torch.Tensor, parts: dict) -> None:
        """Save the loss, its parts and the validation error to the history."""
        entry = dict(stage=stage, step=step, loss=float(loss.detach()), val_iv_rmse=iv_rmse_volpts(price_net, val),
                     **{key: float(value.detach()) for key, value in parts.items()})
        if monitor is not None:
            entry.update(monitor(price_net, vol_net, stage))
        history.append(entry)

    def adam_stage(stage: str, params: list, n_steps: int, with_vol: bool) -> None:
        """Adam with cosine learning-rate decay; ends on the best-validation checkpoint."""
        optimizer = torch.optim.Adam(params, lr=cfg["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_steps, eta_min=cfg["lr_min"])
        best = (math.inf, None)
        T_weak = None
        for step in range(n_steps):
            # draw new collocation points every resample_every steps
            if step % cfg["resample_every"] == 0:
                y_col, T_col = sample_collocation(cfg["n_collocation"], generator)
                # Drawn only for WF, so the strong runs keep exactly the same random stream as before
                if with_vol and residual == "wf":
                    T_weak = sample_wf_times(cfg["wf_n_times"], generator)
            # one Adam step
            optimizer.zero_grad()
            loss, parts = total_loss(y_col, T_col, with_vol, T_weak)
            loss.backward()
            optimizer.step()
            scheduler.step()
            # check the validation error and remember the best state
            if step % cfg["validate_every"] == 0 or step == n_steps - 1:
                record(stage, step, loss, parts)
                if history[-1]["val_iv_rmse"] < best[0]:
                    best = (history[-1]["val_iv_rmse"], (copy.deepcopy(price_net.state_dict()), copy.deepcopy(vol_net.state_dict())))
        # go back to the best state
        price_net.load_state_dict(best[1][0])
        vol_net.load_state_dict(best[1][1])
        log(f"{stage}: best val IV-RMSE {best[0]:.4f} vp, {time.perf_counter() - t_start:.0f}s")

    def lbfgs_stage(stage: str, params: list, with_vol: bool) -> str:
        """L-BFGS on a frozen collocation set (it needs a deterministic loss), validation early stopping."""
        y_col, T_col = sample_collocation(cfg["n_collocation_lbfgs"], generator)
        T_weak = sample_wf_times(cfg["wf_n_times_lbfgs"], generator) if with_vol and residual == "wf" else None
        optimizer = torch.optim.LBFGS(params, lr=1.0, max_iter=cfg["lbfgs_iterations_per_check"], history_size=50,
                                      line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            """The loss evaluation that L-BFGS calls repeatedly."""
            optimizer.zero_grad()
            loss, _ = total_loss(y_col, T_col, with_vol, T_weak)
            loss.backward()
            return loss

        # run L-BFGS in blocks; after each block check validation and stop early if it stopped improving
        best_val = iv_rmse_volpts(price_net, val)
        best_states = (copy.deepcopy(price_net.state_dict()), copy.deepcopy(vol_net.state_dict()))
        iterations_since_best, status = 0, "max_iterations"
        for check in range(cfg["lbfgs_max_iterations"] // cfg["lbfgs_iterations_per_check"]):
            optimizer.step(closure)
            loss, parts = total_loss(y_col, T_col, with_vol, T_weak)
            if not torch.isfinite(loss):
                status = "nan_restored"
                break
            record(stage, (check + 1) * cfg["lbfgs_iterations_per_check"], loss, parts)
            if history[-1]["val_iv_rmse"] < best_val:
                best_val, iterations_since_best = history[-1]["val_iv_rmse"], 0
                best_states = (copy.deepcopy(price_net.state_dict()), copy.deepcopy(vol_net.state_dict()))
            else:
                iterations_since_best += cfg["lbfgs_iterations_per_check"]
                if iterations_since_best >= cfg["lbfgs_patience_iterations"]:
                    status = "early_stopped"
                    break
        # go back to the best state
        price_net.load_state_dict(best_states[0])
        vol_net.load_state_dict(best_states[1])
        log(f"{stage} ({status}): best val IV-RMSE {best_val:.4f} vp, {time.perf_counter() - t_start:.0f}s")
        return status

    # Stage 1: price network alone; its Dupire-formula sigma is the R0 baseline. It gets the same
    # recipe as stages 2+3 (cosine Adam, then L-BFGS) so R0 vs PINN compares methods, not budgets.
    price_params = list(price_net.parameters())
    if stage1_state is None:
        adam_stage("stage1", price_params, cfg["stage1_steps"], with_vol=False)
        lbfgs_stage1_status = lbfgs_stage("lbfgs_stage1", price_params, with_vol=False)
    else:
        price_net.load_state_dict(stage1_state)
        # Replay stage 1's collocation draws, so stage 2 continues the same random stream as a full run
        for _ in range(0, cfg["stage1_steps"], cfg["resample_every"]):
            sample_collocation(cfg["n_collocation"], generator)
        sample_collocation(cfg["n_collocation_lbfgs"], generator)
        lbfgs_stage1_status = "reused"
        log(f"stage1: reused saved state, val IV-RMSE {iv_rmse_volpts(price_net, val):.4f} vp")
    stage1_price_state = copy.deepcopy(price_net.state_dict())

    # Stage 2: joint training
    params = list(price_net.parameters()) + list(vol_net.parameters())
    adam_stage("stage2", params, cfg["stage2_steps"], with_vol=True)

    # Stage 3: L-BFGS polish of both networks
    lbfgs_status = lbfgs_stage("lbfgs", params, with_vol=True)

    # keep a copy of the stage-1 price network: it is the R0 baseline
    stage1_net = PriceNet(prepared["sigma_bar"])
    stage1_net.load_state_dict(stage1_price_state)
    return dict(config=cfg, prepared=prepared, price_net=price_net, vol_net=vol_net, stage1_net=stage1_net,
                history=history, lbfgs_status=lbfgs_status, lbfgs_stage1_status=lbfgs_stage1_status,
                seconds=time.perf_counter() - t_start)


def evaluation_grid(z_range: tuple[float, float], T_range: tuple[float, float], n: int = 100, z_pad: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An n x n grid, uniform in T and z; returns (y, T, z). z_pad widens the band on both sides."""
    z = np.linspace(z_range[0] - z_pad, z_range[1] + z_pad, n)
    T = np.linspace(T_range[0], T_range[1], n)
    TT, ZZ = np.meshgrid(T, z, indexing="ij")
    return 0.2 * np.sqrt(TT) * ZZ, TT, ZZ


def evaluate(result: dict, true_sigma: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> dict:
    """Quick evaluation of a training result against the true sigma (used during tuning)."""
    prepared = result["prepared"]
    price_net, vol_net, stage1_net = result["price_net"], result["vol_net"], result["stage1_net"]
    z_lo, z_hi = prepared["z_range"]
    # Outer band of width 0.5 in z: shows non-identifiability, not part of the headline metric
    YY, TT, ZZ = evaluation_grid(prepared["z_range"], prepared["T_range"], n=100, z_pad=0.5)
    inside = (ZZ >= z_lo) & (ZZ <= z_hi)
    # sigma of the PINN, of R0 and the truth on the grid
    y_t, T_t = _tensor(YY.ravel()), _tensor(TT.ravel())
    with torch.no_grad():
        sigma_pinn = vol_net(y_t, T_t).numpy().reshape(YY.shape)
    sigma_r0 = r0_sigma(stage1_net, y_t, T_t).numpy().reshape(YY.shape)
    sigma_true = true_sigma(YY, TT)
    # points where the price surface has calendar or butterfly arbitrage
    d = price_derivatives(price_net, y_t, T_t)
    arbitrage = ((d["c_T"] < 0) | (d["c_yy"] - d["c_y"] < 0)).detach().numpy().reshape(YY.shape)

    def errors(sigma: np.ndarray, mask: np.ndarray) -> dict:
        """RMSE and max error in vol points on the masked part of the grid."""
        err = 100.0 * (sigma - sigma_true)[mask]
        return dict(rmse=float(np.sqrt(np.mean(err**2))), max_abs=float(np.abs(err).max()))

    sets = prepared["sets"]
    return dict(
        sigma_bar=prepared["sigma_bar"],
        sigma_pinn=errors(sigma_pinn, inside),
        sigma_r0=errors(sigma_r0, inside),
        sigma_pinn_outer_band=errors(sigma_pinn, ~inside),
        sigma_r0_outer_band=errors(sigma_r0, ~inside),
        iv_rmse_pinn={name: iv_rmse_volpts(price_net, subset) for name, subset in sets.items() if subset["y"].numel()},
        iv_rmse_stage1={name: iv_rmse_volpts(stage1_net, subset) for name, subset in sets.items() if subset["y"].numel()},
        arbitrage_fraction=float(arbitrage[inside].mean()),
        seconds=result["seconds"],
        lbfgs_status=result["lbfgs_status"],
        lbfgs_stage1_status=result.get("lbfgs_stage1_status"),
    )
