"""Phase 6 pre-flight: is the frozen STWF quadrature accurate on every data set of the sweep?

Phase 5 chose the node counts on the full 21 x 8 grid. The sparse grids (4 maturities) have long
windows such as [1/4, 1], so the same 8 time nodes must be re-checked there. The rule is the Phase 5
one: quadrature error below 1 % of the signal, both on the closed-form Surface A (truth test) and on
trained Phase 3 nets (difference to a 16x16 / 32x32 reference, as % of max |R|).

Run from finalproject/:  python3 scripts/phase6_preflight.py   -> results/phase6_preflight.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.data_generation import dataset_name, load_dataset  # noqa: E402
from lvpinn.experiments import load_models, phase5_jobs  # noqa: E402
from lvpinn.pinn import c_bs_torch  # noqa: E402
from lvpinn.surfaces import MIX_VOLS, MIX_WEIGHTS  # noqa: E402
from lvpinn.training import DEFAULT_CONFIG, prepare_data  # noqa: E402
from lvpinn.weak_form import STWFQuadrature, stwf_residuals  # noqa: E402

torch.set_default_dtype(torch.float64)
FROZEN_SIZES = dict(n_y=DEFAULT_CONFIG["stwf_n_y"], n_t=DEFAULT_CONFIG["stwf_n_t"],
                    n_y_first=DEFAULT_CONFIG["stwf_n_y_first"], n_t_first=DEFAULT_CONFIG["stwf_n_t_first"])
REFERENCE_SIZES = dict(n_y=16, n_t=16, n_y_first=32, n_t_first=32)


def price_a(y: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    return sum(float(weight) * c_bs_torch(y, T, float(vol)) for weight, vol in zip(MIX_WEIGHTS, MIX_VOLS))


def sigma_a(y: torch.Tensor, T: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    terms = []
    for weight, vol in zip(MIX_WEIGHTS, MIX_VOLS):
        var = float(vol) ** 2 * T
        terms.append(np.log(weight) - (y + 0.5 * var) ** 2 / (2 * var) - 0.5 * torch.log(2 * np.pi * var))
    posterior = torch.softmax(torch.stack(terms), dim=0)
    return scale * torch.sqrt(sum(float(vol) ** 2 * posterior[i] for i, vol in enumerate(MIX_VOLS)))


def max_abs(tensor: torch.Tensor) -> float:
    return float(tensor.detach().abs().max())


def pool_maturities(data: dict) -> np.ndarray:
    return np.unique(data["T"][data["split"] <= 1])


def main() -> None:
    report: dict = dict(frozen_sizes=FROZEN_SIZES, datasets={}, truth={}, trained={})
    jobs = [job for job in phase5_jobs("sweep") if job["method"] == "STWF"]
    grids = {}
    for job in jobs:
        name = dataset_name(job["surface"], job["eta"], job["n_strikes"], job["n_mats"], job["seed"])
        data = load_dataset(ROOT / "data" / f"{name}.npz")
        prepared = prepare_data(data, DEFAULT_CONFIG["vega_floor_fraction"])
        maturities = pool_maturities(data)
        quad = STWFQuadrature(maturities, prepared["z_range"], n_hats=DEFAULT_CONFIG["n_hats"], **FROZEN_SIZES)
        report["datasets"][name] = dict(windows=len(quad.windows), points=quad.n_points(), z_range=list(prepared["z_range"]))
        grids.setdefault((tuple(np.round(maturities, 6)), tuple(prepared["z_range"])), name)
    print(f"{len(jobs)} data sets: quadrature built; {len(grids)} distinct (maturity set, z-range) combinations")

    ok = True
    for (maturities, z_range), example in grids.items():
        quad = STWFQuadrature(np.array(maturities), z_range, **FROZEN_SIZES)
        truth = stwf_residuals(price_a, sigma_a, quad)
        signal = stwf_residuals(price_a, lambda y, T: sigma_a(y, T, 1.05), quad)
        percent = 100 * max_abs(truth) / max_abs(signal)
        ok &= percent < 1.0
        report["truth"][example] = dict(maturities=list(maturities), percent_of_signal=percent)
        print(f"  truth test, maturities {np.round(maturities, 3).tolist()}: {percent:.3f} % of signal")

        price_net, vol_net, _ = load_models(ROOT, dict(zip(("surface", "eta", "n_strikes", "n_mats", "seed"),
                                                           _parse(example)), variant="default"))
        reference = stwf_residuals(price_net, vol_net, STWFQuadrature(np.array(maturities), z_range, **REFERENCE_SIZES))
        frozen = stwf_residuals(price_net, vol_net, quad)
        percent = 100 * max_abs(frozen - reference) / max_abs(reference)
        ok &= percent < 1.0
        report["trained"][example] = dict(percent_of_max_residual=percent)
        print(f"  trained Phase 3 Strong net {example}: {percent:.3f} % of max |R|")
    report["pass"] = bool(ok)
    print("PASS" if ok else "FAIL")
    (ROOT / "results" / "phase6_preflight.json").write_text(json.dumps(report, indent=1))


def _parse(name: str) -> tuple:
    surface, eta, grid, seed = name.split("_")
    n_strikes, n_mats = grid[1:].split("x")
    return surface, float(eta[3:]), int(n_strikes), int(n_mats), int(seed[4:])


if __name__ == "__main__":
    main()
