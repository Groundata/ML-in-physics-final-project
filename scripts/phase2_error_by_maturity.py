"""Where do the sigma errors sit? RMSE (vol points) per maturity band inside the evaluation region.

Uses the saved frozen-run models. Output: results/phase2_error_by_maturity.json. Run from finalproject/.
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
from lvpinn.pinn import PriceNet, VolNet  # noqa: E402
from lvpinn.surfaces import SIGMA_FUNCTIONS  # noqa: E402
from lvpinn.training import evaluation_grid, prepare_data, r0_sigma  # noqa: E402

T_BANDS = ((1 / 12, 0.25), (0.25, 0.75), (0.75, 2.0001))
Z_BANDS = ((-2.5, -1.0), (-1.0, 0.5), (0.5, 1.5001))


def main() -> None:
    out = {}
    for surface, eta in (("A", 0.0), ("A", 0.5), ("B", 0.0), ("B", 0.5)):
        name = dataset_name(surface, eta, 21, 8, 0)
        prepared = prepare_data(load_dataset(ROOT / "data" / f"{name}.npz"), 0.05)
        state = torch.load(ROOT / "models" / "phase2" / f"{name}_frozen_v2.pt")
        vol_net, stage1 = VolNet(state["sigma_bar"]), PriceNet(state["sigma_bar"])
        vol_net.load_state_dict(state["vol_net"])
        stage1.load_state_dict(state["stage1_net"])
        YY, TT, ZZ = evaluation_grid(prepared["z_range"], prepared["T_range"], n=100)
        y_t, T_t = torch.as_tensor(YY.ravel()), torch.as_tensor(TT.ravel())
        with torch.no_grad():
            sigma_pinn = vol_net(y_t, T_t).numpy().reshape(YY.shape)
        sigma_r0 = r0_sigma(stage1, y_t, T_t).numpy().reshape(YY.shape)
        truth = SIGMA_FUNCTIONS[surface](YY, TT)
        rows = {}
        for label, axis, bands in (("T", TT, T_BANDS), ("z", ZZ, Z_BANDS)):
            for lo, hi in bands:
                mask = (axis >= lo) & (axis < hi)
                rows[f"{label} in [{lo:.3g},{hi:.3g})"] = dict(
                    pinn=float(np.sqrt(np.mean((100 * (sigma_pinn - truth)[mask]) ** 2))),
                    r0=float(np.sqrt(np.mean((100 * (sigma_r0 - truth)[mask]) ** 2))),
                    pinn_bias=float(np.mean(100 * (sigma_pinn - truth)[mask])))
        out[name] = rows
        print(name)
        for key, value in rows.items():
            print(f"  {key:18s} PINN {value['pinn']:6.2f}  R0 {value['r0']:6.2f}  PINN bias {value['pinn_bias']:+6.2f}")
    (ROOT / "results" / "phase2_error_by_maturity.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
