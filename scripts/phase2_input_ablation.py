"""Why the price net uses z = y/(0.2 sqrt T) as input and a zero-initialised last layer.

Data-only fit (stage 1 without arbitrage term), Surface A, eta = 0, seed 0, 5000 Adam steps at
lr 1e-3, for the four combinations of {y input (PDF), z input} x {random, zero last layer}.
Output: results/phase2_input_ablation.json. Run from finalproject/ (~2 min).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lvpinn.pinn as pinn  # noqa: E402
from lvpinn.data_generation import load_dataset  # noqa: E402
from lvpinn.training import prepare_data, iv_rmse_volpts  # noqa: E402

Z_INPUTS = pinn.network_inputs


def y_inputs(y: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    return torch.stack([y, 2.0 * torch.sqrt(T / pinn.T_MAX) - 1.0], dim=-1)


def main() -> None:
    torch.set_num_threads(2)
    data = load_dataset(ROOT / "data" / "A_eta0_n21x8_seed0.npz")
    prepared = prepare_data(data, 0.05)
    train, val = prepared["sets"]["train"], prepared["sets"]["val"]
    rows = []
    for input_name, input_fn in (("y (PDF)", y_inputs), ("z", Z_INPUTS)):
        for zero_init in (False, True):
            pinn.network_inputs = input_fn
            torch.manual_seed(0)
            net = pinn.PriceNet(prepared["sigma_bar"])
            if not zero_init:
                torch.manual_seed(0)
                net.correction[-1].reset_parameters()
            optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
            trace = {}
            for step in range(5001):
                optimizer.zero_grad()
                pinn.data_loss(net, train["y"], train["T"], train["c"], train["w"]).backward()
                optimizer.step()
                if step % 1000 == 0:
                    trace[step] = dict(train=iv_rmse_volpts(net, train), val=iv_rmse_volpts(net, val))
            rows.append(dict(input=input_name, zero_init_last_layer=zero_init, trace=trace))
            print(input_name, "zero-init" if zero_init else "random-init", trace[5000], flush=True)
    pinn.network_inputs = Z_INPUTS
    (ROOT / "results" / "phase2_input_ablation.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
