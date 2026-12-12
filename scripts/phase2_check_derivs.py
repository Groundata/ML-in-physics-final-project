"""Step 2.1: with N_theta = 0, autograd derivatives of the price net equal closed-form BS Greeks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.black_scholes import c_bs  # noqa: E402
from lvpinn.pinn import PriceNet, price_derivatives  # noqa: E402


def main() -> None:
    s = 0.22
    net = PriceNet(sigma_bar=s)
    with torch.no_grad():
        net.correction[-1].weight.zero_()
        net.correction[-1].bias.zero_()
    generator = torch.Generator().manual_seed(0)
    T = 1 / 52 + (2 - 1 / 52) * torch.rand(500, generator=generator)
    y = 0.2 * torch.sqrt(T) * (-3 + 5 * torch.rand(500, generator=generator))
    d = price_derivatives(net, y, T)

    y_np, T_np = y.numpy(), T.numpy()
    total_std = s * np.sqrt(T_np)
    d2 = (-y_np - 0.5 * total_std**2) / total_std
    phi_d2 = np.exp(-0.5 * d2**2) / np.sqrt(2 * np.pi)
    closed = dict(
        c=c_bs(y_np, T_np, s),
        c_y=-np.exp(y_np) * ndtr(d2),
        density=np.exp(y_np) * phi_d2 / total_std,
        c_T=0.5 * s * np.exp(y_np) * phi_d2 / np.sqrt(T_np),
    )
    auto = dict(
        c=d["c"].detach().numpy(),
        c_y=d["c_y"].detach().numpy(),
        density=(d["c_yy"] - d["c_y"]).detach().numpy(),
        c_T=d["c_T"].detach().numpy(),
    )
    errors = {key: float(np.max(np.abs(auto[key] - closed[key]))) for key in closed}
    errors["passed_1e-10"] = all(value < 1e-10 for value in errors.values())
    out = ROOT / "results" / "phase2_check_derivs.json"
    out.write_text(json.dumps(errors, indent=2))
    print(json.dumps(errors, indent=2))


if __name__ == "__main__":
    main()
