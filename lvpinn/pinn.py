"""Strong-form inverse PINN for the normalised Dupire equation c_T = sigma^2/2 (c_yy - c_y).

All loss terms are expressed in vol points so the lambda weights compare like with like
(a weight of 1 means one vol point of that term costs as much as one vol point of data misfit).
"""
from __future__ import annotations

import math

import torch
from torch import nn

torch.set_default_dtype(torch.float64)

# bounds of the vol network, the time range, and the scaling of the network inputs
SIGMA_MIN, SIGMA_MAX = 0.05, 1.0
T_MIN_COLLOCATION, T_MAX = 1.0 / 52.0, 2.0
Z_REFERENCE_VOL, Z_SCALE = 0.2, 2.5
# At the money dR/dsigma ~ 1/sqrt(2 pi T), so this turns sqrt(T)*R into an implied sigma error in vol points
RESIDUAL_TO_VOLPTS = 100.0 * math.sqrt(2.0 * math.pi)


def c_bs_torch(y: torch.Tensor, T: torch.Tensor, s: float | torch.Tensor) -> torch.Tensor:
    """Normalised Black–Scholes call price N(d1) - e^y N(d2), in torch so it can be differentiated."""
    total_std = s * torch.sqrt(T)
    d1 = (-y + 0.5 * total_std**2) / total_std
    return torch.special.ndtr(d1) - torch.exp(y) * torch.special.ndtr(d1 - total_std)


def network_inputs(y: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """(z/2.5, tau_hat) with z = y / (0.2 sqrt T).

    Using y directly failed: at T = 1/12 all quotes sit in |y| < 0.15, and the smooth tanh
    net could not resolve the smile on that scale (train IV-RMSE stuck at 0.86 vp on clean data).
    Smiles are close to functions of z, so z makes the target nearly separable.
    sqrt(T) in tau_hat spreads the short maturities, where prices move fastest.
    """
    z_hat = y / (Z_REFERENCE_VOL * torch.sqrt(T)) / Z_SCALE
    tau_hat = 2.0 * torch.sqrt(T / T_MAX) - 1.0
    return torch.stack([z_hat, tau_hat], dim=-1)


def mlp(width: int, depth: int) -> nn.Sequential:
    """A fully connected tanh network with 2 inputs and 1 output."""
    layers: list[nn.Module] = [nn.Linear(2, width), nn.Tanh()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.Tanh()]
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


class PriceNet(nn.Module):
    """c = c_BS(y, T; sigma_bar) + sqrt(T) N(y, T): the payoff kink and initial condition are exact."""

    def __init__(self, sigma_bar: float, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        self.sigma_bar = sigma_bar
        # the network part of the price (a correction on top of Black–Scholes)
        self.correction = mlp(width, depth)
        # Start exactly at c_BS(sigma_bar); a random correction starts ~17 vp away and fits slower
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, y: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        # Black–Scholes price + sqrt(T) * network
        return c_bs_torch(y, T, self.sigma_bar) + torch.sqrt(T) * self.correction(network_inputs(y, T)).squeeze(-1)


class VolNet(nn.Module):
    """sigma in [SIGMA_MIN, SIGMA_MAX], initialised to the constant sigma_bar."""

    def __init__(self, sigma_bar: float, width: int = 32, depth: int = 3) -> None:
        super().__init__()
        self.body = mlp(width, depth)
        # set the last layer so the network starts at the constant sigma_bar
        last = self.body[-1]
        nn.init.zeros_(last.weight)
        fraction = (sigma_bar - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN)
        nn.init.constant_(last.bias, math.log(fraction / (1.0 - fraction)))

    def forward(self, y: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        # the sigmoid keeps sigma between SIGMA_MIN and SIGMA_MAX
        return SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) * torch.sigmoid(self.body(network_inputs(y, T)).squeeze(-1))


def _grad(output: torch.Tensor, wrt: torch.Tensor) -> torch.Tensor:
    """Derivative of output with respect to wrt, kept in the graph so it can be differentiated again."""
    return torch.autograd.grad(output, wrt, grad_outputs=torch.ones_like(output), create_graph=True)[0]


def price_derivatives(price_net: PriceNet, y: torch.Tensor, T: torch.Tensor) -> dict[str, torch.Tensor]:
    """The price and its derivatives c_y, c_yy and c_T by automatic differentiation."""
    y = y.detach().requires_grad_(True)
    T = T.detach().requires_grad_(True)
    c = price_net(y, T)
    c_y = _grad(c, y)
    return dict(y=y, T=T, c=c, c_y=c_y, c_yy=_grad(c_y, y), c_T=_grad(c, T))


def vol_derivatives(vol_net: VolNet, y: torch.Tensor, T: torch.Tensor) -> dict[str, torch.Tensor]:
    """The vol and its derivatives sigma_y and sigma_T by automatic differentiation."""
    y = y.detach().requires_grad_(True)
    T = T.detach().requires_grad_(True)
    sigma = vol_net(y, T)
    return dict(sigma=sigma, sigma_y=_grad(sigma, y), sigma_T=_grad(sigma, T))


def sample_collocation(n_points: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """More points at short T (u^2 map); z-band slightly wider than the quotes, where sigma is identified."""
    # sample T (denser at short maturities) and z, then convert z to y
    u = torch.rand(n_points, generator=generator)
    T = T_MIN_COLLOCATION + (T_MAX - T_MIN_COLLOCATION) * u**2
    z = -3.0 + 5.0 * torch.rand(n_points, generator=generator)
    return 0.2 * torch.sqrt(T) * z, T


def data_loss(price_net: PriceNet, y: torch.Tensor, T: torch.Tensor, c_obs: torch.Tensor, vega_weight: torch.Tensor) -> torch.Tensor:
    """Mean squared price error divided by vega, so it is an implied-vol error in vol points^2."""
    return torch.mean((100.0 * (price_net(y, T) - c_obs) / vega_weight) ** 2)


def physics_losses(
    price_net: PriceNet, vol_net: VolNet | None, y: torch.Tensor, T: torch.Tensor, with_pde: bool = True
) -> dict[str, torch.Tensor]:
    """PDE residual, arbitrage and smoothness terms at collocation points, all in vol points^2.

    with_pde=False is used by the weak-form PINNs: their residual replaces "pde", while the arbitrage
    and smoothness terms stay on these collocation points, so only the residual differs between methods.
    """
    # get the price derivatives; c_yy - c_y is proportional to the density and must be positive
    d = price_derivatives(price_net, y, T)
    density_term = d["c_yy"] - d["c_y"]
    # factor that turns a residual into vol points
    scale = RESIDUAL_TO_VOLPTS * torch.sqrt(d["T"].detach())
    # arbitrage penalty: calendar (c_T < 0) and butterfly (density < 0)
    out = dict(arb=torch.mean((scale * torch.relu(-d["c_T"])) ** 2 + (scale * torch.relu(-density_term)) ** 2))
    if vol_net is not None:
        v = vol_derivatives(vol_net, y, T)
        if with_pde:
            # the Dupire residual c_T - sigma^2/2 (c_yy - c_y)
            residual = d["c_T"] - 0.5 * v["sigma"] ** 2 * density_term
            out["pde"] = torch.mean((scale * residual) ** 2)
        # smoothness term: mean squared gradient of sigma
        out["smooth"] = torch.mean((100.0 * v["sigma_y"]) ** 2 + (100.0 * v["sigma_T"]) ** 2)
    return out
