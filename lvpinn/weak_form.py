"""Weak-form (WF) and space-time weak-form (STWF) Dupire residuals, in torch.

With a = sigma^2/2 and hat test functions phi_m (see "Weak forms of the PDE term" in the notebook):

    R^WF_m(T) = int c_T phi_m dy + int c_y [a_y phi_m + a phi_m' + a phi_m] dy
    R^ST_m    = (1/tau) { int phi_m [c(T_b) - c(T_a)] dy + int_{T_a}^{T_b} int c_y [ ... ] dy dT }

Only first derivatives of c appear. Every function takes callables price_fn(y, T) and sigma_fn(y, T),
so the networks and the closed-form Surface A go through exactly the same code.

Scaling to vol points (same convention as the strong residual sqrt(T) R * RESIDUAL_TO_VOLPTS):
at the money a uniform sigma error d_sigma gives R ~ -d_sigma / sqrt(2 pi T). Dividing a hat
integral by int phi = h gives a phi-weighted mean of R, and a window mean of T^(-1/2) times
(sqrt(T_a) + sqrt(T_b)) / 2 is exactly T-independent, so all three residual families read
"about d_sigma in vol points" and lambda_r means the same thing for each.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

from .pinn import RESIDUAL_TO_VOLPTS, T_MAX, T_MIN_COLLOCATION, Z_REFERENCE_VOL, _grad

TensorFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def gauss_legendre(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss–Legendre nodes and weights on [-1, 1] as torch tensors."""
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.as_tensor(x), torch.as_tensor(w)


def hat_layout(z_lo: float, z_hi: float, n_hats: int) -> tuple[torch.Tensor, float]:
    """Equally spaced centres with every support [c - h, c + h] inside [z_lo, z_hi] and h = 1.5 spacing."""
    spacing = (z_hi - z_lo) / (n_hats + 2)
    h = 1.5 * spacing
    return z_lo + h + spacing * torch.arange(n_hats, dtype=torch.float64), h


def hat_quadrature(centres: torch.Tensor, h: float, n_per_segment: int, split_at_zero: bool = False) -> dict:
    """Gauss–Legendre nodes on each hat, split at the peak, where phi' jumps.

    With split_at_zero, each half is split again: at 0 if 0 lies inside it (the payoff kink and the
    steep c_y of short maturities), otherwise at its midpoint, so every hat has the same node count.
    Returns tensors of shape (M, S): nodes, weights, phi, dphi.
    """
    # end points and peak of every hat
    x, w = gauss_legendre(n_per_segment)
    left, peak, right = centres - h, centres, centres + h
    if split_at_zero:
        mid_left = torch.where((left < 0) & (0 < peak), torch.zeros_like(peak), 0.5 * (left + peak))
        mid_right = torch.where((peak < 0) & (0 < right), torch.zeros_like(peak), 0.5 * (peak + right))
        # four segments per hat; the last number is the sign of the hat's slope on that segment
        segments = [(left, mid_left, 1.0), (mid_left, peak, 1.0), (peak, mid_right, -1.0), (mid_right, right, -1.0)]
    else:
        segments = [(left, peak, 1.0), (peak, right, -1.0)]
    # map the Gauss–Legendre nodes from [-1, 1] onto every segment
    nodes, weights, slopes = [], [], []
    for lo, hi, sign in segments:
        half_length = (0.5 * (hi - lo))[:, None]
        nodes.append(0.5 * (lo + hi)[:, None] + half_length * x[None, :])
        weights.append(half_length * w[None, :])
        slopes.append(torch.full((centres.numel(), n_per_segment), sign / h))
    nodes, weights, dphi = torch.cat(nodes, 1), torch.cat(weights, 1), torch.cat(slopes, 1)
    # value of the hat function at every node
    phi = 1.0 - torch.abs(nodes - centres[:, None]) / h
    return dict(nodes=nodes, weights=weights, phi=phi, dphi=dphi, h=h, centres=centres)


def first_derivatives(price_fn: TensorFn, sigma_fn: TensorFn, y: torch.Tensor, T: torch.Tensor,
                      with_c_T: bool) -> dict[str, torch.Tensor]:
    """c_y (and c_T if asked), sigma and sigma_y at the given points. No second derivatives are needed."""
    y = y.detach().requires_grad_(True)
    T = T.detach().requires_grad_(with_c_T)
    c = price_fn(y, T)
    out = dict(c_y=_grad(c, y))
    if with_c_T:
        out["c_T"] = _grad(c, T)
    # sigma and its y-derivative, on a separate copy of y
    y_vol = y.detach().requires_grad_(True)
    sigma = sigma_fn(y_vol, T.detach())
    out.update(sigma=sigma, sigma_y=_grad(sigma, y_vol))
    return out


def weak_space_integrand(d: dict, phi: torch.Tensor, dphi: torch.Tensor) -> torch.Tensor:
    """c_y [a_y phi + a phi' + a phi], with a = sigma^2 / 2 and a_y = sigma sigma_y."""
    a = 0.5 * d["sigma"] ** 2
    return d["c_y"] * (d["sigma"] * d["sigma_y"] * phi + a * (dphi + phi))


def strong_residual(price_fn: TensorFn, sigma_fn: TensorFn, y: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """c_T - a (c_yy - c_y) with autograd c_yy; used only by the equivalence checks."""
    y = y.detach().requires_grad_(True)
    T = T.detach().requires_grad_(True)
    c = price_fn(y, T)
    c_y = _grad(c, y)
    sigma = sigma_fn(y.detach(), T.detach())
    return _grad(c, T) - 0.5 * sigma**2 * (_grad(c_y, y) - c_y)


class WFQuadrature:
    """Hats laid out in z = y / (0.2 sqrt T) on the quoted band, so one layout serves every T."""

    def __init__(self, z_range: tuple[float, float], n_hats: int = 20, n_per_half: int = 4) -> None:
        # build the hats and their quadrature once, in z
        centres, h = hat_layout(z_range[0], z_range[1], n_hats)
        self.z = hat_quadrature(centres, h, n_per_half)
        # y = 0.2 sqrt(T) z: weights scale by 0.2 sqrt(T), phi' by 1 / (0.2 sqrt(T)), h_y = 0.2 sqrt(T) h_z
        # so sqrt(T) R / h_y * RESIDUAL_TO_VOLPTS has a T-independent factor
        self.scale = RESIDUAL_TO_VOLPTS / (Z_REFERENCE_VOL * h)

    def nodes(self, T: torch.Tensor) -> dict:
        """The quadrature nodes, weights and hat values in y for the given maturities."""
        # stretch the z layout to y = 0.2 sqrt(T) z for every T
        band = (Z_REFERENCE_VOL * torch.sqrt(T))[:, None, None]
        n_T = T.numel()
        shape = (n_T,) + tuple(self.z["nodes"].shape)
        return dict(y=(band * self.z["nodes"][None]).reshape(-1), T=T[:, None, None].expand(shape).reshape(-1),
                    weights=(band * self.z["weights"][None]).expand(shape), phi=self.z["phi"][None].expand(shape),
                    dphi=(self.z["dphi"][None] / band).expand(shape), shape=shape)


def wf_residuals(price_fn: TensorFn, sigma_fn: TensorFn, T: torch.Tensor, quad: WFQuadrature) -> torch.Tensor:
    """Scaled R^WF (vol points), shape (len(T), M)."""
    # derivatives at all nodes, reshaped to (maturity, hat, node)
    q = quad.nodes(T)
    d = first_derivatives(price_fn, sigma_fn, q["y"], q["T"], with_c_T=True)
    d = {key: value.reshape(q["shape"]) for key, value in d.items()}
    # integrate over y for every hat and scale to vol points
    integrand = d["c_T"] * q["phi"] + weak_space_integrand(d, q["phi"], q["dphi"])
    return quad.scale * torch.sum(q["weights"] * integrand, dim=-1)


def strong_tested_residuals(price_fn: TensorFn, sigma_fn: TensorFn, T: torch.Tensor, quad: WFQuadrature) -> torch.Tensor:
    """int R_strong phi_m dy with the same nodes and scaling as wf_residuals (equivalence check)."""
    q = quad.nodes(T)
    residual = strong_residual(price_fn, sigma_fn, q["y"], q["T"]).reshape(q["shape"])
    return quad.scale * torch.sum(q["weights"] * residual * q["phi"], dim=-1)


def sample_wf_times(n_times: int, generator: torch.Generator) -> torch.Tensor:
    """Same u^2 map as the strong collocation: more times at short maturities."""
    u = torch.rand(n_times, generator=generator)
    return T_MIN_COLLOCATION + (T_MAX - T_MIN_COLLOCATION) * u**2


def payoff(y: torch.Tensor) -> torch.Tensor:
    """The normalised call payoff (1 - e^y)^+, which is the exact price at T = 0."""
    return torch.clamp(1.0 - torch.exp(y), min=0.0)


class STWFQuadrature:
    """All nodes and weights of the space-time weak form, precomputed once.

    Windows: [0, T_1] and [T_k, T_k+step] over the given maturities, for step = 1..max_window_step
    (1 = consecutive maturities only; 2 adds the plan's longer [T_k, T_k+2] windows). Hats are fixed within a window, on the quoted band at T_a (at T_1
    for the first window). The first window substitutes T = s^2 and splits each hat at y = 0.
    """

    def __init__(self, maturities: np.ndarray, z_range: tuple[float, float], n_hats: int = 20,
                 n_y: int = 8, n_t: int = 8, n_y_first: int = 16, n_t_first: int = 16,
                 max_window_step: int = 1) -> None:
        # the time windows: [0, T_1] and then between consecutive maturities
        maturities = np.sort(np.unique(np.asarray(maturities, float)))
        windows = [(0.0, float(maturities[0]))]
        for step in range(1, max_window_step + 1):
            windows += [(float(maturities[k]), float(maturities[k + step])) for k in range(len(maturities) - step)]
        self.windows = windows
        # inner = nodes of the double integral, ends = nodes of the price difference at the window ends
        centres_z, h_z = hat_layout(z_range[0], z_range[1], n_hats)
        inner = dict(y=[], T=[], w=[], phi=[], dphi=[], index=[])
        ends = dict(y=[], T=[], w=[], index=[])
        payoff_terms, scales = torch.zeros(len(windows) * n_hats), []
        for k, (T_a, T_b) in enumerate(windows):
            # hats for this window, fixed in y
            first = T_a == 0.0
            band = Z_REFERENCE_VOL * math.sqrt(T_b if first else T_a)
            q = hat_quadrature(centres_z * band, h_z * band, n_y_first if first else n_y, split_at_zero=first)
            # time nodes of this window (T = s^2 in the first window, to put more nodes near 0)
            n_time = n_t_first if first else n_t
            x, w = gauss_legendre(n_time)
            if first:
                s = 0.5 * math.sqrt(T_b) * (x + 1.0)
                T_nodes, T_weights = s**2, w * 0.5 * math.sqrt(T_b) * 2.0 * s
            else:
                T_nodes, T_weights = 0.5 * (T_a + T_b) + 0.5 * (T_b - T_a) * x, 0.5 * (T_b - T_a) * w
            # store the nodes of the double integral, one copy of the y-nodes per time node
            index = (k * n_hats + torch.arange(n_hats))[:, None]
            M, S = q["nodes"].shape
            for T_node, T_weight in zip(T_nodes, T_weights):
                inner["y"].append(q["nodes"])
                inner["T"].append(torch.full((M, S), float(T_node)))
                inner["w"].append(q["weights"] * T_weight)
                inner["phi"].append(q["phi"])
                inner["dphi"].append(q["dphi"])
                inner["index"].append(index.expand(M, S))
            # store the nodes of the two end terms, + at T_b and - at T_a
            for T_end, sign in ((T_b, 1.0), (T_a, -1.0)):
                if T_end == 0.0:
                    # c(y, 0) is the payoff exactly (the BS ansatz builds it in); the net cannot be evaluated at T = 0
                    payoff_terms[k * n_hats:(k + 1) * n_hats] = -torch.sum(q["weights"] * q["phi"] * payoff(q["nodes"]), 1)
                    continue
                ends["y"].append(q["nodes"])
                ends["T"].append(torch.full((M, S), T_end))
                ends["w"].append(sign * q["weights"] * q["phi"])
                ends["index"].append(index.expand(M, S))
            # factor that turns this window's residual into vol points
            scale = RESIDUAL_TO_VOLPTS * 0.5 * (math.sqrt(T_a) + math.sqrt(T_b)) / ((T_b - T_a) * q["h"])
            scales.append(torch.full((n_hats,), scale))
        # flatten everything into long tensors, so one network call covers all windows
        self.inner = {key: torch.cat([t.reshape(-1) for t in value]) for key, value in inner.items()}
        self.ends = {key: torch.cat([t.reshape(-1) for t in value]) for key, value in ends.items()}
        self.payoff_terms = payoff_terms
        self.scale = torch.cat(scales)
        self.n_hats = n_hats

    def n_points(self) -> int:
        """Total number of points where the networks are evaluated."""
        return self.inner["y"].numel() + self.ends["y"].numel()


def stwf_residuals(price_fn: TensorFn, sigma_fn: TensorFn, quad: STWFQuadrature) -> torch.Tensor:
    """Scaled R^ST (vol points), shape (n_windows, M)."""
    # the double integral, summed into one entry per (window, hat)
    d = first_derivatives(price_fn, sigma_fn, quad.inner["y"], quad.inner["T"], with_c_T=False)
    integrand = quad.inner["w"] * weak_space_integrand(d, quad.inner["phi"], quad.inner["dphi"])
    total = quad.payoff_terms.clone().index_add(0, quad.inner["index"].long(), integrand)
    # add the price difference between the two ends of each window
    end_values = quad.ends["w"] * price_fn(quad.ends["y"], quad.ends["T"])
    total = total.index_add(0, quad.ends["index"].long(), end_values)
    return (quad.scale * total).reshape(len(quad.windows), quad.n_hats)
