"""Phase 5 checks of the torch weak-form residuals that training uses (lvpinn/weak_form.py).

Run from finalproject/:  python3 scripts/phase5_check_residuals.py [--trained]

All residuals are in vol points (vp): a uniform 1 vp sigma error at the money reads about 1 vp.
1. Truth test and quadrature convergence (closed-form Surface A); picks the node counts.
2. Constant-vol test (c = c_BS(0.2), sigma = 0.2), including the first STWF window.
3. Scale check: true c with sigma + 1 vp should read about -1 vp in all three residual families.
4. Boundary test: a hat cut by the integration edge fails by exactly the dropped boundary term.
5. Equivalence on trained networks: int R_strong phi (autograd c_yy) = R^WF.
6. Time per Adam step of each loss.
--trained also runs check 5 on the Phase 5 WF/STWF networks (after they exist).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.data_generation import MATURITIES, TEST_MATURITY_INDEX  # noqa: E402
from lvpinn.experiments import load_models  # noqa: E402
from lvpinn.pinn import RESIDUAL_TO_VOLPTS, c_bs_torch  # noqa: E402
from lvpinn.surfaces import MIX_VOLS, MIX_WEIGHTS  # noqa: E402
from lvpinn.weak_form import (  # noqa: E402
    STWFQuadrature, WFQuadrature, first_derivatives, gauss_legendre, strong_residual, strong_tested_residuals,
    stwf_residuals, weak_space_integrand, wf_residuals,
)

torch.set_default_dtype(torch.float64)
Z_RANGE = (-2.5, 1.5)
POOL_MATURITIES = np.delete(MATURITIES, TEST_MATURITY_INDEX)
OUT = ROOT / "results" / "phase5_checks.json"
report: dict = {}


def price_a(y: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    return sum(float(weight) * c_bs_torch(y, T, float(vol)) for weight, vol in zip(MIX_WEIGHTS, MIX_VOLS))


def sigma_a(y: torch.Tensor, T: torch.Tensor, scale: float = 1.0, shift: float = 0.0) -> torch.Tensor:
    terms = []
    for weight, vol in zip(MIX_WEIGHTS, MIX_VOLS):
        var = float(vol) ** 2 * T
        terms.append(np.log(weight) - (y + 0.5 * var) ** 2 / (2 * var) - 0.5 * torch.log(2 * np.pi * var))
    posterior = torch.softmax(torch.stack(terms), dim=0)
    variance = sum(float(vol) ** 2 * posterior[i] for i, vol in enumerate(MIX_VOLS))
    return scale * torch.sqrt(variance) + shift


def bumped(scale: float = 1.0, shift: float = 0.0):
    return lambda y, T: sigma_a(y, T, scale, shift)


def max_abs(tensor: torch.Tensor) -> float:
    return float(tensor.detach().abs().max())


# 1. Truth test and quadrature convergence ------------------------------------------------------
print("1. Truth test (true c, true sigma) vs signal (sigma x 1.05), max over hats, in vp")
T_test = torch.tensor([1 / 52, 1 / 12, 0.5, 2.0])
truth_wf = {}
for n in (2, 4, 8, 16):
    quad = WFQuadrature(Z_RANGE, n_per_half=n)
    true = max_abs(wf_residuals(price_a, sigma_a, T_test, quad))
    signal = max_abs(wf_residuals(price_a, bumped(1.05), T_test, quad))
    truth_wf[n] = dict(truth=true, signal=signal)
    print(f"  WF   n/half={n:2d}: truth {true:.1e}  signal {signal:.2f}")
report["truth_wf"] = truth_wf

truth_stwf = {}
for n_y, n_t in ((4, 4), (8, 4), (8, 8), (16, 16)):
    quad = STWFQuadrature(POOL_MATURITIES, Z_RANGE, n_y=n_y, n_t=n_t, n_y_first=32, n_t_first=32)
    true = stwf_residuals(price_a, sigma_a, quad)[1:]
    signal = stwf_residuals(price_a, bumped(1.05), quad)[1:]
    truth_stwf[f"{n_y}x{n_t}"] = dict(truth=max_abs(true), signal=max_abs(signal))
    print(f"  STWF later windows n_y={n_y:2d} n_t={n_t:2d}: truth {max_abs(true):.1e}  signal {max_abs(signal):.2f}")
report["truth_stwf_later_windows"] = truth_stwf

truth_first = {}
for n_y, n_t in ((4, 8), (8, 8), (8, 16), (16, 16), (32, 32)):
    quad = STWFQuadrature(POOL_MATURITIES[:1], Z_RANGE, n_y_first=n_y, n_t_first=n_t)
    true = stwf_residuals(price_a, sigma_a, quad)
    signal = stwf_residuals(price_a, bumped(1.05), quad)
    truth_first[f"{n_y}x{n_t}"] = dict(truth=max_abs(true), signal=max_abs(signal), points=quad.n_points())
    print(f"  STWF first window [0,T1] n_y/segment={n_y:2d} n_t={n_t:2d} ({quad.n_points()} pts): "
          f"truth {max_abs(true):.1e}  signal {max_abs(signal):.2f}")
report["truth_stwf_first_window"] = truth_first

# 1b. The same convergence on trained networks (Phase 3 Strong nets, eta = 0.5, seed 0) ----------
# Chosen sizes = smallest whose error, against 16-32-node references, is below 1% of max |R| on the
# truth test AND on both trained nets: WF 4/half, STWF later windows 8x8, first window 16x16.
print("1b. Quadrature error on trained nets vs reference, as % of max |R|")
T_net = torch.tensor([1 / 52, 1 / 12, 0.25, 1.0, 2.0])
quad_net = {}
for surface in ("A", "B"):
    price_net, vol_net, _ = load_models(ROOT, dict(surface=surface, eta=0.5, n_strikes=21, n_mats=8, seed=0, variant="default"))
    ref = wf_residuals(price_net, vol_net, T_net, WFQuadrature(Z_RANGE, n_per_half=16))
    for n in (4, 8):
        diff = max_abs(wf_residuals(price_net, vol_net, T_net, WFQuadrature(Z_RANGE, n_per_half=n)) - ref)
        quad_net[f"{surface}_WF_{n}"] = 100 * diff / max_abs(ref)
    ref = stwf_residuals(price_net, vol_net, STWFQuadrature(POOL_MATURITIES, Z_RANGE, n_y=16, n_t=16, n_y_first=32, n_t_first=32))
    for n_y, n_t, n_y1, n_t1 in ((4, 4, 8, 16), (8, 8, 16, 16)):
        diff = stwf_residuals(price_net, vol_net, STWFQuadrature(POOL_MATURITIES, Z_RANGE, n_y=n_y, n_t=n_t,
                                                                 n_y_first=n_y1, n_t_first=n_t1)) - ref
        quad_net[f"{surface}_STWF_later_{n_y}x{n_t}"] = 100 * max_abs(diff[1:]) / max_abs(ref)
        quad_net[f"{surface}_STWF_first_{n_y1}x{n_t1}"] = 100 * max_abs(diff[0]) / max_abs(ref)
for key, value in quad_net.items():
    print(f"  {key}: {value:.3f} %")
report["quadrature_on_trained_nets_percent"] = quad_net

# 2. Constant vol ------------------------------------------------------------------------------
print("2. Constant-vol test (c = c_BS(0.2), sigma = 0.2), max |R| in vp")
bs_price = lambda y, T: c_bs_torch(y, T, 0.2)  # noqa: E731
flat = lambda y, T: 0.2 + 0.0 * y  # noqa: E731  (0*y keeps an autograd graph for sigma_y)
quad_stwf = STWFQuadrature(POOL_MATURITIES, Z_RANGE, n_y=8, n_t=8, n_y_first=16, n_t_first=16)
const = dict(wf=max_abs(wf_residuals(bs_price, flat, T_test, WFQuadrature(Z_RANGE))),
             stwf_first=max_abs(stwf_residuals(bs_price, flat, quad_stwf)[0]),
             stwf_later=max_abs(stwf_residuals(bs_price, flat, quad_stwf)[1:]))
print("  " + ", ".join(f"{key} {value:.1e}" for key, value in const.items()))
report["constant_vol"] = const

# 3. Scale check -------------------------------------------------------------------------------
print("3. Scale check: true c, sigma + 1 vp; hat nearest the money (should be about -1 vp everywhere)")
plus_one = bumped(shift=0.01)
quad_wf = WFQuadrature(Z_RANGE, n_per_half=4)
atm_hat = int(torch.argmin(quad_wf.z["centres"].abs()))
T_scale = torch.tensor(sorted(set(POOL_MATURITIES.tolist())))
strong_atm = (RESIDUAL_TO_VOLPTS * torch.sqrt(T_scale) * strong_residual(price_a, plus_one, torch.zeros_like(T_scale), T_scale))
wf_atm = wf_residuals(price_a, plus_one, T_scale, quad_wf)[:, atm_hat]
stwf_atm = stwf_residuals(price_a, plus_one, quad_stwf)[:, atm_hat]
scale_rows = []
for i, T in enumerate(T_scale.tolist()):
    window = quad_stwf.windows[i]
    scale_rows.append(dict(T=T, strong=float(strong_atm[i].detach()), wf=float(wf_atm[i].detach()), stwf_window=window, stwf=float(stwf_atm[i].detach())))
    print(f"  T={T:.3f}: strong {float(strong_atm[i]):+.3f}  WF {float(wf_atm[i]):+.3f}  "
          f"STWF [{window[0]:.3f},{window[1]:.3f}] {float(stwf_atm[i]):+.3f}")
report["scale_check"] = scale_rows

# 4. Boundary test -----------------------------------------------------------------------------
print("4. Boundary test: hat [c-h, c+h] integrated only up to b = c + h/2")
centre, h, T_b = 0.0, 0.05, 0.5
x, w = gauss_legendre(16)
pieces = [(centre - h, centre, 1.0 / h), (centre, centre + h / 2, -1.0 / h)]
y_nodes = torch.cat([0.5 * (lo + hi) + 0.5 * (hi - lo) * x for lo, hi, _ in pieces])
weights = torch.cat([0.5 * (hi - lo) * w for lo, hi, _ in pieces])
dphi = torch.cat([torch.full((16,), slope) for _, _, slope in pieces])
phi = 1 - torch.abs(y_nodes - centre) / h
T_nodes = torch.full_like(y_nodes, T_b)
wrong_sigma = lambda y, T: 0.25 + 0.3 * torch.tanh(y / 0.2)  # noqa: E731  (does not solve the PDE with c_A)
d = first_derivatives(price_a, wrong_sigma, y_nodes, T_nodes, with_c_T=True)
weak = torch.sum(weights * (d["c_T"] * phi + weak_space_integrand(d, phi, dphi)))
strong = torch.sum(weights * strong_residual(price_a, wrong_sigma, y_nodes, T_nodes) * phi)
b = torch.tensor([centre + h / 2])
d_b = first_derivatives(price_a, wrong_sigma, b, torch.tensor([T_b]), with_c_T=False)
boundary = -(0.5 * d_b["sigma"] ** 2 * 0.5 * d_b["c_y"])  # -[a phi c_y](b), phi(b) = 1/2
boundary_row = dict(strong_minus_weak=float(strong - weak), predicted_boundary_term=float(boundary),
                    mismatch=float(abs(strong - weak - boundary)))
print(f"  int R phi - R^WF = {boundary_row['strong_minus_weak']:+.6e}, predicted -a phi c_y(b) = "
      f"{boundary_row['predicted_boundary_term']:+.6e}, mismatch {boundary_row['mismatch']:.1e}")
report["boundary_test"] = boundary_row

# 5. Equivalence on trained networks ---------------------------------------------------------------


def equivalence(price_net, vol_net, label: str) -> dict:
    quad = WFQuadrature(Z_RANGE, n_per_half=8)
    T_eq = torch.tensor([1 / 52, 1 / 12, 0.25, 0.5, 1.0, 2.0])
    weak_r = wf_residuals(price_net, vol_net, T_eq, quad)
    strong_r = strong_tested_residuals(price_net, vol_net, T_eq, quad)
    row = dict(max_difference=max_abs(weak_r - strong_r), max_residual=max_abs(strong_r))
    print(f"  {label}: max |R^WF - int R_strong phi| = {row['max_difference']:.1e} vp (residuals up to {row['max_residual']:.2f} vp)")
    return row


print("5. Equivalence on trained networks")
report["equivalence"] = {}
for surface in ("A", "B"):
    job = dict(surface=surface, eta=0.5, n_strikes=21, n_mats=8, seed=0, variant="default")
    price_net, vol_net, _ = load_models(ROOT, job)
    report["equivalence"][f"Strong_{surface}"] = equivalence(price_net, vol_net, f"Phase 3 Strong, {surface} eta=0.5 seed 0")

parser = argparse.ArgumentParser()
parser.add_argument("--trained", action="store_true")
args = parser.parse_args()
if args.trained:
    from lvpinn.experiments import load_phase5_models  # noqa: E402
    for path in sorted((ROOT / "models" / "phase5").glob("*_stab.pt")):
        price_net, vol_net = load_phase5_models(path)
        report["equivalence"][path.stem] = equivalence(price_net, vol_net, path.stem)

# 6. Time per Adam step ------------------------------------------------------------------------
print("6. Time per Adam step (forward + backward), Phase 3 A net, threads =", torch.get_num_threads())
from lvpinn.pinn import physics_losses, sample_collocation  # noqa: E402
from lvpinn.weak_form import sample_wf_times  # noqa: E402

price_net, vol_net, _ = load_models(ROOT, dict(surface="A", eta=0.5, n_strikes=21, n_mats=8, seed=0, variant="default"))
generator = torch.Generator().manual_seed(0)
y_col, T_col = sample_collocation(2048, generator)
T_wf = sample_wf_times(64, generator)
loss_fns = {
    "strong (pde+arb+smooth)": lambda: sum(physics_losses(price_net, vol_net, y_col, T_col).values()),
    "arb+smooth only": lambda: sum(physics_losses(price_net, vol_net, y_col, T_col, with_pde=False).values()),
    "WF residual (64 T)": lambda: torch.mean(wf_residuals(price_net, vol_net, T_wf, quad_wf) ** 2),
    "STWF residual": lambda: torch.mean(stwf_residuals(price_net, vol_net, quad_stwf) ** 2),
}
timing = {}
for label, loss_fn in loss_fns.items():
    for _ in range(2):
        loss_fn().backward()
    start = time.perf_counter()
    for _ in range(10):
        loss_fn().backward()
    timing[label] = (time.perf_counter() - start) / 10
    print(f"  {label}: {1000 * timing[label]:.1f} ms")
report["ms_per_step"] = {key: 1000 * value for key, value in timing.items()}
report["stwf_points"] = quad_stwf.n_points()
report["threads"] = torch.get_num_threads()
OUT.write_text(json.dumps(report, indent=1))
print(f"written {OUT.relative_to(ROOT)}")
