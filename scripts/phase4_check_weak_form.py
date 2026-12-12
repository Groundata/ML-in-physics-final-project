"""Phase 4 checks: WF / STWF residuals on the closed-form Surface A (numbers quoted in the notebook).

Run from finalproject/: python3 scripts/phase4_check_weak_form.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lvpinn.surfaces import MIX_VOLS, MIX_WEIGHTS, surface_a_price, surface_a_sigma, surface_b_sigma  # noqa: E402


def c_y(y, T):
    out = 0.0
    for weight, s in zip(MIX_WEIGHTS, MIX_VOLS):
        d2 = (-y - 0.5 * s**2 * T) / (s * np.sqrt(T))
        out = out - weight * np.exp(y) * norm.cdf(d2)
    return out


def c_yy(y, T):
    out = 0.0
    for weight, s in zip(MIX_WEIGHTS, MIX_VOLS):
        d2 = (-y - 0.5 * s**2 * T) / (s * np.sqrt(T))
        out = out + weight * np.exp(y) * (-norm.cdf(d2) + norm.pdf(d2) / (s * np.sqrt(T)))
    return out


def c_T(y, T, h=1e-5):
    return (surface_a_price(y, T + h) - surface_a_price(y, T - h)) / (2 * h)


def make_a(sigma_fn, scale=1.0):
    a = lambda y, T: 0.5 * (scale * sigma_fn(y, T)) ** 2
    a_y = lambda y, T, h=1e-6: (a(y + h, T) - a(y - h, T)) / (2 * h)
    return a, a_y


def hat_nodes(center, h, n):
    x, w = np.polynomial.legendre.leggauss(n)
    left = center - h / 2 + x * h / 2
    right = center + h / 2 + x * h / 2
    y = np.concatenate([left, right])
    weights = np.concatenate([w, w]) * h / 2
    phi = 1 - np.abs(y - center) / h
    dphi = np.where(y < center, 1 / h, -1 / h)
    return y, weights, phi, dphi


def r_wf(center, h, T, a, a_y, n=8):
    y, w, phi, dphi = hat_nodes(center, h, n)
    TT = np.full_like(y, T)
    integrand = c_T(y, TT) * phi + c_y(y, TT) * (a_y(y, TT) * phi + a(y, TT) * dphi + a(y, TT) * phi)
    return np.sum(w * integrand)


def r_strong_tested(center, h, T, a, n=8):
    y, w, phi, _ = hat_nodes(center, h, n)
    TT = np.full_like(y, T)
    residual = c_T(y, TT) - a(y, TT) * (c_yy(y, TT) - c_y(y, TT))
    return np.sum(w * residual * phi)


def payoff_integral(center, h, n=8):
    # Split at y = 0 (kink of the payoff) as well as the hat peak.
    x, w = np.polynomial.legendre.leggauss(n)
    breaks = sorted({center - h, center, center + h} | ({0.0} if center - h < 0 < center + h else set()))
    total = 0.0
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        y = (lo + hi) / 2 + x * (hi - lo) / 2
        total += np.sum(w * (hi - lo) / 2 * (1 - np.abs(y - center) / h) * np.maximum(1 - np.exp(y), 0))
    return total


def r_stwf(center, h, Ta, Tb, a, a_y, n=8):
    y, wy, phi, dphi = hat_nodes(center, h, n)
    xt, wt = np.polynomial.legendre.leggauss(n)
    if Ta == 0.0:
        s = np.sqrt(Tb) * (xt + 1) / 2          # T = s^2 clusters nodes near zero
        T_nodes, wT = s**2, wt * np.sqrt(Tb) / 2 * 2 * s
        end_a = payoff_integral(center, h, n)
    else:
        T_nodes, wT = (Ta + Tb) / 2 + xt * (Tb - Ta) / 2, wt * (Tb - Ta) / 2
        end_a = np.sum(wy * phi * surface_a_price(y, np.full_like(y, Ta)))
    end_b = np.sum(wy * phi * surface_a_price(y, np.full_like(y, Tb)))
    double = 0.0
    for T, wTk in zip(T_nodes, wT):
        TT = np.full_like(y, T)
        double += wTk * np.sum(wy * c_y(y, TT) * (a_y(y, TT) * phi + a(y, TT) * dphi + a(y, TT) * phi))
    return (end_b - end_a + double) / (Tb - Ta)


def band_centres(T, M=20):
    lo, hi = 0.2 * np.sqrt(T) * -2.5, 0.2 * np.sqrt(T) * 1.5
    spacing = (hi - lo) / (M + 2)
    h = 1.5 * spacing
    return lo + h + spacing * np.arange(M), h


a_true, a_y_true = make_a(surface_a_sigma)
a_bump, a_y_bump = make_a(surface_a_sigma, 1.05)
for T in (1 / 12, 0.5, 2.0):
    centres, h = band_centres(T)
    true = max(abs(r_wf(m, h, T, a_true, a_y_true)) for m in centres)
    bump = max(abs(r_wf(m, h, T, a_bump, a_y_bump)) for m in centres)
    print(f"WF   T={T:.3f}: truth max|R| = {true:.1e}, sigma x1.05 max|R| = {bump:.1e}")

maturities = [0, 1 / 12, 2 / 12, 3 / 12, 6 / 12, 9 / 12, 1, 1.5, 2]
for Ta, Tb in zip(maturities[:-1], maturities[1:]):
    centres, h = band_centres(Ta if Ta > 0 else Tb)
    true = max(abs(r_stwf(m, h, Ta, Tb, a_true, a_y_true)) for m in centres)
    bump = max(abs(r_stwf(m, h, Ta, Tb, a_bump, a_y_bump)) for m in centres)
    print(f"STWF [{Ta:.3f},{Tb:.3f}]: truth {true:.1e}, bumped {bump:.1e}")

# Equivalence: a sigma that does NOT solve the PDE with this c (Surface B's sigma), so residuals are O(1e-2).
a_wrong, a_y_wrong = make_a(surface_b_sigma)
centres, h = band_centres(0.5)
diffs = [abs(r_wf(m, h, 0.5, a_wrong, a_y_wrong) - r_strong_tested(m, h, 0.5, a_wrong)) for m in centres]
sizes = [abs(r_strong_tested(m, h, 0.5, a_wrong)) for m in centres]
print(f"Equivalence (T=0.5): max |R_WF - int R_strong phi| = {max(diffs):.1e}, residual size up to {max(sizes):.1e}")
for n in (4, 8, 16):
    print(f"quadrature n={n}: truth max|R_WF| at T=1/12 = "
          f"{max(abs(r_wf(m, band_centres(1/12)[1], 1/12, a_true, a_y_true, n)) for m in band_centres(1/12)[0]):.1e}")


# First window [0, T1]: convergence with and without a y-split at the payoff kink.


def split_nodes(center, h, n, split_zero):
    x, w = np.polynomial.legendre.leggauss(n)
    breaks = {center - h, center, center + h}
    if split_zero and center - h < 0 < center + h:
        breaks.add(0.0)
    breaks = sorted(breaks)
    ys, ws = [], []
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        ys.append((lo + hi) / 2 + x * (hi - lo) / 2); ws.append(w * (hi - lo) / 2)
    y, wy = np.concatenate(ys), np.concatenate(ws)
    return y, wy, 1 - np.abs(y - center) / h, np.where(y < center, 1 / h, -1 / h)

def first_window(center, h, Tb, a, a_y, ny, nt, split_zero):
    y, wy, phi, dphi = split_nodes(center, h, ny, split_zero)
    xt, wt = np.polynomial.legendre.leggauss(nt)
    s = np.sqrt(Tb) * (xt + 1) / 2
    T_nodes, wT = s**2, wt * np.sqrt(Tb) / 2 * 2 * s
    double = sum(wTk * np.sum(wy * c_y(y, np.full_like(y, T)) * (a_y(y, np.full_like(y, T)) * phi + a(y, np.full_like(y, T)) * (dphi + phi)))
                 for T, wTk in zip(T_nodes, wT))
    end_b = np.sum(wy * phi * surface_a_price(y, np.full_like(y, Tb)))
    return (end_b - payoff_integral(center, h, 16) + double) / Tb

a, a_y = make_a(surface_a_sigma)
centres, h = band_centres(1 / 12)
for split in (False, True):
    for ny, nt in ((8, 8), (16, 16), (32, 32)):
        r = max(abs(first_window(m, h, 1 / 12, a, a_y, ny, nt, split)) for m in centres)
        print(f"split at y=0: {split!s:5}  ny={ny:2} nt={nt:2}: truth max|R| = {r:.1e}")
