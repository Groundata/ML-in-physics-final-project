"""Crank–Nicolson solver for the normalised Dupire equation

    c_T = a(y, T) (c_yy - c_y),   a = sigma^2 / 2,   c(y, 0) = (1 - e^y)^+,

on a uniform y-grid with Dirichlet boundaries c(y_min) = 1 - e^{y_min}, c(y_max) = 0.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded

SigmaFunction = Callable[[np.ndarray, float], np.ndarray]


class DupireCNSolver:
    """Finite-difference solver on a uniform y-grid; used to price Surface B and to reprice a learned sigma."""
    def __init__(self, y_min: float = -3.0, y_max: float = 3.0, n_y: int = 601) -> None:
        # the grid and the boundary values
        self.y = np.linspace(y_min, y_max, n_y)
        self.dy = self.y[1] - self.y[0]
        self.left_value = 1.0 - np.exp(y_min)
        self.right_value = 0.0
        # Stencil weights of (D2 - D1) before multiplying by a(y, T)
        inv_h2, inv_2h = 1.0 / self.dy**2, 1.0 / (2.0 * self.dy)
        self.w_lower = inv_h2 + inv_2h
        self.w_diag = -2.0 * inv_h2
        self.w_upper = inv_h2 - inv_2h

    def _operator_bands(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lower/diag/upper of L = a (D2 - D1), zero on the two boundary rows."""
        lower = a * self.w_lower
        diag = a * self.w_diag
        upper = a * self.w_upper
        for band in (lower, diag, upper):
            band[0] = band[-1] = 0.0
        return lower, diag, upper

    def _step(self, c: np.ndarray, a_explicit: np.ndarray | None, a_implicit: np.ndarray, dt: float, theta: float) -> np.ndarray:
        """One theta-step: theta = 0.5 is Crank–Nicolson, theta = 1 is implicit Euler."""
        # left-hand side: the tridiagonal matrix I - theta dt L
        n = c.size
        lo_i, di_i, up_i = self._operator_bands(a_implicit)
        banded = np.zeros((3, n))
        banded[0, 1:] = -theta * dt * up_i[:-1]
        banded[1, :] = 1.0 - theta * dt * di_i
        banded[2, :-1] = -theta * dt * lo_i[1:]

        # right-hand side: c + (1 - theta) dt L c, then the boundary values
        rhs = c.copy()
        if theta < 1.0:
            lo_e, di_e, up_e = self._operator_bands(a_explicit)
            explicit = di_e * c
            explicit[1:-1] += lo_e[1:-1] * c[:-2] + up_e[1:-1] * c[2:]
            rhs += (1.0 - theta) * dt * explicit
        rhs[0], rhs[-1] = self.left_value, self.right_value
        return solve_banded((1, 1), banded, rhs)

    def solve(
        self,
        sigma_fn: SigmaFunction,
        T_out: Sequence[float],
        dT: float = 1.0 / 500.0,
        n_rannacher: int = 4,
        T_start: float = 0.0,
        c_start: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return c on self.y at each maturity in T_out (sorted ascending), shape (len(T_out), n_y).

        By default the march starts from the payoff at T=0. Passing (T_start, c_start) starts
        from a given smooth price instead; this is only used to test the solver on Surface A,
        whose local vol is singular as T -> 0.
        """
        T_out = np.asarray(T_out, float)
        if np.any(np.diff(T_out) <= 0) or T_out[0] <= T_start:
            raise ValueError("T_out must be strictly increasing and after T_start")

        # a = sigma^2 / 2 on the grid, and the starting price (the payoff unless c_start is given)
        a_of = lambda T: 0.5 * np.asarray(sigma_fn(self.y, T), float) ** 2  # noqa: E731
        if c_start is None:
            c = np.maximum(1.0 - np.exp(self.y), 0.0)
        else:
            c = np.asarray(c_start, float).copy()
            c[0], c[-1] = self.left_value, self.right_value
        results = np.empty((T_out.size, self.y.size))
        T_now = T_start

        for k, T_target in enumerate(T_out):
            # march from the previous maturity to this one in equal steps
            n_steps = max(int(np.ceil((T_target - T_now) / dT - 1e-12)), 1)
            dt = (T_target - T_now) / n_steps
            start_step = 0
            if k == 0 and n_rannacher > 0:
                # Rannacher start: implicit Euler half-steps damp the payoff kink that CN alone
                # would propagate as an undamped high-frequency oscillation.
                n_full_replaced = n_rannacher // 2
                if n_steps < n_full_replaced:
                    raise ValueError("first maturity too short for the Rannacher start")
                half_dt = dt / 2.0
                for _ in range(n_rannacher):
                    c = self._step(c, None, a_of(T_now + half_dt), half_dt, theta=1.0)
                    T_now += half_dt
                start_step = n_full_replaced
            # Crank–Nicolson steps with a evaluated at the middle of the step
            for _ in range(start_step, n_steps):
                a_mid = a_of(T_now + 0.5 * dt)
                c = self._step(c, a_mid, a_mid, dt, theta=0.5)
                T_now += dt
            T_now = T_target
            results[k] = c
        return results

    def evaluate(self, c_grid: np.ndarray, T_out: Sequence[float], y_query: np.ndarray, T_query: np.ndarray) -> np.ndarray:
        """Cubic-spline values of the solution at arbitrary y for maturities that are in T_out."""
        # for each maturity, spline the grid solution and evaluate it at the queries with that maturity
        T_out = np.asarray(T_out, float)
        y_query, T_query = np.broadcast_arrays(np.asarray(y_query, float), np.asarray(T_query, float))
        out = np.full(y_query.shape, np.nan)
        for k, T_value in enumerate(T_out):
            mask = np.isclose(T_query, T_value, rtol=0.0, atol=1e-12)
            if mask.any():
                out[mask] = CubicSpline(self.y, c_grid[k])(y_query[mask])
        if np.isnan(out).any():
            raise ValueError("some query maturities are not in T_out")
        return out


def price_quotes(
    sigma_fn: SigmaFunction,
    y_query: np.ndarray,
    T_query: np.ndarray,
    n_y: int = 601,
    dT: float = 1.0 / 500.0,
    y_min: float = -3.0,
    y_max: float = 3.0,
) -> np.ndarray:
    """Convenience wrapper: solve once up to the largest maturity and read off every quote."""
    solver = DupireCNSolver(y_min, y_max, n_y)
    T_out = np.unique(np.asarray(T_query, float))
    c_grid = solver.solve(sigma_fn, T_out, dT=dT)
    return solver.evaluate(c_grid, T_out, y_query, T_query)
