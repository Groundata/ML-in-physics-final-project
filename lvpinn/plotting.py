"""All figures: the data, the results of R0 and the PINNs, the error by maturity and the runtime."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .data_generation import MATURITIES, SPLIT_CODES, Z_GRID, Z_SCALE_VOL  # noqa: E402
from .surfaces import SIGMA_FUNCTIONS  # noqa: E402

# colours used in every figure
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
SERIES_CLEAN = "#257de0"
SERIES_NOISY = "#f47230"
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

# common figure style: light grid, no top and right spines
plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT_PRIMARY,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "figure.facecolor": SURFACE,
    "savefig.dpi": 200,
})


def maturity_label(T: float) -> str:
    """A maturity in years as a short label, e.g. "T = 3m" or "T = 1y"."""
    months = T * 12
    return f"T = {months:g}m" if months < 12 else f"T = {T:g}y"


def plot_f1(datasets: dict[str, dict], path: Path) -> None:
    """Heatmaps of the true sigma(y, T) with the quote locations of the full grid."""
    # true sigma of each surface on a fine grid, with a common colour scale
    y_axis = np.linspace(-1.0, 0.6, 321)
    T_axis = np.linspace(0.005, 2.0, 400)
    YY, TT = np.meshgrid(y_axis, T_axis)
    surfaces = {name: 100.0 * SIGMA_FUNCTIONS[name](YY, TT) for name in datasets}
    vmin = min(s.min() for s in surfaces.values())
    vmax = max(s.max() for s in surfaces.values())

    # one heatmap per surface with the quotes on top
    fig, axes = plt.subplots(1, len(datasets), figsize=(10, 4.6), sharey=True, constrained_layout=True)
    titles = {"A": "Surface A: lognormal mixture", "B": "Surface B: parametric equity skew"}
    for ax, (name, data) in zip(axes, datasets.items()):
        ax.grid(False)
        mesh = ax.pcolormesh(YY, TT, surfaces[name], cmap=SEQUENTIAL_BLUE, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        contours = ax.contour(YY, TT, surfaces[name], levels=np.arange(18, 48, 4), colors=SURFACE, linewidths=0.6, alpha=0.8)
        ax.clabel(contours, fmt="%d", fontsize=7, colors=SURFACE)
        band_T = np.linspace(0, 2, 200)
        for z_edge in (Z_GRID[0], Z_GRID[-1]):
            ax.plot(Z_SCALE_VOL * np.sqrt(band_T) * z_edge, band_T, color=TEXT_PRIMARY, lw=0.8, ls="--")
        pool = data["split"] <= SPLIT_CODES["val"]
        ax.scatter(data["y"][pool], data["T"][pool], s=14, c=TEXT_PRIMARY, edgecolors=SURFACE, linewidths=0.8, zorder=3)
        ax.scatter(data["y"][~pool], data["T"][~pool], s=14, facecolors=SURFACE, edgecolors=TEXT_PRIMARY, linewidths=0.9, zorder=3)
        ax.set_title(titles[name], color=TEXT_PRIMARY, loc="left")
        ax.set_xlabel("log-forward-moneyness y = ln(K/F)")
        ax.set_xlim(y_axis[0], y_axis[-1])
        ax.set_ylim(0, 2.08)
    axes[0].set_ylabel("maturity T (years)")
    colorbar = fig.colorbar(mesh, ax=axes, shrink=0.9, pad=0.01)
    colorbar.set_label("true local vol σ (vol points)")
    handles = [
        Line2D([], [], marker="o", ls="", color=TEXT_PRIMARY, markeredgecolor=SURFACE, label="train/val quote"),
        Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=TEXT_PRIMARY, label="test quote"),
        Line2D([], [], color=TEXT_PRIMARY, ls="--", lw=0.8, label="quoted band z ∈ [−2.5, 1.5]"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def plot_f2(clean: dict, noisy: dict, surface: str, eta: float, path: Path) -> None:
    """Small multiples, one per maturity: clean implied vol vs the eta-noisy quotes with +-h bars."""
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True, sharey=True, constrained_layout=True)
    for k, ax in enumerate(axes.ravel()):
        # the clean smile of this maturity as a line
        on_slice = clean["mat_idx"] == k
        order = np.argsort(clean["z"][on_slice])
        z_clean = clean["z"][on_slice][order]
        ax.plot(z_clean, 100 * clean["iv_clean"][on_slice][order], color=SERIES_CLEAN, lw=2, label="clean")
        # the noisy quotes with their half-spread bars; test quotes are drawn hollow
        on_slice_noisy = noisy["mat_idx"] == k
        iv_obs = 100 * noisy["iv_obs"][on_slice_noisy]
        half_spread_volpts = 100 * noisy["half_spread_c"][on_slice_noisy] / noisy["vega_c"][on_slice_noisy]
        is_test = noisy["split"][on_slice_noisy] >= SPLIT_CODES["test_strike"]
        z_noisy = noisy["z"][on_slice_noisy]
        ax.errorbar(z_noisy, iv_obs, yerr=half_spread_volpts, fmt="none", ecolor=SERIES_NOISY, elinewidth=0.9, alpha=0.6)
        ax.scatter(z_noisy[~is_test], iv_obs[~is_test], s=22, color=SERIES_NOISY, edgecolors=SURFACE, linewidths=1.0, zorder=3)
        ax.scatter(z_noisy[is_test], iv_obs[is_test], s=22, facecolors=SURFACE, edgecolors=SERIES_NOISY, linewidths=1.2, zorder=3)
        ax.set_title(maturity_label(MATURITIES[k]) + ("  (held-out maturity)" if k == 4 else ""), loc="left", color=TEXT_PRIMARY, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("standardised moneyness z = y / (0.2√T)")
    for ax in axes[:, 0]:
        ax.set_ylabel("implied vol (vol points)")
    handles = [
        Line2D([], [], color=SERIES_CLEAN, lw=2, label="clean implied vol"),
        Line2D([], [], marker="o", ls="", color=SERIES_NOISY, markeredgecolor=SURFACE, label=f"quote, η = {eta:g} (train/val), ± half-spread"),
        Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=SERIES_NOISY, label=f"quote, η = {eta:g} (test)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(f"Surface {surface}: implied-vol smiles, clean vs noisy (seed 0)", color=TEXT_PRIMARY, x=0.01, ha="left")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- results figures
METHOD_COLORS = {"Strong": "#257de0", "R0": "#f47230", "Strong, λ_s = 1e-5": "#00b894", "WF": "#0aac23", "STWF": "#e24d8b"}
# The four colours are hard to tell apart for some colour-blind readers, so
# every method also has its own line style and marker
METHOD_STYLES = {"R0": ("--", "s"), "Strong": ("-", "o"), "WF": ("-.", "^"), "STWF": (":", "D"),
                 "Strong, λ_s = 1e-5": ("-", "v")}
METHOD_ORDER = ("R0", "Strong", "WF", "STWF")
DIVERGING_ERROR = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#a51f20"]
)
ERROR_LIMIT_VOLPTS = 10.0


def _omega_boundary(ax, z_range: tuple[float, float], T_range: tuple[float, float]) -> None:
    """Draw the dashed outline of the evaluation region."""
    T_line = np.linspace(T_range[0], T_range[1], 100)
    for z_edge in z_range:
        ax.plot(Z_SCALE_VOL * np.sqrt(T_line) * z_edge, T_line, color=TEXT_PRIMARY, lw=0.8, ls="--")
    for T_edge in T_range:
        ax.plot(Z_SCALE_VOL * np.sqrt(T_edge) * np.array(z_range), [T_edge, T_edge], color=TEXT_PRIMARY, lw=0.8, ls="--")


def plot_f3(panels: dict[str, dict], path: Path) -> None:
    """Rows = surfaces. Columns: true sigma, then each method's sigma error, all for one seed.

    Each panel dict holds YY, TT (grid incl. the outer band), truth, sigmas={method: sigma array},
    data (for the quote overlay), z_range, T_range and seed.
    """
    # one row per surface: the truth, then one error map per method
    n_methods = len(next(iter(panels.values()))["sigmas"])
    fig, axes = plt.subplots(len(panels), 1 + n_methods, figsize=(3.0 * (1 + n_methods), 3.2 * len(panels)), sharey=True,
                             constrained_layout=True)
    axes = np.atleast_2d(axes)
    vmin = min(100 * p["truth"].min() for p in panels.values())
    vmax = max(100 * p["truth"].max() for p in panels.values())
    for row, (surface, p) in enumerate(panels.items()):
        # the fields to plot in this row, in vol points
        fields = [(100 * p["truth"], "true σ")]
        fields += [(100 * (sigma - p["truth"]), f"{name} error") for name, sigma in p["sigmas"].items()]
        for col, (field, title) in enumerate(fields):
            ax = axes[row, col]
            ax.grid(False)
            # the truth uses the blue scale, the errors the blue-red scale clipped at ±10 vp
            if col == 0:
                mesh_level = ax.pcolormesh(p["YY"], p["TT"], field, cmap=SEQUENTIAL_BLUE, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
            else:
                mesh_error = ax.pcolormesh(p["YY"], p["TT"], field, cmap=DIVERGING_ERROR, vmin=-ERROR_LIMIT_VOLPTS,
                                           vmax=ERROR_LIMIT_VOLPTS, shading="auto", rasterized=True)
            # outline of the evaluation region and the training quotes
            _omega_boundary(ax, p["z_range"], p["T_range"])
            pool = p["data"]["split"] <= SPLIT_CODES["val"]
            ax.scatter(p["data"]["y"][pool], p["data"]["T"][pool], s=5, c=TEXT_PRIMARY, edgecolors=SURFACE, linewidths=0.4, zorder=3)
            ax.set_title(f"{surface}, seed {p['seed']}: {title}", loc="left", color=TEXT_PRIMARY, fontsize=9)
            if row == len(panels) - 1:
                ax.set_xlabel("y = ln(K/F)")
        axes[row, 0].set_ylabel("maturity T (years)")
    # one colour bar for the truth and one for the errors
    fig.colorbar(mesh_level, ax=axes[:, :1], shrink=0.85, pad=0.01).set_label("local vol (vol points)")
    fig.colorbar(mesh_error, ax=axes[:, 1:], shrink=0.85, pad=0.01, extend="both").set_label(
        f"error (vol points), clipped at ±{ERROR_LIMIT_VOLPTS:g}")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_f4(slices: dict[str, dict], maturities: tuple[float, ...], path: Path) -> None:
    """sigma(z) at fixed T: truth, and R0 / Strong as seed mean with a min–max band.

    slices[surface] = dict(z=array, truth={T: array}, methods={name: {T: array (n_seeds, n_z)}}).
    """
    # one row per surface, one column per maturity
    fig, axes = plt.subplots(len(slices), len(maturities), figsize=(11, 3.1 * len(slices)), sharex=True,
                             constrained_layout=True)
    axes = np.atleast_2d(axes)
    for row, (surface, s) in enumerate(slices.items()):
        for col, T in enumerate(maturities):
            ax = axes[row, col]
            # the truth in black, then each method's mean over seeds with a min–max band
            truth = 100 * s["truth"][T]
            ax.plot(s["z"], truth, color=TEXT_PRIMARY, lw=2, label="true σ")
            for name, by_T in s["methods"].items():
                values = 100 * by_T[T]
                band_alpha = 0.18 if len(s["methods"]) <= 2 else 0.10
                ax.fill_between(s["z"], values.min(axis=0), values.max(axis=0), color=METHOD_COLORS[name], alpha=band_alpha, lw=0)
                ax.plot(s["z"], values.mean(axis=0), color=METHOD_COLORS[name], lw=2, ls=METHOD_STYLES[name][0],
                        label=f"{name} (mean, min–max band)")
            ax.set_ylim(truth.min() - 8, truth.max() + 8)
            ax.set_title(f"Surface {surface}, {maturity_label(T)}", loc="left", color=TEXT_PRIMARY, fontsize=9)
            if row == len(slices) - 1:
                ax.set_xlabel("standardised moneyness z")
        axes[row, 0].set_ylabel("local vol (vol points)")
    # one legend below the panels
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 5), frameon=False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _mean_sd_line(ax, x: np.ndarray, mean: np.ndarray, sd: np.ndarray, color: str, label: str, ls: str = "-",
                  marker: str = "o", band_alpha: float = 0.12) -> None:
    """Mean line with a ±1 s.d. band."""
    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=band_alpha, lw=0)
    ax.plot(x, mean, color=color, lw=2, ls=ls, marker=marker, ms=6, markeredgecolor=SURFACE, label=label)


def _mean_sd_dodged(ax, x: np.ndarray, mean: np.ndarray, sd: np.ndarray, name: str, offset: float) -> None:
    """Mean with ±1 s.d. error bars, shifted sideways per method: with four methods, filled bands overlap into mud."""
    ls, marker = METHOD_STYLES[name]
    ax.errorbar(np.asarray(x, float) + offset, mean, yerr=sd, color=METHOD_COLORS[name], lw=1.8, ls=ls, marker=marker, ms=6,
                markeredgecolor=SURFACE, capsize=3, elinewidth=1, label=name)


def plot_f5(noise: dict[str, dict], path: Path) -> None:
    """noise[method] = dict(eta, sigma_mean, sigma_sd, reprice_mean, reprice_sd)."""
    # left: sigma error, right: repricing error, both against the noise level
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for index, (name, d) in enumerate(noise.items()):
        offset = 0.012 * (index - (len(noise) - 1) / 2)
        _mean_sd_dodged(axes[0], d["eta"], d["sigma_mean"], d["sigma_sd"], name, offset)
        _mean_sd_dodged(axes[1], d["eta"], d["reprice_mean"], d["reprice_sd"], name, offset)
    axes[0].set_title("σ error on Ω_eval", loc="left", color=TEXT_PRIMARY)
    axes[0].set_ylabel("σ-RMSE (vol points)")
    axes[1].set_title("solver repricing, held-out strikes", loc="left", color=TEXT_PRIMARY)
    axes[1].set_ylabel("IV-RMSE vs clean quotes (vol points)")
    for ax in axes:
        ax.set_xlabel("noise level η (vol points)")
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, handlelength=3.5)
    fig.suptitle("Surface A, full grid: mean ± 1 s.d. over 5 seeds", x=0.01, ha="left", color=TEXT_PRIMARY)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_f6(sparsity: dict[tuple[str, int], dict], path: Path) -> None:
    """sparsity[(method, n_mats)] = dict(n_train, sigma_mean, sigma_sd); one panel per number of maturities."""
    mats = sorted({n_mats for _, n_mats in sparsity}, reverse=True)
    fig, axes = plt.subplots(1, len(mats), figsize=(5.2 * len(mats), 3.8), sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, n_mats in zip(axes, mats):
        names = [name for name, panel_mats in sparsity if panel_mats == n_mats]
        for index, name in enumerate(names):
            d = sparsity[(name, n_mats)]
            _mean_sd_dodged(ax, d["n_train"], d["sigma_mean"], d["sigma_sd"], name, 0.9 * (index - (len(names) - 1) / 2))
        ax.set_xlabel("number of training quotes")
        ax.set_title(f"{n_mats} maturities", loc="left", color=TEXT_PRIMARY)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("σ-RMSE (vol points)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, handlelength=3.5)
    fig.suptitle("Surface A, η = 0.5: mean ± 1 s.d. over 3 seeds", x=0.01, ha="left", color=TEXT_PRIMARY)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_f7(history: list[dict], path: Path, title: str) -> None:
    """Training curves against cumulative iteration, stage switches marked."""
    x, offset, boundaries, last_stage = [], 0, [], None
    for entry in history:
        if entry["stage"] != last_stage:
            if last_stage is not None:
                offset = x[-1] + 1
                boundaries.append((offset, entry["stage"]))
            else:
                boundaries.append((0, entry["stage"]))
            last_stage = entry["stage"]
        x.append(offset + entry["step"])
    x = np.array(x)

    def series(key: str, transform=np.sqrt) -> np.ndarray:
        return np.array([transform(e[key]) if key in e else np.nan for e in history])

    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, constrained_layout=True)
    axes[0].plot(x, series("data"), color=METHOD_COLORS["Strong"], lw=1.5, label="train IV-RMSE (√ data term)")
    axes[0].plot(x, series("val_iv_rmse", lambda v: v), color=METHOD_COLORS["R0"], lw=1.5, label="validation IV-RMSE")
    axes[0].set_ylabel("vol points")
    axes[1].plot(x, series("pde"), color=METHOD_COLORS["Strong"], lw=1.5, label="√ PDE term")
    axes[1].plot(x, series("arb"), color=METHOD_COLORS["Strong, λ_s = 1e-5"], lw=1.5, label="√ arbitrage term")
    axes[1].set_ylabel("vol points")
    axes[2].plot(x, series("sigma_rmse", lambda v: v), color=TEXT_PRIMARY, lw=1.5,
                 label="true σ-RMSE (diagnostic; R0 in stage 1, Strong after)")
    axes[2].set_ylabel("vol points")
    axes[2].set_xlabel("cumulative iteration (Adam steps; L-BFGS iterations)")
    for ax in axes:
        ax.set_yscale("log")
        for position, stage in boundaries[1:]:
            ax.axvline(position, color=TEXT_SECONDARY, lw=0.8, ls=":")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    readable = {"stage1": "Adam 1 (price net)", "lbfgs_stage1": "L-BFGS 1", "stage2": "Adam 2 (joint)", "lbfgs": "L-BFGS 2"}
    # The L-BFGS stages are short, so labels at neighbouring boundaries are staggered vertically to avoid overlap.
    for index, (position, stage) in enumerate(boundaries):
        axes[0].annotate(readable.get(stage, stage), (position, 1.0 + 0.07 * (index % 2)), xycoords=("data", "axes fraction"),
                         fontsize=7, color=TEXT_SECONDARY, va="bottom", ha="left" if index < len(boundaries) - 1 else "right")
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_PRIMARY)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- weak-form figures
FIRST_QUOTE_MATURITY = 1.0 / 12.0


def plot_f8(profiles: dict[str, dict[str, dict]], path: Path) -> None:
    """sigma-RMSE over the quoted z-band against maturity, mean ± 1 s.d. over seeds.

    profiles[panel title][method] = dict(T, mean, sd). The strip below the first quote is shaded: it
    lies outside Omega_eval and no quote identifies sigma there.
    """
    # one panel per setting
    fig, axes = plt.subplots(1, len(profiles), figsize=(4.4 * len(profiles), 3.7), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (title, methods) in zip(axes, profiles.items()):
        # shade the strip below the first quoted maturity
        ax.axvspan(1.0 / 52.0, FIRST_QUOTE_MATURITY, color=GRID, alpha=0.6, lw=0)
        ax.text(0.03, 0.97, "below first quote\n(outside Ω_eval)", transform=ax.transAxes, fontsize=7,
                color=TEXT_SECONDARY, va="top")
        # mean over seeds with a ±1 s.d. band, per method
        for name, d in methods.items():
            ls, _ = METHOD_STYLES[name]
            ax.fill_between(d["T"], d["mean"] - d["sd"], d["mean"] + d["sd"], color=METHOD_COLORS[name], alpha=0.10, lw=0)
            ax.plot(d["T"], d["mean"], color=METHOD_COLORS[name], lw=2, ls=ls, label=name)
        # log axis in T with readable tick labels
        ax.set_xscale("log")
        ax.set_xticks([1 / 52, 1 / 12, 0.25, 1, 2], ["1w", "1m", "3m", "1y", "2y"])
        ax.set_xlabel("maturity T (log scale)")
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=10)
    axes[0].set_ylabel("σ-RMSE over the quoted band (vol points)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, handlelength=3.5)
    fig.suptitle("σ error against maturity: mean ± 1 s.d. over 5 seeds", x=0.01, ha="left", color=TEXT_PRIMARY)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_f9(runtime: dict[str, dict], path: Path) -> None:
    """Training wall time per run, split into stage 1 (shared by every method) and the method's own stages.

    runtime[method] = dict(stage1_mean, later_mean, total_mean, total_sd, n), in seconds.
    """
    # one horizontal bar per method: stage 1 in grey, the method's own stages in its colour
    names = [name for name in METHOD_ORDER if name in runtime]
    fig, ax = plt.subplots(figsize=(7.5, 0.7 * len(names) + 1.4), constrained_layout=True)
    positions = np.arange(len(names))[::-1]
    for position, name in zip(positions, names):
        r = runtime[name]
        stage1, later = r["stage1_mean"] / 60, r["later_mean"] / 60
        ax.barh(position, stage1, height=0.55, color=TEXT_SECONDARY, alpha=0.45, edgecolor=SURFACE, linewidth=2)
        ax.barh(position, later, left=stage1, height=0.55, color=METHOD_COLORS[name], edgecolor=SURFACE, linewidth=2)
        # error bar and label for the total time
        ax.errorbar(r["total_mean"] / 60, position, xerr=r["total_sd"] / 60, color=TEXT_PRIMARY, lw=1, capsize=3)
        ax.text(r["total_mean"] / 60 + r["total_sd"] / 60 + 0.4, position, f"{r['total_mean'] / 60:.1f} min",
                va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_yticks(positions, names)
    ax.set_xlabel("wall time per run (minutes; 4 runs in parallel × 3 threads)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(right=max(runtime[name]["total_mean"] + runtime[name]["total_sd"] for name in names) / 60 * 1.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TEXT_SECONDARY, alpha=0.45),
               plt.Rectangle((0, 0), 1, 1, color=TEXT_PRIMARY)]
    fig.legend(handles, ["stage 1: price net alone (identical for every method)", "stages 2 + 3: method-specific (colour = method)"],
               frameon=False, fontsize=8, loc="outside lower center", ncol=2)
    n_runs = runtime[names[0]]["n"]
    ax.set_title(f"Training time per run: mean over {n_runs} data sets, bar = ±1 s.d. of the total", loc="left",
                 color=TEXT_PRIMARY, fontsize=10)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
