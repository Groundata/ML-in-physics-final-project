"""The tables and the data behind the figures, computed from results/results.csv."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, t as student_t, ttest_rel, wilcoxon

from .data_generation import dataset_name, load_dataset
from .evaluation import r0_net_sigma, vol_net_sigma
from .experiments import load_models, load_phase5_models, phase5_run_name
from .surfaces import SIGMA_FUNCTIONS
from .training import evaluation_grid, prepare_data

# the main setting, and the label of the smoothness-prior variant
MAIN = dict(eta=0.5, n_strikes=21, n_mats=8)
ABLATION_LABEL = "Strong, λ_s = 1e-5"


def to_markdown(frame: pd.DataFrame) -> str:
    """Minimal GitHub-markdown table (avoids a tabulate dependency)."""
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def select(frame: pd.DataFrame, **conditions) -> pd.DataFrame:
    """Rows of frame where every given column equals the given value."""
    mask = np.ones(len(frame), dtype=bool)
    for key, value in conditions.items():
        mask &= np.isclose(frame[key], value) if isinstance(value, float) else (frame[key] == value).to_numpy()
    return frame[mask]


def method_label(row: pd.Series) -> str:
    """Method name for the tables; the smoothness-prior variant gets its own label."""
    return ABLATION_LABEL if row["variant"] == "ls1e-05" else row["method"]


METHODS = ("R0", "Strong", "WF", "STWF")
PINN_METHODS = ("Strong", "WF", "STWF")

# columns of T1: results column -> (title, scale factor, digits)
T1_COLUMNS = {
    "sigma_rmse": ("σ-RMSE (vp)", 1.0, 2),
    "sigma_max": ("σ max error (vp)", 1.0, 1),
    "reprice_test_strike_clean": ("repricing, held-out strikes (vp)", 1.0, 3),
    "reprice_test_maturity_clean": ("repricing, held-out maturity (vp)", 1.0, 3),
    "smoothness_ratio": ("smoothness / true", 1.0, 2),
    "arbitrage_fraction": ("arbitrage violations (%)", 100.0, 2),
    "total_seconds": ("training time, all stages (s)", 1.0, 0),
}


def t1_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Main setting (eta = 0.5, 21 x 8): mean ± s.d. over seeds per surface and method."""
    # take the main runs and add the smoothness ratio
    main = select(frame, **MAIN).copy()
    main["smoothness_ratio"] = main["smoothness"] / main["smoothness_true"]
    main["label"] = main.apply(method_label, axis=1)
    rows = []
    # one row per (surface, method): mean ± s.d. over the seeds
    for (surface, label), group in main.groupby(["surface", "label"], sort=True):
        row = {"surface": surface, "method": label, "seeds": len(group)}
        for key, (title, scale, digits) in T1_COLUMNS.items():
            if key not in group:  # total_seconds exists only after scripts/phase6_postprocess.py
                key, title = "train_seconds", "training time (s)"
            values = scale * group[key].to_numpy()
            row[title] = f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"
        rows.append(row)
    # sort the methods in a fixed order
    order = {"R0": 0, "Strong": 1, "WF": 2, "STWF": 3, ABLATION_LABEL: 4}
    return pd.DataFrame(rows).sort_values(["surface", "method"], key=lambda c: c.map(order) if c.name == "method" else c)


def _paired(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> dict:
    """Paired differences a - b over seeds: mean, s.d., number of wins and the paired t-test p-value."""
    merged = a[["seed", metric]].merge(b[["seed", metric]], on="seed", suffixes=("_a", "_b"))
    diff = (merged[f"{metric}_a"] - merged[f"{metric}_b"]).to_numpy()
    p_value = float(ttest_rel(merged[f"{metric}_a"], merged[f"{metric}_b"]).pvalue) if len(diff) > 1 else np.nan
    return dict(n=len(diff), mean_diff=diff.mean(), sd_diff=diff.std(ddof=1) if len(diff) > 1 else np.nan,
                wins=int((diff < 0).sum()), p=p_value)


def t2_paired(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-seed paired differences (first minus second; negative = first is better), paired t-test."""
    rows = []
    # build the list of comparisons: (setting, name, metric, first rows, second rows)
    default = frame[frame["variant"] == "default"]
    comparisons = []
    for surface in ("A", "B"):
        for metric in ("sigma_rmse", "reprice_test_strike_clean", "reprice_test_maturity_clean"):
            comparisons.append((f"{surface}, η = 0.5", "Strong − R0", metric,
                                select(default, surface=surface, method="Strong", **MAIN),
                                select(default, surface=surface, method="R0", **MAIN)))
        comparisons.append((f"{surface}, η = 0.5", "λ_s = 1e-5 − λ_s = 0 (Strong)", "sigma_rmse",
                            select(frame, surface=surface, method="Strong", variant="ls1e-05", **MAIN),
                            select(default, surface=surface, method="Strong", **MAIN)))
    for eta in (0.0, 0.25, 1.0):
        comparisons.append((f"A, η = {eta:g}", "Strong − R0", "sigma_rmse",
                            select(default, surface="A", method="Strong", eta=eta, n_strikes=21, n_mats=8),
                            select(default, surface="A", method="R0", eta=eta, n_strikes=21, n_mats=8)))
    # run the paired test for each comparison
    for setting, comparison, metric, first, second in comparisons:
        stats = _paired(first, second, metric)
        rows.append({"data": setting, "comparison": comparison, "metric": metric, "seeds": stats["n"],
                     "mean diff (vp)": f"{stats['mean_diff']:+.3f}", "s.d. (vp)": f"{stats['sd_diff']:.3f}",
                     "first better in": f"{stats['wins']}/{stats['n']}", "paired t p": f"{stats['p']:.3g}"})
    return pd.DataFrame(rows)


def pooled_paired(frame: pd.DataFrame) -> pd.DataFrame:
    """Strong − R0 over every (data set, seed) pair of the default runs: 40 pairs from all sweeps.

    Exploratory, decided after seeing T2: the pairs are not independent (they share surfaces, and
    data sets with the same seed share noise draws up to scale), so the p-values overstate the evidence.
    """
    default = frame[frame["variant"] == "default"]
    keys = ["surface", "eta", "n_strikes", "n_mats", "seed"]
    rows = []
    for metric, label in (("sigma_rmse", "σ-RMSE on Ω_eval"), ("sigma_rmse_outer", "σ-RMSE, outer band"),
                          ("reprice_test_strike_clean", "repricing, held-out strikes"),
                          ("reprice_test_maturity_clean", "repricing, held-out maturity")):
        # one row per data set, one column per method; then the differences and the two tests
        table = default.pivot_table(index=keys, columns="method", values=metric)
        diff = (table["Strong"] - table["R0"]).to_numpy()
        wins = int((diff < 0).sum())
        rows.append({"metric": label, "pairs": len(diff), "median R0 (vp)": f"{table['R0'].median():.2f}",
                     "median Strong (vp)": f"{table['Strong'].median():.2f}", "median diff (vp)": f"{np.median(diff):+.2f}",
                     "Strong better in": f"{wins}/{len(diff)}", "Wilcoxon p": f"{wilcoxon(diff).pvalue:.2g}",
                     "sign test p": f"{binomtest(wins, len(diff)).pvalue:.2g}"})
    return pd.DataFrame(rows)


def price_sigma_tracking(frame: pd.DataFrame) -> pd.DataFrame:
    """Across seeds of one setting, does a lower held-out price error mean a lower sigma error?

    Ranks are taken within each (data setting, method), so differences between noise levels or grids do
    not create a correlation; the ranks are then pooled over all default settings (Spearman).
    """
    default = frame[frame["variant"] == "default"].copy()
    keys = ["surface", "eta", "n_strikes", "n_mats", "method"]
    rows = []
    for metric, label in (("reprice_test_strike_clean", "solver repricing vs clean quotes"),
                          ("reprice_test_strike_obs", "solver repricing vs noisy quotes"),
                          ("direct_test_strike_obs", "price net vs noisy quotes")):
        for method, group in default.groupby("method"):
            sigma_rank = group.groupby(keys)["sigma_rmse"].rank()
            price_rank = group.groupby(keys)[metric].rank()
            result = spearmanr(sigma_rank, price_rank)
            rows.append({"held-out strike error": label, "method": method, "runs": len(group),
                         "Spearman ρ with σ-RMSE": f"{result.statistic:+.2f}", "p": f"{result.pvalue:.2g}"})
    return pd.DataFrame(rows)


def validation_tracking(root: Path) -> pd.DataFrame:
    """Does validation IV-RMSE track the true sigma error during training? Per run and method (diagnostic)."""
    stages = {"R0": ("stage1", "lbfgs_stage1"), "Strong": ("stage2", "lbfgs")}
    rows = []
    for path in sorted((root / "results" / "phase3" / "runs").glob("*.json")):
        run = json.loads(path.read_text())
        job = run["job"]
        if job["variant"] != "default" or job["n_strikes"] != 21 or job["n_mats"] != 8:
            continue
        for method, names in stages.items():
            checkpoints = [c for c in run["history"] if c["stage"] in names and "sigma_rmse" in c]
            late = checkpoints[len(checkpoints) // 2:]
            best_val = min(checkpoints, key=lambda c: c["val_iv_rmse"])
            rows.append(dict(surface=job["surface"], eta=job["eta"], seed=job["seed"], method=method,
                             rho_late=spearmanr([c["val_iv_rmse"] for c in late], [c["sigma_rmse"] for c in late]).statistic,
                             sigma_at_best_val=best_val["sigma_rmse"], sigma_final=checkpoints[-1]["sigma_rmse"],
                             sigma_oracle=min(c["sigma_rmse"] for c in checkpoints)))
    return pd.DataFrame(rows)


def validation_tracking_summary(tracking: pd.DataFrame) -> pd.DataFrame:
    """Summary of validation_tracking per surface, noise level and method."""
    rows = []
    for (surface, eta, method), group in tracking.groupby(["surface", "eta", "method"]):
        rows.append({"surface": surface, "η": f"{eta:g}", "method": method, "seeds": len(group),
                     "median ρ (late half)": f"{np.nanmedian(group['rho_late']):+.2f}",
                     "σ at best val (vp)": f"{group['sigma_at_best_val'].mean():.2f}",
                     "σ final (vp)": f"{group['sigma_final'].mean():.2f}",
                     "σ oracle (vp)": f"{group['sigma_oracle'].mean():.2f}"})
    return pd.DataFrame(rows)


def _job(surface: str, seed: int, variant: str = "default", **setting) -> dict:
    """The job dict of a strong run in the main setting (or with the given changes)."""
    setting = {**MAIN, **setting}
    return dict(surface=surface, eta=setting["eta"], n_strikes=setting["n_strikes"], n_mats=setting["n_mats"],
                seed=seed, variant=variant)


def _weak_job(surface: str, seed: int, method: str, **setting) -> dict:
    """The job dict of a weak-form run in the notebook's sweep."""
    setting = {**MAIN, **setting}
    return dict(surface=surface, eta=setting["eta"], n_strikes=setting["n_strikes"], n_mats=setting["n_mats"], seed=seed,
                method=method, tag="sweep")


def method_sigma_functions(root: Path, surface: str, seed: int, methods: tuple[str, ...] = METHODS, **setting) -> dict:
    """sigma callables of each method for one data set: R0/Strong from models/phase3, WF/STWF from the sweep."""
    # R0 and Strong come from the strong run, WF and STWF from their own runs
    _, vol_net, stage1_net = load_models(root, _job(surface, seed, **setting))
    out = {}
    for method in methods:
        if method == "R0":
            out[method] = r0_net_sigma(stage1_net)
        elif method == "Strong":
            out[method] = vol_net_sigma(vol_net)
        else:
            path = root / "models" / "phase5" / f"{phase5_run_name(_weak_job(surface, seed, method, **setting))}.pt"
            if path.exists():
                out[method] = vol_net_sigma(load_phase5_models(path)[1])
    return out


def f3_panels(root: Path, frame: pd.DataFrame) -> dict:
    """Median seed by Strong's sigma-RMSE; every method is shown on that same seed (paired)."""
    panels = {}
    for surface in ("A", "B"):
        # pick the median seed
        strong = select(frame, surface=surface, method="Strong", variant="default", **MAIN).sort_values("sigma_rmse")
        seed = int(strong["seed"].iloc[len(strong) // 2])
        # evaluate the truth and every method on a grid slightly wider than the quotes
        data = load_dataset(root / "data" / f"{dataset_name(surface, MAIN['eta'], MAIN['n_strikes'], MAIN['n_mats'], seed)}.npz")
        prepared = prepare_data(data, 0.05)
        YY, TT, _ = evaluation_grid(prepared["z_range"], prepared["T_range"], n=100, z_pad=0.5)
        sigmas = {name: fn(YY, TT) for name, fn in method_sigma_functions(root, surface, seed).items()}
        panels[surface] = dict(YY=YY, TT=TT, truth=SIGMA_FUNCTIONS[surface](YY, TT), sigmas=sigmas, data=data,
                               z_range=prepared["z_range"], T_range=prepared["T_range"], seed=seed)
    return panels


def f4_slices(root: Path, maturities: tuple[float, ...], seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
              methods: tuple[str, ...] = METHODS) -> dict:
    """sigma along z at the given maturities, for every method and seed, plus the truth."""
    # collect sigma(z) for each method, maturity and seed
    z = np.linspace(-2.5, 1.5, 161)
    slices = {}
    for surface in ("A", "B"):
        values: dict[str, dict[float, list]] = {}
        for seed in seeds:
            for name, sigma_fn in method_sigma_functions(root, surface, seed, methods).items():
                for T in maturities:
                    y = 0.2 * np.sqrt(T) * z
                    values.setdefault(name, {T_: [] for T_ in maturities})[T].append(sigma_fn(y, np.full_like(y, T)))
        slices[surface] = dict(
            z=z, truth={T: SIGMA_FUNCTIONS[surface](0.2 * np.sqrt(T) * z, np.full_like(z, T)) for T in maturities},
            methods={name: {T: np.array(v) for T, v in by_T.items()} for name, by_T in values.items()
                     if all(len(v) == len(seeds) for v in by_T.values())})
    return slices


def f5_data(frame: pd.DataFrame, methods: tuple[str, ...] = METHODS) -> dict:
    """Mean and s.d. over seeds of the sigma error and the repricing error, at each noise level (Surface A)."""
    out = {}
    for method in methods:
        sub = select(frame, surface="A", method=method, variant="default", n_strikes=21, n_mats=8)
        if sub.empty:  # the weak forms ran at eta = 0 and 0.5 only, so their lines span just those two levels
            continue
        grouped = sub.groupby("eta")
        out[method] = dict(eta=np.array(sorted(sub["eta"].unique())),
                           sigma_mean=grouped["sigma_rmse"].mean().to_numpy(), sigma_sd=grouped["sigma_rmse"].std().to_numpy(),
                           reprice_mean=grouped["reprice_test_strike_clean"].mean().to_numpy(),
                           reprice_sd=grouped["reprice_test_strike_clean"].std().to_numpy())
    return out


def f6_data(frame: pd.DataFrame, methods: tuple[str, ...] = METHODS) -> dict:
    """Mean and s.d. of the sigma error against the number of training quotes (sparsity sweep)."""
    out = {}
    sub = select(frame, surface="A", variant="default", eta=0.5)
    sub = sub[sub["seed"].isin((0, 1, 2))]  # the sparsity sweep uses 3 seeds; keep the 21 x 8 point comparable
    for method in methods:
        if sub.loc[sub["method"] == method, ["n_strikes", "n_mats"]].drop_duplicates().shape[0] < 6:
            continue
        for n_mats in (8, 4):
            group = sub[(sub["method"] == method) & (sub["n_mats"] == n_mats)].groupby("n_strikes")
            out[(method, n_mats)] = dict(n_train=group["n_train"].mean().to_numpy(), sigma_mean=group["sigma_rmse"].mean().to_numpy(),
                                         sigma_sd=group["sigma_rmse"].std().to_numpy())
    return out


# ---- weak forms against Strong. The tests below were declared before the weak-form runs were done ----

# The weak-form sweep was cut for time (before any of its results were seen) to the main runs plus clean A, so the
# primary family is these three settings; the other noise levels and the sparsity sweep compare R0 and Strong only
PRIMARY_SETTINGS = (("A", 0.0), ("A", 0.5), ("B", 0.5))
PAIR_KEYS = ["surface", "eta", "n_strikes", "n_mats", "seed"]


def common_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Default-variant rows of the (data set, seed) pairs on which all four methods ran."""
    # count the methods per data set and keep the data sets that have all four
    default = frame[frame["variant"] == "default"]
    counts = default.groupby(PAIR_KEYS)["method"].nunique()
    complete = counts[counts == len(METHODS)].index
    return default.set_index(PAIR_KEYS).loc[complete].reset_index()


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (family-wise error control, no independence assumption)."""
    # go from the smallest p-value up: multiply by the number of tests left, and never let it decrease
    p_values = np.asarray(p_values, float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def paired_differences(frame: pd.DataFrame, first: str, second: str, metric: str, **conditions) -> pd.Series:
    """first − second per (data set, seed), default variant only; negative = first is better."""
    sub = select(frame[frame["variant"] == "default"], **conditions)
    table = sub.pivot_table(index=PAIR_KEYS, columns="method", values=metric)
    return (table[first] - table[second]).dropna()


def _paired_family(frame: pd.DataFrame, comparisons: tuple[tuple[str, str], ...], metric: str) -> pd.DataFrame:
    """Paired t-tests of the given comparisons in each main setting, with 95 % CIs and Holm-corrected p-values."""
    rows = []
    for surface, eta in PRIMARY_SETTINGS:
        for first, second in comparisons:
            # differences over the 5 seeds: mean, 95 % confidence interval and paired t-test
            diff = paired_differences(frame, first, second, metric, surface=surface, eta=eta, n_strikes=21, n_mats=8).to_numpy()
            n = len(diff)
            mean, sd = diff.mean(), diff.std(ddof=1)
            half_width = student_t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            rows.append({"data": f"{surface}, η = {eta:g}", "comparison": f"{first} − {second}", "seeds": n,
                         "mean diff (vp)": mean, "95 % CI (vp)": (mean - half_width, mean + half_width),
                         "first better in": f"{int((diff < 0).sum())}/{n}", "p": float(ttest_rel(diff, np.zeros(n)).pvalue)})
    # correct the p-values over the whole family, then format the numbers
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm(table["p"].to_numpy())
    table["mean diff (vp)"] = table["mean diff (vp)"].map(lambda v: f"{v:+.2f}")
    table["95 % CI (vp)"] = table["95 % CI (vp)"].map(lambda ci: f"[{ci[0]:+.2f}, {ci[1]:+.2f}]")
    table["p"] = table["p"].map(lambda v: f"{v:.3g}")
    table["p (Holm)"] = table["p (Holm)"].map(lambda v: f"{v:.3g}")
    return table


def weak_paired(frame: pd.DataFrame) -> pd.DataFrame:
    """T2w: sigma-RMSE, WF − Strong and STWF − Strong, in each main setting; Holm over the family."""
    return _paired_family(frame, (("WF", "Strong"), ("STWF", "Strong")), "sigma_rmse")


def short_maturity_paired(frame: pd.DataFrame) -> pd.DataFrame:
    """T2s: sigma-RMSE on T in [1/12, 1/4], STWF − Strong and STWF − WF; Holm over the family."""
    return _paired_family(frame, (("STWF", "Strong"), ("STWF", "WF")), "sigma_rmse_short")


WEAK_POOLED_METRICS = {
    "sigma_rmse": "σ-RMSE on Ω_eval",
    "sigma_rmse_short": "σ-RMSE, T ∈ [1/12, 1/4]",
    "sigma_rmse_unquoted": "σ-RMSE, T ∈ [1/52, 1/12] (no quotes)",
    "sigma_rmse_outer": "σ-RMSE, outer band",
    "reprice_test_strike_clean": "repricing, held-out strikes",
    "reprice_test_maturity_clean": "repricing, held-out maturity",
    "pde_residual_rms": "strong PDE residual (RMS)",
}


def weak_pooled(frame: pd.DataFrame) -> pd.DataFrame:
    """Every (data set, seed) pair with all methods: 15 (A and B at eta = 0.5, A at eta = 0; 5 seeds). Declared in advance;
    pooling two surfaces mixes two different error scales, so the sign test is the more robust of the two."""
    rows = []
    for first, second in (("WF", "Strong"), ("STWF", "Strong"), ("STWF", "WF")):
        for metric, label in WEAK_POOLED_METRICS.items():
            if metric not in frame:
                continue
            # differences over all complete pairs, then the Wilcoxon and sign tests
            diff = paired_differences(frame, first, second, metric).to_numpy()
            wins = int((diff < 0).sum())
            rows.append({"comparison": f"{first} − {second}", "metric": label, "pairs": len(diff),
                         "median diff (vp)": f"{np.median(diff):+.2f}", "first better in": f"{wins}/{len(diff)}",
                         "Wilcoxon p": f"{wilcoxon(diff).pvalue:.2g}", "sign test p": f"{binomtest(wins, len(diff)).pvalue:.2g}"})
    return pd.DataFrame(rows)


def pde_consistency(frame: pd.DataFrame) -> pd.DataFrame:
    """How well each PINN satisfies the strong Dupire equation pointwise on Omega_eval (incl. between quotes)."""
    rows = []
    default = common_pairs(frame)
    for method in PINN_METHODS:
        group = default[default["method"] == method]
        for surface, eta in PRIMARY_SETTINGS:
            sub = group[(group["surface"] == surface) & (group["eta"] == eta)]
            rows.append({"method": method, "data": f"{surface}, η = {eta:g}", "runs": len(sub),
                         "median RMS residual (vp)": f"{sub['pde_residual_rms'].median():.3f}",
                         "max RMS residual (vp)": f"{sub['pde_residual_rms'].max():.3f}",
                         "median max abs residual (vp)": f"{sub['pde_residual_max'].median():.2f}",
                         "median σ-RMSE (vp)": f"{sub['sigma_rmse'].median():.2f}"})
    return pd.DataFrame(rows)


def adam_step_ms(root: Path) -> dict[str, float]:
    """ms per Adam step from results/phase5_checks.json; the weak forms also carry the arbitrage + smoothness terms."""
    timing = json.loads((root / "results" / "phase5_checks.json").read_text())["ms_per_step"]
    arb_smooth = timing["arb+smooth only"]
    return {"Strong": timing["strong (pde+arb+smooth)"], "WF": arb_smooth + timing["WF residual (64 T)"],
            "STWF": arb_smooth + timing["STWF residual"]}


def runtime_table(frame: pd.DataFrame, ms_per_step: dict[str, float] | None = None) -> pd.DataFrame:
    """Wall time per run over the data sets every method ran on (stage 1 is shared with the strong run)."""
    # mean ± s.d. of the stage times per method, and the total relative to Strong
    default = common_pairs(frame)
    strong_total = default.loc[default["method"] == "Strong", "total_seconds"].mean()
    rows = []
    for method in METHODS:
        group = default[default["method"] == method]
        row = {"method": method, "runs": len(group),
               "stage 1 (s)": f"{group['stage1_seconds'].mean():.0f} ± {group['stage1_seconds'].std(ddof=1):.0f}",
               "stages 2 + 3 (s)": f"{group['later_stages_seconds'].mean():.0f} ± {group['later_stages_seconds'].std(ddof=1):.0f}",
               "total (s)": f"{group['total_seconds'].mean():.0f} ± {group['total_seconds'].std(ddof=1):.0f}",
               "total / Strong": f"{group['total_seconds'].mean() / strong_total:.2f}"}
        if ms_per_step is not None:
            row["ms per Adam step (8 threads)"] = f"{ms_per_step[method]:.1f}" if method in ms_per_step else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def f8_data(profiles: pd.DataFrame, settings: tuple[tuple[str, float], ...] = PRIMARY_SETTINGS) -> dict:
    """Mean and s.d. over seeds of the sigma error at each maturity, per setting and method."""
    out = {}
    for surface, eta in settings:
        sub = select(profiles[profiles["variant"] == "default"], surface=surface, eta=eta, n_strikes=21, n_mats=8)
        panel = {}
        for method in METHODS:
            grouped = sub[sub["method"] == method].groupby("T")["sigma_rmse_at_T"]
            if grouped.ngroups:
                panel[method] = dict(T=np.array(sorted(sub["T"].unique())), mean=grouped.mean().to_numpy(), sd=grouped.std().to_numpy())
        out[f"Surface {surface}, η = {eta:g}"] = panel
    return out


def f9_data(frame: pd.DataFrame) -> dict:
    """Mean stage times and the s.d. of the total, per method."""
    default = common_pairs(frame)
    out = {}
    for method in METHODS:
        group = default[default["method"] == method]
        out[method] = dict(stage1_mean=group["stage1_seconds"].mean(), later_mean=group["later_stages_seconds"].mean(),
                           total_mean=group["total_seconds"].mean(), total_sd=group["total_seconds"].std(ddof=1), n=len(group))
    return out
