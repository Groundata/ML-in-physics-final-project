"""Assemble project.ipynb: prose (notes/notebook_text.md) + the lvpinn package inlined as code cells.

The package stays the single source of truth; rerun this after any code change. Numbers in the
prose are written as <<placeholders>> filled from results/results.csv, so text and tables cannot drift.
Run from finalproject/:  python3 scripts/build_notebook.py
"""
from __future__ import annotations

import ast
import re
import sys
from collections import defaultdict
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn import analysis  # noqa: E402

MODULES = ("black_scholes", "surfaces", "solver", "monte_carlo", "data_generation", "pinn", "weak_form", "training",
           "evaluation", "experiments", "analysis", "plotting")
TEXT_FILE = ROOT / "notes" / "notebook_text.md"
# The GitHub release that hosts dist/artifacts.zip (built by scripts/phase8_package.py)
ARTIFACT_URL = "https://github.com/Groundata/ML-in-physics-final-project/releases/download/v1.0/artifacts.zip"


def notebook_source(module: str) -> str:
    """Module source without package-relative imports, the __future__ import and the Agg backend switch."""
    source = (ROOT / "lvpinn" / f"{module}.py").read_text()
    source = re.sub(r"^from \.[\w.]* import \([^)]*\)\n", "", source, flags=re.MULTILINE)
    source = re.sub(r"^from \.[\w.]* import .*\n", "", source, flags=re.MULTILINE)
    source = source.replace("from __future__ import annotations\n", "")
    source = re.sub(r'^matplotlib\.use\("Agg"\)\n', "", source, flags=re.MULTILINE)
    source = source.replace("PACKAGE_DIR = Path(__file__).resolve().parent",
                            'PACKAGE_DIR = Path("lvpinn").resolve()  # only used to hash source files into data metadata')
    if re.search(r"^from \.", source, flags=re.MULTILINE):
        raise RuntimeError(f"unstripped relative import in {module}")
    return source.strip() + "\n"


def check_name_collisions() -> None:
    """Inlined modules share one namespace: a top-level name defined twice must be defined identically."""
    definitions: dict[str, set[str]] = defaultdict(set)
    for module in MODULES:
        for node in ast.parse((ROOT / "lvpinn" / f"{module}.py").read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                definitions[node.name].add(ast.dump(node))
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        definitions[target.id].add(ast.dump(node.value))
    clashes = [name for name, bodies in definitions.items() if len(bodies) > 1]
    if clashes:
        raise RuntimeError(f"conflicting top-level names across modules: {clashes}")


def facts() -> dict[str, str]:
    """Every number quoted in the prose, computed from results.csv."""
    frame = pd.read_csv(ROOT / "results" / "results.csv")
    out: dict[str, str] = {}
    for (surface, method, variant), group in analysis.select(frame, **analysis.MAIN).groupby(["surface", "method", "variant"]):
        key = f"{surface}_{method}" + ("_ls" if variant != "default" else "")
        for metric, short in (("sigma_rmse", "sig"), ("sigma_max", "max"), ("reprice_test_strike_clean", "rep_k"),
                              ("reprice_test_maturity_clean", "rep_t"), ("train_seconds", "sec")):
            values = group[metric]
            digits = 0 if short == "sec" else (3 if short.startswith("rep") else 2)
            out[f"{key}_{short}"] = f"{values.mean():.{digits}f}"
            out[f"{key}_{short}_sd"] = f"{values.std(ddof=1):.{digits}f}"
        ratio = group["smoothness"] / group["smoothness_true"]
        out[f"{key}_smooth"] = f"{ratio.mean():.2f}"
    for eta in (0.0, 0.25, 0.5, 1.0):
        for method in analysis.METHODS:
            values = analysis.select(frame, surface="A", method=method, variant="default", eta=eta, n_strikes=21, n_mats=8)["sigma_rmse"]
            out[f"A_{method}_eta{eta:g}_sig"] = f"{values.mean():.2f}"
    paired = analysis.t2_paired(frame)
    for _, row in paired.iterrows():
        if row["metric"] == "sigma_rmse":
            tag = row["data"].replace(", η = ", "_eta").replace(" ", "") + ("_abl" if "λ_s" in row["comparison"] else "")
            out[f"p_{tag}"] = row["paired t p"]
            out[f"diff_{tag}"] = row["mean diff (vp)"]
            out[f"wins_{tag}"] = row["first better in"]
    pooled_keys = {"σ-RMSE on Ω_eval": "sig", "σ-RMSE, outer band": "out",
                   "repricing, held-out strikes": "rep_k", "repricing, held-out maturity": "rep_t"}
    for _, row in analysis.pooled_paired(frame).iterrows():
        short = pooled_keys[row["metric"]]
        out[f"pool_{short}_r0"] = row["median R0 (vp)"]
        out[f"pool_{short}_strong"] = row["median Strong (vp)"]
        out[f"pool_{short}_diff"] = row["median diff (vp)"]
        out[f"pool_{short}_wins"] = row["Strong better in"]
        out[f"pool_{short}_wil"] = row["Wilcoxon p"]
        out[f"pool_{short}_sign"] = row["sign test p"]
    tracking = analysis.price_sigma_tracking(frame)
    for _, row in tracking[tracking["held-out strike error"] == "solver repricing vs clean quotes"].iterrows():
        out[f"track_{row['method']}_rho"] = row["Spearman ρ with σ-RMSE"]
        out[f"track_{row['method']}_p"] = row["p"]
    for method in ("R0", "Strong"):
        values = analysis.select(frame, surface="A", method=method, variant="default", eta=0.0, n_strikes=21, n_mats=8)
        out[f"A_{method}_eta0_rep_k"] = f"{values['reprice_test_strike_clean'].mean():.2f}"
        out[f"A_{method}_eta0_sig_sd"] = f"{values['sigma_rmse'].std(ddof=1):.2f}"
        default = frame[(frame["variant"] == "default") & (frame["method"] == method)]
        out[f"frac_{method}_above6"] = f"{100 * (default['sigma_rmse'] > 6).mean():.1f}"
        out[f"n_runs_default"] = str(len(default))
    out.update(weak_facts(frame))
    return out


def _tag(text: str) -> str:
    """'A, η = 0.25' -> 'A_eta0.25'; 'STWF − Strong' -> 'STWF_Strong'."""
    return text.replace(", η = ", "_eta").replace(" − ", "_").replace(" ", "")


def weak_facts(frame: pd.DataFrame) -> dict[str, str]:
    """Phase 6 numbers: paired and pooled weak-form comparisons, runtime, PDE consistency."""
    out: dict[str, str] = {}
    for prefix, table in (("t2w", analysis.weak_paired(frame)), ("t2s", analysis.short_maturity_paired(frame))):
        for _, row in table.iterrows():
            key = f"{prefix}_{_tag(row['data'])}_{_tag(row['comparison'])}"
            out[f"{key}_diff"], out[f"{key}_ci"] = row["mean diff (vp)"], row["95 % CI (vp)"]
            out[f"{key}_p"], out[f"{key}_holm"], out[f"{key}_wins"] = row["p"], row["p (Holm)"], row["first better in"]
        out[f"{prefix}_min_holm"] = f"{table['p (Holm)'].astype(float).min():.2g}"
    metric_tags = {label: metric for metric, label in analysis.WEAK_POOLED_METRICS.items()}
    for _, row in analysis.weak_pooled(frame).iterrows():
        key = f"pool_{_tag(row['comparison'])}_{metric_tags[row['metric']]}"
        out[f"{key}_diff"], out[f"{key}_wins"] = row["median diff (vp)"], row["first better in"]
        out[f"{key}_wil"], out[f"{key}_sign"] = row["Wilcoxon p"], row["sign test p"]
    default = analysis.common_pairs(frame)  # the main runs, where all four methods exist
    strong_total = default.loc[default["method"] == "Strong", "total_seconds"].mean()
    for method in analysis.METHODS:
        group = default[default["method"] == method]
        out[f"min_{method}"] = f"{group['total_seconds'].mean() / 60:.1f}"
        out[f"later_min_{method}"] = f"{group['later_stages_seconds'].mean() / 60:.1f}"
        out[f"ratio_{method}"] = f"{group['total_seconds'].mean() / strong_total:.2f}"
        if method != "R0":
            out[f"pde_{method}_median"] = f"{group['pde_residual_rms'].median():.2f}"
            out[f"pde_{method}_max"] = f"{group['pde_residual_rms'].max():.2f}"
        for band in ("short", "unquoted"):
            out[f"{method}_{band}_median"] = f"{group[f'sigma_rmse_{band}'].median():.2f}"
        out[f"{method}_sig_median"] = f"{group['sigma_rmse'].median():.2f}"
        clean_a = group[(group["surface"] == "A") & (group["eta"] == 0)]
        out[f"A_eta0_{method}_sig_median"] = f"{clean_a['sigma_rmse'].median():.2f}"
        b_seed0 = group[(group["surface"] == "B") & (group["eta"] == 0.5) & (group["seed"] == 0)].iloc[0]
        out[f"B_seed0_{method}_sig"] = f"{b_seed0['sigma_rmse']:.1f}"
        if method != "R0":
            out[f"B_seed0_{method}_pde_max"] = f"{b_seed0['pde_residual_max']:.1f}"
    return out


def artifact_values() -> dict[str, str]:
    """Download URL and SHA-256 of the artifacts zip, for the notebook's artifacts cell."""
    digest = (ROOT / "dist" / "artifacts.sha256").read_text().split()[0]
    return {"artifact_url": ARTIFACT_URL, "artifact_sha256": digest}


def fill_placeholders(text: str, values: dict[str, str]) -> str:
    """Replace <<key>> with values[key]; <<...>> rather than {...} because the prose is full of LaTeX braces."""
    def substitute(match: re.Match) -> str:
        if match.group(1) not in values:
            raise KeyError(f"no value for placeholder <<{match.group(1)}>>")
        return values[match.group(1)]
    return re.sub(r"<<([\w.]+)>>", substitute, text)


def code_cell(source: str):
    return nbformat.v4.new_code_cell(source.strip("\n"))


def build() -> nbformat.NotebookNode:
    check_name_collisions()
    values = facts()
    text = TEXT_FILE.read_text()
    # Sections in notebook_text.md are separated by lines "%% <tag>"; tags starting with "code:" insert code cells
    cells = []
    for block in re.split(r"^%% ", text, flags=re.MULTILINE)[1:]:
        tag, _, body = block.partition("\n")
        tag = tag.strip()
        if tag.startswith("module:"):
            cells.append(code_cell(notebook_source(tag.split(":", 1)[1])))
        elif tag.startswith("code:"):
            cells.append(code_cell(fill_placeholders(body, artifact_values())))
        else:
            cells.append(nbformat.v4.new_markdown_cell(fill_placeholders(body.strip("\n"), values)))
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
    return notebook


def main() -> None:
    notebook = build()
    nbformat.write(notebook, ROOT / "project.ipynb")
    print(f"project.ipynb: {len(notebook.cells)} cells")


if __name__ == "__main__":
    main()
