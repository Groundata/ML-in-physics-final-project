"""Assemble freddy_meier_project.ipynb: prose (notes/notebook_text.md) + the lvpinn package inlined as code cells.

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


def module_tree(module: str) -> tuple[list[str], ast.Module]:
    """Source lines and syntax tree of one package module, as it will appear in the notebook."""
    source = (ROOT / "lvpinn" / f"{module}.py").read_text()
    source = source.replace("PACKAGE_DIR = Path(__file__).resolve().parent",
                            'PACKAGE_DIR = Path("lvpinn").resolve()  # only used to hash source files into data metadata')
    return source.splitlines(), ast.parse(source)


def bound_names(node: ast.stmt) -> list[str]:
    """Names a top-level statement defines; empty for anything that is not a plain definition."""
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    if isinstance(node, ast.Assign):
        names: list[str] = []
        for target in node.targets:
            if isinstance(target, ast.Name):
                names.append(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in target.elts):
                names += [e.id for e in target.elts]
            else:
                return []
        return names
    return []


def references(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def is_docstring(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def is_dropped_statement(node: ast.stmt) -> bool:
    """Statements that make no sense once the modules share one notebook namespace."""
    if isinstance(node, ast.ImportFrom) and (node.level > 0 or node.module == "__future__"):
        return True
    return isinstance(node, ast.Expr) and ast.unparse(node).startswith("matplotlib.use(")


def code_cell_trees(text: str) -> list[ast.Module]:
    """Syntax trees of the hand-written code cells in notebook_text.md (magics and placeholders neutralised)."""
    trees = []
    for block in re.split(r"^%% ", text, flags=re.MULTILINE)[1:]:
        tag, _, body = block.partition("\n")
        if tag.startswith("code:"):
            body = "\n".join(line for line in body.splitlines() if not line.startswith("%"))
            trees.append(ast.parse(re.sub(r"<<\w+>>", "placeholder", body)))
    return trees


def needed_names(text: str) -> set[str]:
    """Top-level package names the notebook reaches: used by a code cell, or by something that is itself needed.

    The package has functions that only the repository's scripts use (checks, post-processing, figures that the
    notebook no longer shows). Those are left out of the notebook; the package itself is not changed.
    """
    definitions: dict[str, list[ast.stmt]] = defaultdict(list)
    roots: set[str] = set()
    for tree in code_cell_trees(text):
        roots |= references(tree)
    for module in MODULES:
        _, tree = module_tree(module)
        for node in tree.body:
            names = bound_names(node)
            for name in names:
                definitions[name].append(node)
            # anything that is not a definition or an import runs when the cell runs, so it is always kept
            if not names and not isinstance(node, (ast.Import, ast.ImportFrom)) and not is_docstring(node) \
                    and not is_dropped_statement(node):
                roots |= references(node)
    needed: set[str] = set()
    stack = [name for name in roots if name in definitions]
    while stack:
        name = stack.pop()
        if name in needed:
            continue
        needed.add(name)
        for node in definitions[name]:
            stack += [ref for ref in references(node) if ref in definitions and ref not in needed]
    return needed


def pruned_module(module: str, needed: set[str], emitted: set[str]) -> tuple[list[ast.alias | tuple], str]:
    """(imports, code) of one module with the unneeded top-level definitions left out.

    `emitted` holds the names earlier modules already defined: a constant that two modules define identically is
    shown once.
    """
    lines, tree = module_tree(module)
    drop = [False] * len(lines)
    kept_nodes: list[ast.stmt] = []
    imports: list[ast.stmt] = []
    header: list[str] = []

    def drop_node(node: ast.stmt, with_comments: bool) -> None:
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
        if with_comments:  # comment lines directly above a definition belong to it
            while first > 0 and lines[first - 1].lstrip().startswith("#"):
                first -= 1
        for index in range(first, node.end_lineno):
            drop[index] = True

    for position, node in enumerate(tree.body):
        names = bound_names(node)
        if position == 0 and is_docstring(node):
            header = node.value.value.strip().splitlines()
            drop_node(node, False)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if not is_dropped_statement(node):
                imports.append(node)
            drop_node(node, False)
        elif is_dropped_statement(node):
            drop_node(node, False)
        elif names and (not any(name in needed for name in names) or all(name in emitted for name in names)):
            drop_node(node, True)
        else:
            kept_nodes.append(node)
            emitted.update(names)
    if not kept_nodes:
        return [], ""

    used = set().union(*(references(node) for node in kept_nodes))
    kept_imports = []
    for node in imports:
        for alias in node.names:
            if (alias.asname or alias.name.split(".")[0]) in used:
                kept_imports.append((node.module if isinstance(node, ast.ImportFrom) else None, alias.name, alias.asname))

    body = "\n".join(line for line, dropped in zip(lines, drop) if not dropped).strip("\n")
    # a section banner whose whole section was left out would head nothing: remove it
    body = re.sub(r"^# -{4,}[^\n]*\n\s*(?=^# -{4,}|\Z)", "", body + "\n", flags=re.MULTILINE).strip("\n")
    body = re.sub(r"\n{4,}", "\n\n\n", body)
    rule = "# " + "=" * 110
    title = [f"# {module}.py: {header[0]}"] + [f"# {line}".rstrip() for line in header[1:]] if header else [f"# {module}.py"]
    return kept_imports, "\n".join([rule, *title, rule, "", body]) + "\n"


def import_block(imports: list[tuple]) -> str:
    """One sorted, duplicate-free import block for a cell."""
    plain = sorted({(name, asname) for module, name, asname in imports if module is None})
    grouped: dict[str, set[tuple]] = defaultdict(set)
    for module, name, asname in imports:
        if module is not None:
            grouped[module].add((name, asname))
    render = lambda name, asname: f"{name} as {asname}" if asname else name  # noqa: E731
    out = [f"import {render(name, asname)}" for name, asname in plain]
    out += [f"from {module} import {', '.join(render(*item) for item in sorted(grouped[module]))}" for module in sorted(grouped)]
    return "\n".join(out)


def group_cell(title: str, modules: list[str], needed: set[str], emitted: set[str]):
    """One collapsed code cell holding several modules."""
    imports: list[tuple] = []
    bodies = []
    for module in modules:
        module_imports, body = pruned_module(module, needed, emitted)
        imports += module_imports
        if body:
            bodies.append(body)
    # "#@title" + cellView hide the code in Colab, source_hidden hides it in JupyterLab; the cell still runs
    source = f"#@title {title}\n{import_block(imports)}\n\n\n" + "\n\n".join(bodies)
    cell = code_cell(source)
    cell.metadata.update({"cellView": "form", "jupyter": {"source_hidden": True}})
    return cell


def check_all_names_defined(cells: list) -> None:
    """Fail if any code cell uses a name that nothing in the notebook defines (a definition was pruned by mistake)."""
    import builtins
    source = "\n".join("\n".join(line for line in cell.source.splitlines() if not line.startswith("%"))
                       for cell in cells if cell.cell_type == "code")
    tree = ast.parse(source)
    # __file__ appears only in a fallback that the notebook never takes (it always passes root explicitly)
    defined = set(dir(builtins)) | {"get_ipython", "__file__"}
    loaded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (loaded if isinstance(node.ctx, ast.Load) else defined).add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.alias):
            defined.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
    missing = sorted(loaded - defined)
    if missing:
        raise RuntimeError(f"names used in the notebook but defined nowhere: {missing}")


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
    needed = needed_names(text)
    emitted: set[str] = set()
    grouped_modules: list[str] = []
    for block in re.split(r"^%% ", text, flags=re.MULTILINE)[1:]:
        tag, _, body = block.partition("\n")
        tag = tag.strip()
        if tag.startswith("modules:"):
            # "%% modules: <cell title> | <module>, <module>, ..."
            title, _, names = tag.split(":", 1)[1].partition("|")
            modules = [name.strip() for name in names.split(",")]
            unknown = [name for name in modules if name not in MODULES]
            if unknown:
                raise RuntimeError(f"unknown modules in notebook_text.md: {unknown}")
            grouped_modules += modules
            cells.append(group_cell(title.strip(), modules, needed, emitted))
        elif tag.startswith("code:"):
            cells.append(code_cell(fill_placeholders(body, artifact_values())))
        else:
            cells.append(nbformat.v4.new_markdown_cell(fill_placeholders(body.strip("\n"), values)))
    if sorted(grouped_modules) != sorted(MODULES):
        raise RuntimeError("every package module must appear exactly once in a '%% modules:' line")
    check_all_names_defined(cells)
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
    return notebook


def main() -> None:
    notebook = build()
    nbformat.write(notebook, ROOT / "freddy_meier_project.ipynb")
    print(f"freddy_meier_project.ipynb: {len(notebook.cells)} cells")


if __name__ == "__main__":
    main()
