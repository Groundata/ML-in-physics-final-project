# Recovering Local Volatility with Physics-Informed Neural Networks

Final project for PHY 4936 *Machine Learning in Physics* (December 2026).

Recovering local volatility σ(K, T) from option quotes with inverse physics-informed neural networks. The project
compares three PINNs against the classical "fit, then differentiate" Dupire baseline (R0), on two synthetic surfaces
with known truth:
- **Strong:** the Dupire PDE residual imposed pointwise.
- **WF:** the residual tested against hat functions in strike (a weak form).
- **STWF:** the residual tested against hat functions in strike and time (a space-time weak form).

**[Open `freddy_meier_project.ipynb` in Google Colab](https://colab.research.google.com/github/Groundata/ML-in-physics-final-project/blob/main/freddy_meier_project.ipynb)**

## Running the notebook
`freddy_meier_project.ipynb` is self-contained: all code is inline. The only dependencies are NumPy, SciPy, Matplotlib, pandas and
PyTorch, all preinstalled on Colab.

- **`MODE = "LOAD"` (default).** Downloads `artifacts.zip` (about 23 MB) from the
  [v1.0 release](https://github.com/Groundata/ML-in-physics-final-project/releases/tag/v1.0) and checks its SHA-256. It then regenerates
  every figure and table from the stored data, weights and results, and runs one short demonstration training. This
  takes a few minutes on a laptop CPU.
- **`MODE = "TRAIN"`.** Regenerates the synthetic data and retrains everything: 50 strong-form runs (about 7 h in one
  process) and 30 weak-form runs (an estimated 5–8 h more).

Results are bit-for-bit reproducible only on the same machine and thread count (3 torch threads per run).

## Contents
| Path | What it is |
|---|---|
| `freddy_meier_project.ipynb` | The submitted notebook (code inlined from `lvpinn/`) |
| `lvpinn/` | The same code as a package: surfaces, Crank–Nicolson solver, data generation, PINNs, weak forms, training, evaluation, analysis, plotting |
| `scripts/` | Command-line drivers for every phase (data, tuning, runs, tables and figures, notebook build) |
| `requirements.txt` | The versions used to produce the results |
| release `artifacts.zip` | `data/` (synthetic quote sets), `models/` (trained weights as state dicts), `results/` (`results.csv`, per-run histories, tables) |

## Regenerating from the command line
From the repository root, with the artifacts unpacked there:
```
python3 scripts/phase1_make_data.py                                       # synthetic data sets
python3 scripts/phase3_run_all.py --parallel 4 --threads 3                # R0 + Strong, 50 runs
python3 scripts/phase5_run_all.py --group sweep --parallel 4 --threads 3  # WF + STWF, 30 runs
python3 scripts/phase6_postprocess.py                                     # σ-by-maturity, PDE residuals, runtimes
python3 scripts/phase3_figures.py                                         # results.csv, tables T1–T7, figures F3–F9
python3 scripts/build_notebook.py                                         # rebuild freddy_meier_project.ipynb
python3 scripts/phase8_package.py                                         # rebuild artifacts.zip
```
