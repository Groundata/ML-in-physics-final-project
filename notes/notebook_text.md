%% title
# Recovering Local Volatility with Physics-Informed Neural Networks

**Freddy Meier** · PHY 4936 *Machine Learning in Physics* (H. Prosper) · December 2026

%% abstract
## Abstract

Local volatility $\sigma(K,T)$ is the function that reproduces every European option price at once. Getting it from
quotes is hard, because Dupire's formula needs derivatives of noisy prices. We train a physics-informed neural
network (PINN) with one network for prices and one for $\sigma$, tied together by the Dupire PDE, and compare it with
the usual "fit, then differentiate" baseline (R0). We also try two weak forms of the PDE term (WF and STWF). All data
are synthetic, from two surfaces where we know the true $\sigma$. At 0.5 vol points (vp) of quote noise the PINN's
$\sigma$ error is <<A_Strong_sig>> ± <<A_Strong_sig_sd>> vp against <<A_R0_sig>> ± <<A_R0_sig_sd>> vp for R0 on
Surface A, and <<B_Strong_sig>> ± <<B_Strong_sig_sd>> against <<B_R0_sig>> ± <<B_R0_sig_sd>> vp on Surface B
(5 seeds). No single 5-seed comparison is significant, but pooled over all <<n_runs_default>> paired runs the PINN
wins <<pool_sig_wins>> (Wilcoxon p = <<pool_sig_wil>>). The weak forms are not more accurate under noise, and they
cost <<ratio_WF>> and <<ratio_STWF>> times the training time. STWF shows only weak evidence of a small gain at short
maturities.

%% intro
## Introduction

In the local-volatility model the stock follows $dS_t/S_t = (r-q)\,dt + \sigma(S_t,t)\,dW_t$, so the volatility is a
function of the stock price and time. Traders quote options by their implied volatility, which is one number per
option. Local volatility is the single function behind all of them, and it is what is needed to price other products
consistently with the market.

Dupire [1] showed that call prices $C(K,T)$ solve a forward PDE in strike and maturity. For a physicist it is the
Fokker–Planck equation for the density of $S_T$, integrated twice in $K$. With $y=\ln(K/F(T))$, where
$F(T)=S_0e^{(r-q)T}$ is the forward, and the normalised price $c = C/(S_0e^{-qT})$, the rates drop out:
$$\partial_T c = \tfrac12\sigma^2(y,T)\,\big(\partial_{yy}c - \partial_y c\big),\qquad c(y,0)=(1-e^y)^+ . \tag{1}$$
We work in these coordinates everywhere.

Solving (1) for $\sigma$ gives Dupire's formula, $\sigma^2 = 2\,\partial_T c / (\partial_{yy}c - \partial_y c)$. This is
an ill-posed problem for three reasons:
1. $\sigma$ depends on a time derivative and a second strike derivative of noisy prices, so noise gets amplified.
2. The denominator goes to zero far from the money, so prices there say almost nothing about $\sigma$.
3. There are only a few strikes and maturities. Between them the answer depends on how we regularise.

A PINN [2] represents the solution with a network and penalises the PDE residual, using automatic differentiation
for the derivatives. Here we use the inverse form: a second network represents the unknown $\sigma(y,T)$, both are
trained on the quotes, and the PDE couples them. This set-up is not new, Wang et al. [3] train a price network and
a volatility network against the Dupire PDE in the same way. What we add is a controlled test on synthetic data
with known truth, and a comparison with two weak forms of the PDE term (in the spirit of variational PINNs [4]).

The questions we want to answer:
1. Does the PDE constraint recover $\sigma$ better than differentiating a fitted price surface (R0)?
2. How do both get worse as the quote noise grows?
3. Do the weak forms help, with noise or at short maturities?
4. What does each method cost in training time?

%% setup
## Set-up

`MODE = "LOAD"` (the default) downloads the saved data, models and results, remakes every figure and table, and
runs one short demonstration training. It takes ~1 minute on a laptop and a few minutes on Colab. `MODE = "TRAIN"`
regenerates the data and retrains everything: 50 strong-form runs (~7 hours on a laptop CPU) and 30 weak-form runs
(an estimated 5–8 more hours). The weak-form runs read their loss weights from
`results/phase5_frozen_config.json`, which is in the zip file. After a full retrain, the per-maturity errors and the
timings also need `scripts/phase6_postprocess.py` from the repository.

%% note-code-config
This cell sets up the notebook. `MODE` decides if we load the saved results (`"LOAD"`, the default) or retrain everything (`"TRAIN"`). Then it imports the packages, switches PyTorch to 64-bit floats, and defines a helper that seeds every random number generator so the runs can be repeated. At the end it prints the package versions and the hardware.

%% code: config
# choose the mode: "LOAD" uses the saved results, "TRAIN" retrains everything
MODE = "LOAD"

# import packages
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch
from IPython.display import Image, Markdown, display

%matplotlib inline

# work in the folder of the notebook, with float64 everywhere
ROOT = Path.cwd()
torch.set_default_dtype(torch.float64)


# helper to seed every random number generator
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# print the versions and the hardware
print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
      f"Matplotlib {matplotlib.__version__}, pandas {pd.__version__}, PyTorch {torch.__version__}")
print(f"Hardware: {platform.machine()} {platform.processor() or ''}, {os.cpu_count()} logical CPUs, "
      f"CUDA available: {torch.cuda.is_available()}")
print("Bit-for-bit reproducibility holds only on the same machine and thread count (runs used 3 torch threads).")

%% note-code-artifacts
This cell gets the saved files. In LOAD mode it downloads one zip file (about 23 MB) from the project's GitHub release, with the data sets, the trained networks and the results of every run. It checks the SHA-256 hash of the download, so we know the file is the one we made, and unpacks it next to the notebook. If the files are already there, nothing is downloaded.

%% code: artifacts
# the saved data sets, trained weights and results are one zip file on the project's GitHub release
# in LOAD mode it is downloaded, checked and unpacked next to this notebook (unless the files are already there)
import hashlib
import urllib.request
import zipfile

ARTIFACT_URL = "<<artifact_url>>"
ARTIFACT_SHA256 = "<<artifact_sha256>>"
# the files and folders the notebook needs
required = [ROOT / "data", ROOT / "models" / "phase3", ROOT / "models" / "phase5", ROOT / "results" / "results.csv",
            ROOT / "results" / "phase3" / "runs", ROOT / "results" / "phase5_frozen_config.json",
            ROOT / "results" / "phase5_checks.json", ROOT / "results" / "phase6_profiles.csv"]

# download the zip if something is missing, check its SHA-256 and unpack it
if MODE == "LOAD" and not all(path.exists() for path in required):
    archive = ROOT / "artifacts.zip"
    if not archive.exists():
        print(f"downloading {ARTIFACT_URL} (about 23 MB)")
        urllib.request.urlretrieve(ARTIFACT_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != ARTIFACT_SHA256:
        raise RuntimeError(f"artifacts.zip has SHA-256 {digest}, expected {ARTIFACT_SHA256}: delete it and rerun")
    zipfile.ZipFile(archive).extractall(ROOT)
    print("artifacts verified and unpacked")

# stop with a clear message if something is still missing
if MODE == "LOAD":
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"LOAD mode needs the project artifacts; missing: {missing}")

# folder for the figures
(ROOT / "figures").mkdir(exist_ok=True)

%% code-header
## Code

All the code is in the five cells below. They are collapsed, click on a cell to see its code. On a first read they can
be skipped, the results start in *Experiments*.

%% note-modules-1
**1. Pricing and data.** This cell has everything needed to make the data. It defines the Black–Scholes price and implied vol, the two true local-vol surfaces (A and B), and a Crank–Nicolson finite-difference solver for the Dupire PDE. The solver turns a $\sigma$ surface into option prices. The last part builds the quote grids, adds the noise and makes the train, validation and test splits.

%% modules: 1. Pricing and data | black_scholes, surfaces, solver, monte_carlo, data_generation
%% note-modules-2
**2. Networks and losses.** This cell defines the two neural networks: the price network for $c(y,T)$ and the volatility network for $\sigma(y,T)$, whose output is bounded. It also has the derivatives we need from autograd and the loss terms: the data misfit, the strong-form PDE residual, the no-arbitrage penalty and the smoothness penalty. All of them are in vol points so the weights can be compared.

%% modules: 2. Networks and losses | pinn
%% note-modules-3
**3. Weak forms.** This cell has the two weak versions of the PDE term. It sets up the hat test functions and the quadrature points, and computes the WF residual (integrated over strike) and the STWF residual (integrated over strike and time). These replace only the PDE term of the loss, everything else stays the same as in the Strong PINN.

%% modules: 3. Weak forms | weak_form
%% note-modules-4
**4. Training and evaluation.** This cell has the training loop with its three stages: Adam on the price network alone (this gives R0), Adam on both networks with the PDE term, and then L-BFGS. It also has the error metrics, like the $\sigma$-RMSE against the true surface and the repricing error from the PDE solver. The last part has the functions that run one experiment, save it, and collect all runs into `results.csv`.

%% modules: 4. Training and evaluation | training, evaluation, experiments
%% note-modules-5
**5. Tables and figures.** This cell turns `results.csv` into the tables and figures of the *Experiments* section. The first part has the statistics: means over seeds, paired t-tests, Wilcoxon and sign tests, and the Holm correction for multiple tests. The second part has one plot function per figure (F1–F5, F8, F9).

%% modules: 5. Tables and figures | analysis, plotting

%% dataset
## Dataset Description

All data are synthetic. This way we know the true $\sigma$ and can measure the error of each method directly.

**Surface A** is a mixture of two lognormals (Brigo–Mercurio [5]) with weights $(0.7, 0.3)$ and vols $(0.15, 0.40)$.
Both the price and the local vol have a closed form. The local vol is ~0.20 at the money and ~0.38 in the quoted
wings.

**Surface B** is an equity-like skew with no closed form:
$$\sigma(y,T)=\sigma_0\big(1-\beta\tanh\tfrac y\ell+\delta\tanh^2\tfrac y\ell\big)\big(1+\gamma e^{-T/\tau}\big),$$
with $\sigma_0=0.20$, $\beta=0.5$, $\ell=0.25$, $\gamma=0.3$, $\tau=0.5$, $\delta=0.3$. The skew is steep on the
downside and stronger at short maturities.

**Pricing.** Prices for B come from our own Crank–Nicolson solver for (1). We checked it two ways: it converges at
second order against the closed form of Surface A, and it agrees with a Monte Carlo simulation of B on all 168 quotes
within 3 standard errors. The stored checks are in `results/phase1_checks.json`.

**Quotes.** We use $S_0=100$, $r=3\%$, $q=1\%$. There are 8 maturities, $T\in\{1,2,3,6,9,12,18,24\}$ months, and 21
strikes per maturity, equally spaced in the standardised moneyness $z=y/(0.2\sqrt T)\in[-2.5,1.5]$.

**Noise.** Noise is added to the implied vol of each quote, $\varepsilon\sim\mathcal N(0,\eta^2(1+0.5|z|)^2)$, with
$\eta\in\{0, 0.25, 0.5, 1\}$ vol points, so it is larger in the wings like real quotes. Prices are then rounded to a
0.01 tick (not for $\eta=0$). The same noise draw is used for every method on a given seed, so comparisons are paired.

**Splits.** The test set is every 4th strike at all maturities plus the whole 9-month slice. 15% of the rest is
validation, used only for early stopping and for choosing the loss weights.

%% note-code-data-figures
This cell plots the data. It loads the clean data sets of both surfaces and draws the true local vol with the quote locations on top (F1). Then it draws the implied-vol smiles at each maturity, clean against the noisiest quotes with $\eta=1$ (F2). Only the Surface B smiles are shown, the ones for A are saved in the `figures` folder.

%% code: data figures
# load the clean data sets for both surfaces
datasets_clean = {s: load_dataset(ROOT / "data" / f"{dataset_name(s, 0.0, 21, 8, 0)}.npz") for s in ("A", "B")}

# plot the true local vol surfaces (F1)
plot_f1(datasets_clean, ROOT / "figures" / "F1_true_local_vol.png")

# plot the smiles, clean vs the noisiest quotes (F2)
for surface in ("A", "B"):
    noisy = load_dataset(ROOT / "data" / f"{dataset_name(surface, 1.0, 21, 8, 0)}.npz")
    plot_f2(datasets_clean[surface], noisy, surface, 1.0, ROOT / "figures" / f"F2_smiles_{surface}.png")

# show F1 and the Surface B smiles
display(Image(ROOT / "figures" / "F1_true_local_vol.png", width=900))
display(Image(ROOT / "figures" / "F2_smiles_B.png", width=900))

%% data-figures-text
F1 shows the true local vol of both surfaces with the quotes on top. The dashed lines mark the quoted band, which
gets wider like $\sqrt T$. F2 shows the implied-vol smiles of Surface B, clean against the noisiest quotes
($\eta=1$). The noise is clearly larger in the wings, as intended.

%% model
## Model Description

**Price network.** $c_\theta(y,T) = c_{BS}(y,T;\bar\sigma) + \sqrt T\,N_\theta(\hat z,\hat\tau)$, where $c_{BS}$ is the
Black–Scholes price at a constant vol $\bar\sigma$ (the at-the-money implied vol of the shortest maturity) and
$N_\theta$ is an MLP with 4 hidden layers of 64 tanh units. The Black–Scholes term already has the payoff kink, so
the initial condition holds exactly and needs no loss term. This is the same idea as the ansatz used for the SIR
PINN in the course.

**Volatility network.** $\sigma_\vartheta = 0.05 + 0.95\,\mathrm{sigmoid}(M_\vartheta(\hat z,\hat\tau))$, with
$M_\vartheta$ an MLP with 3 hidden layers of 32 tanh units. The bounds keep $\sigma$ between 5% and 100% where the data
can't pin it down.

**Inputs.** Both networks take $\hat z = z/2.5$ and $\hat\tau = 2\sqrt{T/2}-1$. We first tried $y$ as the input and it
failed: at short maturities all quotes sit in a tiny range of $y$, and the network could not fit them.

**Loss.** Every term is in vol points:
$$\mathcal L = \underbrace{\tfrac1{N_d}\textstyle\sum_i\Big(100\,\tfrac{c_\theta(y_i,T_i)-c_i}{\max(\mathrm{vega}_i,\nu_0)}\Big)^2}_{\text{data}}
+ \lambda_r\underbrace{\tfrac1{N_r}\textstyle\sum_j\big(100\sqrt{2\pi T_j}\,R_j\big)^2}_{\text{PDE}}
+ \lambda_a\,\mathcal L_{\text{arb}} + \lambda_s\,\mathcal L_{\text{smooth}},$$
where $R=\partial_Tc_\theta-\tfrac12\sigma_\vartheta^2(\partial_{yy}c_\theta-\partial_yc_\theta)$ is the PDE residual.
Dividing by vega turns a price error into an implied-vol error ($\nu_0$ is a small floor), and the factor
$\sqrt{2\pi T}$ does the same for the residual. $\mathcal L_{\text{arb}}$ penalises calendar and butterfly arbitrage
($\partial_Tc<0$ or $\partial_{yy}c-\partial_yc<0$). $\mathcal L_{\text{smooth}}$ is the mean squared gradient of
$\sigma$. The residual is evaluated at 2048 random collocation points, denser at short maturities and resampled every
100 steps.

**Training** has three stages:
1. The price network alone on the data and arbitrage terms (15,000 Adam steps, then L-BFGS). Applying Dupire's
   formula to this network gives the baseline **R0**.
2. Both networks on the full loss (15,000 Adam steps).
3. L-BFGS on the full loss.

Every stage keeps the checkpoint with the best validation error, as in the course labs. R0 gets the same optimiser
recipe as the PINN, so the only difference between them is the PDE term.

**Loss weights.** $\lambda_a=10$. We compared $\lambda_r\in\{0.1,1,10\}$ and $\lambda_s\in\{0,10^{-6},10^{-5},10^{-4}\}$
on validation data (Surface A, $\eta=0.5$, seed 0), never on the true $\sigma$. All twelve were within one standard
error of the best, so we took the simplest: $\lambda_r=1$ and $\lambda_s=0$. These are fixed for every experiment.

%% weak-form
### Weak forms of the PDE term

The two weak-form PINNs are the same as the PINN above (which we call **Strong**) with one change: the PDE term is
replaced by a residual that is integrated against test functions. The idea is that integrating by parts moves a
derivative off the price network, so the loss no longer needs $\partial_{yy}c$.

Write $a=\tfrac12\sigma^2$. As test functions we use 20 hat functions $\varphi_m(y)$ in strike, placed inside the
quoted band.

**WF (weak in strike).** Multiply (1) by $\varphi_m$, integrate over $y$ at a fixed $T$, and integrate the
$\partial_{yy}c$ term by parts once. The boundary term is zero because the hat is zero at its ends. The result is
$$R^{\rm WF}_m(T)=\int\partial_T c\,\varphi_m\,dy+\int\partial_y c\,\big[\partial_y a\,\varphi_m+a\,\varphi_m'+a\,\varphi_m\big]dy = 0 .$$
Dupire's equation is not in divergence form ($a$ multiplies $\partial_{yy}c$ from outside), which is why
$\partial_y a$ shows up.

**STWF (weak in strike and time).** Integrate $R^{\rm WF}_m$ over the window between two quoted maturities,
$[T_a,T_b]$. The time derivative then becomes a difference of prices at the two ends:
$$R^{\rm ST}_m=\frac1{T_b-T_a}\left\{\int\varphi_m\big[c(y,T_b)-c(y,T_a)\big]dy
+\int_{T_a}^{T_b}\!\!\int\partial_y c\,\big[\partial_y a\,\varphi_m+a\,\varphi_m'+a\,\varphi_m\big]dy\,dT\right\} = 0 .$$
Now the price network is only differentiated once, in $y$. The first window starts at $T=0$, where the exact payoff
is used.

The integrals are done with Gauss–Legendre quadrature. Both residuals are scaled to vol points like the strong one,
so $\lambda_r=1$ means the same thing for all three methods. We tested the residuals on the closed form of Surface A:
with the true $\sigma$ they are zero to quadrature accuracy, and with $\sigma$ off by 5% they are clearly not (the
test scripts are in `scripts/` in the repository). The same tuning as above gave $\lambda_r=1$, $\lambda_s=0$ for both.

Stage 1 does not involve the PDE, so WF and STWF start from the saved stage-1 network of the Strong run on the same
data. All three PINNs share stage 1 and differ only in the PDE term.

%% note-code-demo
This cell trains a short version of the Strong PINN on Surface A ($\eta=0.5$, seed 0), to show that the training works. The schedule is 10 times shorter than in the real runs (1,500 Adam steps per stage instead of 15,000), so it takes about a minute on a laptop and a few minutes on Colab. At the end it prints the $\sigma$ error and the repricing error of R0 and Strong. These numbers are for one seed and a short schedule, so they are not the same as in T1, and they are not used anywhere else.

%% code: demo
# demonstration training (runs in LOAD mode too): Surface A, eta = 0.5, seed 0
# the schedule is ~10 times shorter than the real runs: ~1 minute on a laptop, a few minutes on Colab
seed_everything(0)

# load the data set and shorten the training schedule
demo_data = load_dataset(ROOT / "data" / f"{dataset_name('A', 0.5, 21, 8, 0)}.npz")
demo_config = {**FROZEN_OVERRIDES, "seed": 0, "stage1_steps": 1500, "stage2_steps": 1500, "lbfgs_max_iterations": 100}

# train (stage 1 gives R0, stages 2 and 3 give the Strong PINN)
t_demo = time.perf_counter()
demo = train_pinn(demo_data, demo_config)

# evaluate both methods against the true sigma and print the errors
for method, sigma_fn, price_net in (("R0", r0_net_sigma(demo["stage1_net"]), demo["stage1_net"]),
                                    ("Strong", vol_net_sigma(demo["vol_net"]), demo["price_net"])):
    metrics = evaluate_method(sigma_fn, price_net, demo_data, surface_a_sigma)
    print(f"{method:6s}: sigma-RMSE {metrics['sigma_rmse']:.2f} vp, solver repricing (held-out strikes) "
          f"{metrics['reprice_test_strike_clean']:.3f} vp")
print(f"demonstration run: {time.perf_counter() - t_demo:.0f} s")

%% note-code-train
This cell retrains everything and only runs when `MODE = "TRAIN"`. In LOAD mode it does nothing. It makes the data sets if they are missing, runs the 50 R0 + Strong experiments and the 30 weak-form experiments, and collects the results into `results.csv`. Runs that are already saved are skipped, so it can be stopped and started again. The whole thing takes many hours on a laptop.

%% code: train
# TRAIN mode only: regenerate the data and retrain every run (many hours)
if MODE == "TRAIN":
    # make the data sets if they are not there
    if not any((ROOT / "data").glob("*.npz")):
        generate_all_datasets(ROOT / "data")
    torch.set_num_threads(3)  # the stored results were produced with 3 threads per run

    # R0 + Strong runs (skips runs that are already saved)
    for job in job_list():
        if not (ROOT / "results" / "phase3" / "runs" / f"{run_name(job)}.json").exists():
            run_experiment(job, ROOT)

    # WF and STWF runs, starting from the stage-1 networks saved above
    for job in phase5_jobs("sweep", ROOT):
        if not (ROOT / "results" / "phase5" / "runs" / f"{phase5_run_name(job)}.json").exists():
            run_phase5(job, ROOT)

    # collect everything into results/results.csv
    aggregate(ROOT)

%% experiments
## Experiments

**What we measure.** The evaluation region $\Omega_{\text{eval}}$ is the quoted region: $T\in[1/12,2]$ and
$z\in[-2.5,1.5]$, on a 100 × 100 grid. On it we compute:
1. The $\sigma$-RMSE and the max error against the true $\sigma$, in vol points.
2. The implied-vol RMSE on held-out quotes after repricing. Here the learned $\sigma$ is put into the Crank–Nicolson
   solver, and the prices that come out are compared with the clean held-out quotes.
3. The training time, with four runs in parallel on 3 CPU threads each.

Every number is a mean ± s.d. over seeds. The seed sets both the noise draw and the network initialisation. R0 and
the PINNs on the same seed see the same data, so we compare them with paired tests.

**The runs.**
- Main: Surfaces A and B at $\eta=0.5$, 5 seeds, for R0 and Strong.
- Noise sweep: Surface A at $\eta\in\{0,0.25,0.5,1\}$, 5 seeds, for R0 and Strong.
- Weak forms: WF and STWF on A at $\eta\in\{0,0.5\}$ and B at $\eta=0.5$, 5 seeds. This gives 15 data sets where
  all four methods can be compared. We did not run the weak forms on the rest of the noise sweep because of compute
  time (one STWF run takes ~35 minutes).
- We also ran R0 and Strong with fewer quotes (15 more runs: 5 smaller grids with 3 seeds each) and Strong with a
  smoothness prior (10 runs). They are not shown here but they are in `results.csv`. The main runs and the noise
  sweep give 25 R0/Strong pairs (A at $\eta=0.5$ is in both), so with the 15 sparse ones the pooled test below uses
  40 pairs.

%% note-code-load-results
This cell loads `results.csv`, which has one row per run and method, and prints how many rows each method has. Then it makes the main table (T1): the mean ± s.d. over 5 seeds of each error, for every method on both surfaces at $\eta=0.5$. The rows of the smoothness-prior variant are left out.

%% code: load results
# load the results of all runs
results = pd.read_csv(ROOT / "results" / "results.csv")
print(f"{len(results)} result rows; per method: {results['method'].value_counts().reindex(METHODS).to_dict()}")

# T1: the main table, without the smoothness-prior rows
t1 = t1_table(results)
t1 = t1[~t1["method"].str.contains("λ_s")]
display(Markdown("**T1. Main results** (η = 0.5, full grid, mean ± s.d. over 5 seeds; errors in vol points)"))
display(Markdown(to_markdown(t1)))

%% t1-text
T1 is the main result. The Strong PINN has a lower mean $\sigma$ error than R0 on both surfaces
(A: <<A_Strong_sig>> against <<A_R0_sig>> vp, B: <<B_Strong_sig>> against <<B_R0_sig>> vp). Its max error is about
half of R0's and it varies less between seeds. The weak forms land inside Strong's seed spread
(A: WF <<A_WF_sig>>, STWF <<A_STWF_sig>> vp). The repricing columns do not show the same advantage: on A the PINN reprices the
held-out quotes slightly worse than R0, and on B slightly better. We don't have a good explanation for why a better
$\sigma$ does not clearly reprice better. Arbitrage
violations are basically zero for every method.

%% note-code-paired-tests
This cell tests if Strong is really better than R0. Both methods ran on the same data sets, so we look at the difference Strong − R0 on each data set. T2 does a paired t-test in each setting separately, with 5 seeds each. T3 pools all 40 paired runs and uses the Wilcoxon and sign tests, which do not assume normal differences.

%% code: paired tests
# T2: paired differences Strong - R0 per setting (5 seeds each)
t2 = t2_paired(results)
t2 = t2[t2["comparison"] == "Strong − R0"]
display(Markdown("**T2. Strong − R0, paired over seeds** (negative = Strong is better)"))
display(Markdown(to_markdown(t2)))

# T3: the same comparison pooled over all 40 paired runs
display(Markdown("**T3. Strong − R0 pooled over all paired runs**"))
display(Markdown(to_markdown(pooled_paired(results))))

%% paired-text
T2 shows that in every setting Strong has the lower mean $\sigma$ error, but none of the 5-seed tests is significant.
The p-values go from <<p_A_eta1>> ($\eta=1$) to <<p_B_eta0.5>> (B). The spread between seeds, especially for R0, is
as large as the effect.

T3 pools all <<n_runs_default>> paired runs. Strong is better in <<pool_sig_wins>> of them, with a median difference
of <<pool_sig_diff>> vp (Wilcoxon p = <<pool_sig_wil>>). We decided to pool after seeing T2, and the pairs share
surfaces and noise draws, so this is moderate evidence and not proof. In the band just outside the quotes Strong is
better in <<pool_out_wins>> runs, but the errors there are several times larger for both methods. Nothing identifies
$\sigma$ out there, the PINN just extrapolates more calmly. On repricing the PINN is slightly worse: <<pool_rep_k_diff>> vp on held-out strikes (Wilcoxon p = <<pool_rep_k_wil>>)
and <<pool_rep_t_diff>> vp on the held-out maturity, where it is better in only <<pool_rep_t_wins>> runs (Wilcoxon
p = <<pool_rep_t_wil>>, sign test p = <<pool_rep_t_sign>>). The held-out maturity result is about as strong
statistically as the $\sigma$ result, in the other direction, and the same caveats about pooling apply. So we
take it as a small but real cost of the PINN.

%% note-code-f3
This cell plots what the recovered $\sigma$ looks like. F3 shows the true $\sigma$ and the error map of each method on both surfaces, for the median seed. F4 shows slices of $\sigma$ against moneyness at three maturities (3 months, 1 year, 2 years), with the mean over seeds and a min–max band for each method.

%% code: f3
# F3: the true sigma and the error map of each method (median seed)
plot_f3(f3_panels(ROOT, results), ROOT / "figures" / "F3_sigma_heatmaps.png")
display(Image(ROOT / "figures" / "F3_sigma_heatmaps.png", width=1000))

# F4: slices of sigma at 3 maturities
plot_f4(f4_slices(ROOT, (0.25, 1.0, 2.0)), (0.25, 1.0, 2.0), ROOT / "figures" / "F4_sigma_slices.png")
display(Image(ROOT / "figures" / "F4_sigma_slices.png", width=1000))

%% f3-text
F3 shows the true $\sigma$ and the error of each method for the median seed. The dots are the quotes and the dashed
lines bound $\Omega_{\text{eval}}$. Inside the quoted band all methods are mostly within a few vol points. The big
errors are at the downside edge and outside the band, where every method is extrapolating. R0's errors are larger and
more streaky. The three PINNs make errors of the same shape, which makes sense as they share the stage-1 price fit.

F4 shows slices at 3 months, 1 year and 2 years, with the mean and min–max band over 5 seeds. R0's bands flare at
the edges of the quoted range, which is where its large max errors come from. The PINNs miss too: they flatten the
downside wing of A at short maturities, and on B they have a bump that comes mostly from one bad seed.

%% note-code-sweeps
This cell plots how the errors change with the quote noise on Surface A (F5). The left panel is the $\sigma$ error and the right panel is the repricing error on held-out strikes. The points are means over 5 seeds with ±1 s.d. bars. The weak forms only have two noise levels because they were only run at $\eta=0$ and $0.5$.

%% code: sweeps
# F5: sigma error and repricing error against the noise level
plot_f5(f5_data(results), ROOT / "figures" / "F5_noise_sweep.png")
display(Image(ROOT / "figures" / "F5_noise_sweep.png", width=950))

%% sweeps-text
F5 shows how the methods get worse with noise. Both R0 and Strong degrade roughly linearly, and the gap between them
grows: at $\eta=1$ Strong has <<A_Strong_eta1_sig>> vp against <<A_R0_eta1_sig>> vp for R0. On clean data Strong
reaches <<A_Strong_eta0_sig>> vp. The weak forms (only run at $\eta=0$ and $0.5$) sit on top of Strong. The right
panel shows the repricing error, where the methods overlap.

%% note-code-weak-paired-tests
This cell tests the weak forms against Strong on the 15 data sets where all four methods ran. T2w compares the $\sigma$ error on the whole evaluation region and T2s only on short maturities (1 to 3 months), both with paired t-tests and the Holm correction. T3w pools the 15 data sets and uses the Wilcoxon and sign tests. F8 then plots the $\sigma$ error at each maturity.

%% code: weak paired tests
# T2w: WF and STWF against Strong on the whole evaluation region
display(Markdown("**T2w. WF and STWF against Strong: σ-RMSE on Ω_eval** (paired over 5 seeds, Holm-corrected over the 6 tests)"))
display(Markdown(to_markdown(weak_paired(results))))

# T2s: the same test on short maturities only
display(Markdown("**T2s. Short maturities only: σ-RMSE on T ∈ [1/12, 1/4]** (paired over 5 seeds, Holm-corrected over the 6 tests)"))
display(Markdown(to_markdown(short_maturity_paired(results))))

# T3w: pooled over the 15 data sets, keeping only the two sigma rows per comparison
t3w = weak_pooled(results)
t3w = t3w[t3w["metric"].isin(["σ-RMSE on Ω_eval", "σ-RMSE, T ∈ [1/12, 1/4]"])]
display(Markdown("**T3w. Pooled over the 15 data sets with all four methods**"))
display(Markdown(to_markdown(t3w)))

# F8: sigma error as a function of maturity
plot_f8(f8_data(pd.read_csv(ROOT / "results" / "phase6_profiles.csv")), ROOT / "figures" / "F8_sigma_error_by_maturity.png")
display(Image(ROOT / "figures" / "F8_sigma_error_by_maturity.png", width=1000))

%% weak-paired-text
**Do the weak forms help with noise?** We see no evidence that they do. In T2w every difference to Strong is within
±0.3 vp and every confidence interval contains zero (smallest corrected p = <<t2w_min_holm>>). The only difference
that stands out goes the wrong way: on clean data WF is slightly worse than Strong in all 5 seeds
(<<t2w_A_eta0_WF_Strong_diff>> vp). These tests were chosen before the weak-form runs were done.

**Does STWF help at short maturities?** Maybe a little. In T2s STWF has the lower error in 3 or 4 of the 5 seeds in
every setting, but nothing is significant after the correction (smallest p = <<t2s_min_holm>>). Pooled over the 15
data sets (T3w), STWF beats Strong in <<pool_STWF_Strong_sigma_rmse_short_wins>> with a median difference of
<<pool_STWF_Strong_sigma_rmse_short_diff>> vp (p = <<pool_STWF_Strong_sigma_rmse_short_wil>>), and beats WF in
<<pool_STWF_WF_sigma_rmse_short_wins>> (p = <<pool_STWF_WF_sigma_rmse_short_wil>>). The pooled tests are not
corrected for multiple testing, so we call this weak evidence of a gain of ~0.3 vp.

F8 shows the $\sigma$ error at each maturity. The shaded strip is below the first quoted maturity. On noisy A the
STWF curve is below the others only for maturities under ~3 months, which is where the gain above comes from. On
clean A it is lowest everywhere, and on B the three PINNs overlap. On A, R0 gets much worse at long maturities, where
the quotes are far apart in time.

%% note-code-runtime
This cell shows what each method costs. T6 gives the training time per run, split into stage 1 (shared by all methods) and the stages that are specific to the method, plus the time of one Adam step. F9 shows the same times as a bar chart.

%% code: runtime
# T6: training time per run, split into the shared stage 1 and the method-specific stages
display(Markdown("**T6. Training cost** (mean ± s.d. over the 15 data sets; 4 runs in parallel × 3 threads). "
                 "The last column was timed separately: one process alone on 8 threads."))
display(Markdown(to_markdown(runtime_table(results, adam_step_ms(ROOT)))))

# F9: the same as a bar chart
plot_f9(f9_data(results), ROOT / "figures" / "F9_runtime.png")
display(Image(ROOT / "figures" / "F9_runtime.png", width=700))

%% runtime-text
**What does each cost?** T6 and F9 give the training time per run, measured under the same load for all methods (four runs in parallel
on 3 threads each). The last column of T6 is a separate measurement: the time of one Adam step with nothing else
running, on 8 threads. Its ratios (about 2.5 and 4.9 times Strong) are close to the ratios of the full runs.
R0 takes <<min_R0>> min, Strong <<min_Strong>> min, WF <<min_WF>> min and STWF <<min_STWF>> min. So WF costs
<<ratio_WF>> times Strong and STWF <<ratio_STWF>> times. This makes sense: the strong residual needs derivatives at
2048 points per step, while the weak forms need quadrature over every hat function (~41,000 points for STWF).

We also checked how well each PINN satisfies the PDE pointwise. The weak forms leave a larger pointwise residual than
Strong in almost every run, without a worse $\sigma$. So a small pointwise residual does not tell us how good
$\sigma$ is.

%% summary
## Summary

**Answers to the questions.**
1. *Does the PDE constraint help?* On average yes, by 1 to 3 vp at 0.5 vp of noise (1.4 vp on A and 3.2 vp on B, T1). No single 5-seed test is
   significant, but pooled the PINN wins <<pool_sig_wins>> runs. The gain is mostly robustness: R0 has an error
   above 6 vp in <<frac_R0_above6>> % of runs and the PINN in <<frac_Strong_above6>> %. The PINN reprices
   held-out quotes slightly worse (<<pool_rep_t_diff>> vp on the held-out maturity, p = <<pool_rep_t_wil>>), so the
   PDE term acts like a regulariser for $\sigma$ and not like a better price fit.
2. *How do they degrade with noise?* Roughly linearly, and the PINN's advantage grows with the noise (F5).
3. *Do the weak forms help?* Not with noise, they are indistinguishable from Strong (T2w). There is weak evidence
   that STWF is ~0.3 vp better at short maturities (T2s, T3w, F8).
4. *What do they cost?* WF takes <<ratio_WF>> times and STWF <<ratio_STWF>> times the training time of Strong (T6).
   For this problem the weak forms were not worth the extra cost.

**Limitations.**
- $\sigma$ is not identified outside the quoted band. Any method just returns its prior there.
- We only used two synthetic surfaces, and the noise model is a simplification of real quotes.
- Five seeds give little power. Several differences look real but are not significant.
- The weak forms were only run on 15 data sets (time problem), and their settings were tuned on Surface A.
- We could not explain why the PINN's better $\sigma$ reprices slightly worse.

**Next steps.** Try STWF with more test functions in time, to see if the short-maturity gain grows. Then run the
methods on real option quotes (for example SPX).

%% references
## References

[1] B. Dupire, "Pricing with a smile," *Risk* 7(1), 18–20, 1994.

[2] M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural networks: a deep learning framework for
solving forward and inverse problems involving nonlinear partial differential equations," *Journal of Computational
Physics* 378, 686–707, 2019.

[3] Z. Wang, A. Shaa, N. Privault and C. Guet, "Deep self-consistent learning of local volatility," *Journal of
Computational Finance*. arXiv:2201.07880.

[4] E. Kharazmi, Z. Zhang and G. E. Karniadakis, "hp-VPINNs: variational physics-informed neural networks with domain
decomposition," *Computer Methods in Applied Mechanics and Engineering* 374, 113547, 2021.

[5] D. Brigo and F. Mercurio, "Lognormal-mixture dynamics and calibration to market volatility smiles,"
*International Journal of Theoretical and Applied Finance* 5(4), 2002.

[6] A. Paszke et al., "PyTorch: an imperative style, high-performance deep learning library," *NeurIPS* 32, 2019.

Libraries: NumPy, SciPy, pandas, Matplotlib and PyTorch [6]. The training and checkpointing conventions follow the
SIR PINN tutorial of PHY 4936.

%% ai-disclosure
## AI-usage

I'm currently taking a class in financial math and saw options as a cool possible realm to do a project in. I settled on trying to use PINNs as a better way to calculate Local Volatility from Dupire's Equation, and after doing some more research into PINNs and whatnot I also thought it would be cool to try different weak forms of the equation to see if they work better. After coming up with the general idea I used claude to help me:
- formalize it,
- make a plan (i.e. what data to use, how to generate the data, etc)
- execute the plan (mainly coding),
- write better - for all of the writing (except for this cell) I would write down what I would put and then have claude clean it up and make it more professional (I told it like a research paper, though I had to reel it in a couple times because the length was getting excessive).

Naturally as I began the project, my plan, ideas, and approach changed a lot. So, claude was a big help in sniffing out any problems with my logic, ideas, and avoiding any catastrophic mistakes.
