%% title
# Recovering Local Volatility with Physics-Informed Neural Networks

**Freddy** · PHY 4936 *Machine Learning in Physics* (H. Prosper) · December 2026

> **Draft status.** This text was drafted with AI assistance from the project's working notes (see the AI-usage
> disclosure at the end) and is to be revised into the author's own words before submission. Every number in the
> text is generated from `results/results.csv` when the notebook is built, so text and tables agree.

%% abstract
## Abstract

Local volatility $\sigma(K,T)$ is the one function that reproduces every European option price, but recovering it
from quotes is ill-posed: Dupire's formula needs a time derivative and a second strike derivative of noisy, discrete
prices. This notebook trains a strong-form inverse physics-informed neural network (PINN), a price network and a
bounded volatility network coupled through the Dupire PDE, and compares it with the classical "fit, then
differentiate" baseline (R0), which applies Dupire's formula to the same price network trained without the PDE.
Both are judged against the known truth on two synthetic surfaces (a lognormal mixture with a closed form, and an
equity skew priced with our own Crank–Nicolson solver), with a noise / bid–ask / tick model, noise and sparsity
sweeps, and paired seeds. At 0.5 vol points (vp) of quote noise, the PINN's $\sigma$-RMSE in the quoted region is
<<A_Strong_sig>> ± <<A_Strong_sig_sd>> vp against <<A_R0_sig>> ± <<A_R0_sig_sd>> vp for R0 on Surface A, and
<<B_Strong_sig>> ± <<B_Strong_sig_sd>> against <<B_R0_sig>> ± <<B_R0_sig_sd>> vp on Surface B (5 seeds). No single
5-seed comparison is statistically significant. Pooled over all <<n_runs_default>> paired runs, the PINN is better in
<<pool_sig_wins>> (Wilcoxon p = <<pool_sig_wil>>; exploratory), and the gain is mainly robustness, with fewer blow-ups
at the edges of the data. Repricing held-out quotes with the solver does *not* favour the PINN. In these experiments
the PDE acts as a physically motivated regulariser for $\sigma$, not as a better price interpolator. Two weak-form
variants, which test the Dupire residual against hat functions in strike (WF) or in strike and time (STWF), are no
more accurate than the strong form under noise (smallest Holm-corrected p = <<t2w_min_holm>>, 15 paired data sets).
STWF shows weak evidence of a small gain at short maturities, about 0.3 vp, and costs about <<ratio_STWF>> times the
strong form's training time.

%% intro
## Introduction

**Local volatility.** In the local-volatility model the stock follows the risk-neutral SDE
$dS_t/S_t = (r-q)\,dt + \sigma(S_t,t)\,dW_t$: the volatility is a deterministic function of the stock level and of
time. It is the simplest model that reproduces *every* quoted European option price at once, and it is the
workhorse for pricing exotic options consistently with the vanilla market. Implied volatility $\Sigma(K,T)$, the
number quoted by traders, is a per-option convention; local volatility $\sigma(K,T)$ is the single function behind
all of them, and is roughly an average of local vol along the paths from $S_0$ to $K$ (so local smiles are steeper
than implied ones).

**Dupire's equation.** Dupire showed that the call prices $C(K,T)$, as a function of strike and maturity for today's
spot, solve the *forward* PDE
$$\partial_T C = \tfrac12\sigma^2(K,T)\,K^2\,\partial_{KK}C - (r-q)K\,\partial_K C - qC,\qquad C(K,0)=(S_0-K)^+ .$$
For a physicist: by Breeden–Litzenberger, $\partial_{KK}C = e^{-rT}p_T(K)$ is the risk-neutral density of $S_T$,
and Dupire's equation is the Fokker–Planck (Kolmogorov forward) equation for that density, integrated twice in $K$.
With the log-forward-moneyness $y=\ln(K/F(T))$, $F(T)=S_0e^{(r-q)T}$, and the normalised price
$c = C/(S_0e^{-qT})$, the rates drop out entirely:
$$\partial_T c = \tfrac12\sigma^2(y,T)\,\big(\partial_{yy}c - \partial_y c\big),\qquad c(y,0)=(1-e^y)^+ . \tag{1}$$
All work below is in these coordinates.

**Why the inverse problem is hard.** Inverting (1) gives Dupire's formula
$\sigma^2 = 2\,\partial_T c / (\partial_{yy}c - \partial_y c)$. Three things make it ill-posed:
1. *Noise amplification*: $\sigma$ depends on a time derivative and a second strike derivative of noisy, discretely
   quoted prices.
2. *No information without probability mass*: $\partial_{yy}c-\partial_yc = e^y p_Y(y)$ vanishes in the wings, so
   prices there barely depend on $\sigma$ and it is not identified.
3. *Finite data*: a few maturities and strikes; between them the answer is decided by regularisation.

**Physics-informed neural networks.** A PINN represents the solution by a network, takes its derivatives by
automatic differentiation and penalises the PDE residual at collocation points. In the *inverse* form used here, a
second network represents the unknown coefficient $\sigma(y,T)$, both are trained jointly against the quotes, and
the PDE couples them and acts as a regulariser.

**Related work and contribution.** Learning local volatility with neural networks and Dupire-based penalties is not
new: Chataigner, Crépey and Dixon [5] and its shape-constrained follow-up [6]; Wang, Shaa, Privault and Guet [19]
train a price network and a volatility network jointly against the Dupire PDE (essentially the strong-form inverse
PINN used here); Bae, Kang and Lee [2] use a PINN for prices and the local-vol surface. The contribution of this
notebook is a **controlled synthetic study** of the strong-form inverse PINN against the "fit, then differentiate"
baseline: two surfaces with known truth, a realistic noise / bid–ask / tick model, noise and sparsity sweeps with
paired seeds, and an evaluation that reprices with an independent finite-difference solver. As an extension, the
same comparison is run for two weak forms of the PDE residual.

**Research questions.**
1. Does the PDE constraint recover $\sigma$ better than differentiating a fitted price surface (R0)?
2. How do both degrade with quote noise and with fewer quotes?
3. Where is $\sigma$ identified, and does held-out price error tell us how good the recovered $\sigma$ is?
4. Extension A, weak forms: (i) does integrating the residual against test functions help with noise? (ii) does a
   space-time weak form help at short maturities, where quotes are sparse and $\sigma$ changes fastest? (iii) what
   does each cost?

%% setup
## Set-up

`MODE = "LOAD"` (default) regenerates every figure and table from the saved data, models and results in a few
minutes, and still runs one short demonstration training. `MODE = "TRAIN"` regenerates the data and retrains all
50 strong-form runs (about 7 hours on a laptop CPU in one process) and the 30 weak-form runs (an estimated 5–8 more
hours; they took 2.7 hours with four runs in parallel).

%% code: config
MODE = "LOAD"  # "LOAD" or "TRAIN"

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

ROOT = Path.cwd()
torch.set_default_dtype(torch.float64)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
      f"Matplotlib {matplotlib.__version__}, pandas {pd.__version__}, PyTorch {torch.__version__}")
print(f"Hardware: {platform.machine()} {platform.processor() or ''}, {os.cpu_count()} logical CPUs, "
      f"CUDA available: {torch.cuda.is_available()}")
print("Bit-for-bit reproducibility holds only on the same machine and thread count (runs used 3 torch threads).")

%% code: artifacts
# Artifacts (data sets, trained weights, results.csv): one zip on the project's GitHub release, checked by SHA-256.
# In LOAD mode it is downloaded and unpacked next to this notebook unless the files are already there.
import hashlib
import urllib.request
import zipfile

ARTIFACT_URL = "<<artifact_url>>"
ARTIFACT_SHA256 = "<<artifact_sha256>>"
required = [ROOT / "data", ROOT / "models" / "phase3", ROOT / "models" / "phase5", ROOT / "results" / "results.csv",
            ROOT / "results" / "phase3" / "runs", ROOT / "results" / "phase5_frozen_config.json",
            ROOT / "results" / "phase5_checks.json", ROOT / "results" / "phase6_profiles.csv"]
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
if MODE == "LOAD":
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"LOAD mode needs the project artifacts; missing: {missing}")
(ROOT / "figures").mkdir(exist_ok=True)

%% code-header
## Code

The project code lives in a small package (`lvpinn/`) during development and is inlined below, one cell per module,
in dependency order. Scroll past it on a first reading: the results start in *Experiments*.

%% module:black_scholes
%% module:surfaces
%% module:solver
%% module:monte_carlo
%% module:data_generation
%% module:pinn
%% module:weak_form
%% module:training
%% module:evaluation
%% module:experiments
%% module:analysis
%% module:plotting

%% dataset
## Dataset Description

All data are synthetic, so the true $\sigma$ is known and the methods are judged against it, not against another
estimator.

**Surface A: two-component lognormal mixture** (Brigo–Mercurio [4]): weights $(0.7,0.3)$, component vols
$(0.15,0.40)$. Price and local vol are both closed form:
$c=\sum_i\lambda_i c_{BS}(y,T;\sigma_i)$ and
$\sigma^2 = \sum_i\lambda_i\sigma_i^2 n_i / \sum_i \lambda_i n_i$ with $n_i$ the normal density of
$\mathcal N(-\sigma_i^2T/2,\sigma_i^2T)$ at $y$. Local vol is about 0.20 at the money and 0.37–0.39 in the
quoted wings. A caveat found in Phase 1: Surface A is almost a *static* smile in standardised moneyness (its implied
vol at fixed $z$ changes by less than 0.1 vol points between 1 month and 2 years), so only Surface B tests a genuine
term structure.

**Surface B: parametric equity skew**, no closed form:
$\sigma(y,T)=\sigma_0\big(1-\beta\tanh\tfrac y\ell+\delta\tanh^2\tfrac y\ell\big)\big(1+\gamma e^{-T/\tau}\big)$
with $\sigma_0=0.20$, $\beta=0.5$, $\ell=0.25$, $\gamma=0.3$, $\tau=0.5$, $\delta=0.3$: a steep downside skew,
stronger at short maturities.

**Pricer and its validation.** Prices for B come from a Crank–Nicolson solver for (1) on $y\in[-3,3]$ with a
Rannacher start (4 implicit half-steps), Richardson-extrapolated from $(n_y,\Delta T)=(2401,1/2000)$ and
$(4801,1/4000)$, accurate to about $10^{-8}$ in $c$. The solver converges at order 2.00 against the Surface A closed
form (started past A's singular initial layer), and agrees with an independent antithetic Monte Carlo for Surface B
on 168 of 168 quotes within 3 standard errors ($10^6$ paths). The cell below re-runs two of the checks; the
results of all of them are in `results/phase1_checks.json`.

**Quote grid, noise and splits.** $S_0=100$, $r=3\%$, $q=1\%$ (they cancel in (1) but exercise the data
transformation). Eight maturities $T\in\{1,2,3,6,9,12,18,24\}$ months, 21 strikes per maturity equally spaced in
$z=y/(0.2\sqrt T)\in[-2.5,1.5]$. Noise is added to the *implied vol* of each quote,
$\varepsilon\sim\mathcal N(0,\eta^2(1+0.5|z|)^2)$ with $\eta\in\{0,0.25,0.5,1\}$ vol points, because market errors are
roughly constant in vol units and wider in the wings; prices are then rounded to a 0.01 tick (not for $\eta=0$).
One noise draw per (surface, seed) is shared by all noise and sparsity levels, so sweeps are paired. Test set: every
4th strike at all maturities plus the whole 9-month slice (identical in every file); 15% of the rest is validation
(used only for early stopping and the Phase 2 hyperparameter choice). Sparsity levels: 21, 11 or 6 strikes per
slice and 8 or 4 maturities. All 240 files are in `data/`.

%% code: data checks
# Two of the Phase 1 checks, re-run here (the rest are stored in results/phase1_checks.json)
rng = np.random.default_rng(0)
T_check = rng.uniform(0.1, 2.0, 20)
y_check = 0.2 * np.sqrt(T_check) * rng.uniform(-2.5, 1.5, 20)
h = 1e-4
c_T = (surface_a_price(y_check, T_check + h) - surface_a_price(y_check, T_check - h)) / (2 * h)
c_y = (surface_a_price(y_check + h, T_check) - surface_a_price(y_check - h, T_check)) / (2 * h)
c_yy = (surface_a_price(y_check + h, T_check) - 2 * surface_a_price(y_check, T_check)
        + surface_a_price(y_check - h, T_check)) / h**2
residual = c_T - 0.5 * surface_a_sigma(y_check, T_check) ** 2 * (c_yy - c_y)
print(f"Dupire residual of the Surface A closed form: max |residual| = {np.abs(residual).max():.1e} "
      f"(max |c_T| = {np.abs(c_T).max():.2f}; finite-difference error level)")

solver = DupireCNSolver(n_y=1201)
T_start = 1.0 / 52.0  # past Surface A's singular layer at T -> 0, where the scheme is cleanly 2nd order
solution = solver.solve(surface_a_sigma, MATURITIES, dT=1.0 / 1000.0, n_rannacher=0,
                        T_start=T_start, c_start=surface_a_price(solver.y, T_start))
grid = full_grid()
error = solver.evaluate(solution, MATURITIES, grid["y"], grid["T"]) - surface_a_price(grid["y"], grid["T"])
print(f"Crank–Nicolson vs closed form (Surface A, n_y = 1201, dT = 1/1000): max |error| = {np.abs(error).max():.1e} in c")

stored = json.loads((ROOT / "results" / "phase1_checks.json").read_text())
print(f"Stored: Monte Carlo vs solver, Surface B: {stored['mc_vs_solver_B']['frac_within_3se']:.0%} of "
      f"{stored['mc_vs_solver_B']['n_quotes']} quotes within 3 SE; observed solver orders "
      f"{[round(r['observed_order'], 3) for r in stored['solver_A_from_T0_1_52'] if r['observed_order']]}")

%% code: data figures
datasets_clean = {s: load_dataset(ROOT / "data" / f"{dataset_name(s, 0.0, 21, 8, 0)}.npz") for s in ("A", "B")}
plot_f1(datasets_clean, ROOT / "figures" / "F1_true_local_vol.png")
for surface in ("A", "B"):
    noisy = load_dataset(ROOT / "data" / f"{dataset_name(surface, 1.0, 21, 8, 0)}.npz")
    plot_f2(datasets_clean[surface], noisy, surface, 1.0, ROOT / "figures" / f"F2_smiles_{surface}.png")
display(Image(ROOT / "figures" / "F1_true_local_vol.png", width=900))
display(Image(ROOT / "figures" / "F2_smiles_B.png", width=900))

%% data-figures-text
**F1** shows the true local-vol surfaces with the quotes; the dashed lines mark the quoted band, which widens like
$\sqrt T$. **F2** shows Surface B's implied-vol smiles, clean against the $\eta=1$ stress-test quotes with their
half-spread bars: the noise is visibly larger in the wings, as designed.

%% model
## Model Description

**Price network with the payoff built in.** $c_\theta(y,T) = c_{BS}(y,T;\bar\sigma) + \sqrt T\,N_\theta(\hat z,\hat\tau)$,
where $\bar\sigma$ is the at-the-money implied vol of the shortest training maturity and $N_\theta$ is an MLP
(4 hidden layers × 64, tanh). The Black–Scholes term carries the exact payoff kink, so the initial condition holds
exactly with no loss term (the same idea as the theory-of-connections ansatz used for the SIR PINN in the course
labs). The last layer of $N_\theta$ is zero-initialised, so training starts at $c_{BS}(\bar\sigma)$.

**Volatility network with hard bounds.** $\sigma_\vartheta = 0.05 + 0.95\,\mathrm{sigmoid}(M_\vartheta(\hat z,\hat\tau))$,
$M_\vartheta$ an MLP (3 × 32, tanh), initialised to the constant $\bar\sigma$. The bounds keep $\sigma$ finite where the
data cannot pin it down.

**Inputs.** $\hat z = z/2.5$ with $z = y/(0.2\sqrt T)$, and $\hat\tau = 2\sqrt{T/2}-1$. The plan's original input $y$
failed: at $T=1/12$ every quote sits in $|y|<0.15$, too small a scale for a smooth tanh network (train IV-RMSE
stuck at 0.82 vol points on clean data, against 0.036 with $z$ and the zero-initialised last layer).

**Loss** (every term in vol points, so a weight of 1 means "one vol point of this costs as much as one vol point of
data misfit"):
$$\mathcal L = \underbrace{\tfrac1{N_d}\textstyle\sum_i\Big(100\,\tfrac{c_\theta(y_i,T_i)-c_i}{\max(\mathrm{vega}_i,\nu_0)}\Big)^2}_{\text{data}}
+ \lambda_r\underbrace{\tfrac1{N_r}\textstyle\sum_j\big(100\sqrt{2\pi T_j}\,R_j\big)^2}_{\text{PDE}}
+ \lambda_a\,\mathcal L_{\text{arb}} + \lambda_s\,\mathcal L_{\text{smooth}},$$
with residual $R=\partial_Tc_\theta-\tfrac12\sigma_\vartheta^2(\partial_{yy}c_\theta-\partial_yc_\theta)$. Dividing by vega turns
a price error into an implied-vol error; the factor $\sqrt{2\pi T}$ converts the residual into the vol error it
implies at the money. $\mathcal L_{\text{arb}}$ penalises calendar ($\partial_Tc<0$) and butterfly
($\partial_{yy}c-\partial_yc<0$) arbitrage; $\mathcal L_{\text{smooth}}$ is the mean squared gradient of $100\sigma$.

**Collocation.** 2048 points per step, $T=T_{\min}+(T_{\max}-T_{\min})u^2$ with $T_{\min}=1/52$ (denser at short
maturities), $z\sim U(-3,2)$ (a band slightly wider than the quotes), resampled every 100 steps.

**Training.** Stage 1: the price network alone on data + arbitrage terms (15,000 Adam steps, cosine decay from
$10^{-3}$ to $10^{-5}$, then L-BFGS). Dupire's formula applied to this network is the baseline **R0** ("fit, then
differentiate"). Stage 2: both networks on the full loss (15,000 Adam steps, cosine decay). Stage 3: L-BFGS on a
frozen set of 4096 collocation points. Every stage keeps its best-validation checkpoint, as in the course labs.
R0 gets exactly the same optimiser recipe as the PINN, so the comparison isolates the PDE term.

**Hyperparameters.** $\lambda_a=10$. $\lambda_r\in\{0.1,1,10\}$ and $\lambda_s\in\{0,10^{-6},10^{-5},10^{-4}\}$ were
compared on validation data (Surface A, $\eta=0.5$, seed 0), never on the true $\sigma$. All twelve were within one
standard error of the best (17 validation quotes cannot discriminate), so the one-standard-error rule picked the
simplest: **$\lambda_r=1$, $\lambda_s=0$**, frozen for every experiment. An ablation below turns the smoothness prior
on ($\lambda_s=10^{-5}$, the raw validation arg-min).

%% weak-form
### Weak-form residuals (Extension A)

The two weak-form PINNs, **WF** and **STWF**, are the strong-form PINN with one change: the PDE term of the loss is
replaced by the mean square of the tested residuals derived below. Everything else is identical: the networks,
inputs, data, arbitrage and smoothness terms (still on the strong collocation points), schedule, checkpointing and
$\lambda_r=1,\ \lambda_s=0$. Implementation details are at the end of this section.

Write $a(y,T)=\tfrac12\sigma^2(y,T)$, so that (1) reads $\partial_T c = a\,(\partial_{yy}c-\partial_y c)$.

**What changes compared with $u_t=(D u_x)_x$.**
1. **Dupire is not in divergence form.** $a$ multiplies $\partial_{yy}c$ from outside, so integration by parts puts
   the derivative on the product $a\varphi$, not on $\varphi$ alone, and $\partial_y a=\sigma\,\partial_y\sigma$ appears.
2. **There is an extra first-order term** $-a\,\partial_y c$, which needs no integration by parts.
3. **$\sigma$ depends on $T$,** so in the space-time version it stays inside the time integral.
4. **The integrals are taken over the price network $c_\theta$.** With only 8 maturities, a data-direct weak form
   would not work.

**Test functions.** At each $T$, use $M=20$ hat functions
$$\varphi_m(y)=\max\!\Big(0,\,1-\frac{|y-y_m|}{h}\Big),$$
with equally spaced centres. The half-width is $h=1.5\,\Delta y_c$, and every support $[y_m-h,\,y_m+h]$ lies inside
the quoted band $[y_{\rm lo},y_{\rm hi}]=0.2\sqrt T\,[-2.5,\,1.5]$. These conditions fix the spacing at
$\Delta y_c=(y_{\rm hi}-y_{\rm lo})/(M+2)$, with centres $y_m=y_{\rm lo}+h+(m-1)\Delta y_c$ for $m=1,\dots,M$.

#### y-only weak form (WF)

*Multiply and integrate.* Multiply (1) by $\varphi_m$ and integrate over its support $I_m$ at fixed $T$:
$$\int_{I_m}\partial_T c\,\varphi_m\,dy \;=\; \int_{I_m} a\,\varphi_m\,\partial_{yy}c\,dy \;-\; \int_{I_m} a\,\varphi_m\,\partial_y c\,dy .$$

*Integrate by parts once, in the $\partial_{yy}c$ term only.* Take $u=a\varphi_m$ and $dv=\partial_{yy}c\,dy$:
$$\int_{I_m} a\varphi_m\,\partial_{yy}c\,dy=\Big[a\,\varphi_m\,\partial_y c\Big]_{y_m-h}^{y_m+h}-\int_{I_m}\partial_y(a\varphi_m)\,\partial_y c\,dy,
\qquad \partial_y(a\varphi_m)=\partial_y a\,\varphi_m+a\,\varphi_m' .$$

*Why the boundary term vanishes.* $\varphi_m(y_m\pm h)=0$, so the bracket is zero for any $a$ and $c$. $\varphi_m'$
jumps at the peak $y_m$, but that causes no trouble. Integrating by parts on each half separately produces two
extra terms at $y_m$, and they cancel, because $a\,\varphi_m\,\partial_y c$ is continuous there. Only the continuity
of $\varphi_m$ and its zeros at the ends of its support are used.

*Result.* No $\partial_{yy}c$ is left:
$$\boxed{\,R^{\rm WF}_m(T)=\int_{I_m}\partial_T c\,\varphi_m\,dy\;+\;\int_{I_m}\partial_y c\,\Big[\partial_y a\,\varphi_m+a\,\varphi_m'+a\,\varphi_m\Big]dy\;=\;0\,}$$
Here $\varphi_m'=+1/h$ on the left half of the support and $-1/h$ on the right half.

*Quadrature.* Use Gauss–Legendre on each half of the hat, split at the peak (4 nodes per half in training). On each
half $\varphi_m$ is linear and $\varphi_m'$ is constant, so the integrand is smooth.

*Why only once.* A second integration by parts would remove $\partial_y c$ as well. But it would put
$\partial_{yy}(a\varphi_m)$ on the test side, which needs $C^1$ test functions and $\partial_{yy}\sigma$. That makes
the badly identified $\sigma$ rougher still.

#### Space-time weak form (STWF)

*Windows.* Use the windows between consecutive quoted maturities, $[T_k,T_{k+1}]$, plus the first window
$[0,T_1]$. Within a window the hats are held **fixed**: they are placed in the quoted band at the window's shorter
maturity, and for the first window at $T_1$. Because $\varphi_m$ does not depend on $T$, there is no
$\iint c\,\partial_T\varphi_m$ term.

*Integrate over $T$.* Integrate $R^{\rm WF}_m(T)$ over $[T_a,T_b]$. The fundamental theorem of calculus turns the
time-derivative term into the difference of two $y$-integrals at the ends of the window. Scaling by
$1/\tau$, $\tau=T_b-T_a$, gives
$$\boxed{\,R^{\rm ST}_m=\frac1\tau\left\{\int_{I_m}\varphi_m(y)\big[c(y,T_b)-c(y,T_a)\big]dy
+\int_{T_a}^{T_b}\!\!\int_{I_m}\partial_y c\,\Big[\partial_y a\,\varphi_m+a\,\varphi_m'+a\,\varphi_m\Big]dy\,dT\right\}=0\,}$$
In this residual, $c$ is differentiated only once, in $y$; it has no $\partial_T c$ and no $\partial_{yy}c$.

*The $T=0$ kink.* In the first window, $c(y,0)=(1-e^y)^+$ is the exact payoff. Integrate it against the hat by
Gauss–Legendre, with the nodes split at $y=0$ as well as at the peak. Inside the window only $\partial_y c$ appears.
It stays bounded as $T\to0$ (it tends to $-e^y\,\mathbf 1_{y<0}$), unlike $\partial_{yy}c$ and $\partial_T c$, which
grow like $T^{-1/2}$ at the money. So the STWF uses the exact initial condition and needs no cutoff $T_{\min}$.

*Time quadrature.* Use Gauss–Legendre in $T$ as a tensor product with the $y$-nodes (8 × 8 per hat half in training).
In the first window, substitute $T=s^2$ to cluster the nodes near zero.

#### Checks of the derivation (Phase 4, closed-form Surface A, float64, NumPy)

| check | result |
|---|---|
| **Truth test, WF:** true $c$ and $\sigma$, 20 hats at $T=1/12,\,0.5,\,2$ | $\max\lvert R^{\rm WF}\rvert \le 4\times10^{-12}$ |
| Same, with $\sigma\times1.05$ | $\approx 2.5\times10^{-4}$, clearly non-zero |
| **Truth test, STWF:** the 7 windows $[T_k,T_{k+1}]$ | $\le 9\times10^{-13}$; with $\sigma\times1.05$: $\approx 2\times10^{-4}$ |
| **Truth test, STWF, first window** $[0,1/12]$ | $1.7\times10^{-5}$ with 8×8 nodes; $3\times10^{-8}$ with the $y$-split at 0 and 32×32 nodes |
| **Equivalence:** $\int R^{\rm strong}\varphi_m\,dy$ against $R^{\rm WF}_m$, for a $\sigma$ that does *not* solve the PDE (residuals up to $10^{-3}$) | agree to $1\times10^{-13}$ |
| **Quadrature convergence,** WF truth test at $T=1/12$, 4 → 8 → 16 nodes | $1.5\times10^{-10}$ → $4\times10^{-12}$ → $4\times10^{-12}$ (plateau) |

**The first window is the one weak spot.** $\partial_y c$ is bounded there but not smooth: as $T\to0$ it steepens
into a step at $y=0$ of width about $\sigma\sqrt T$, so the quadrature converges slowly. With 8×8 nodes, the error in
the truth residual is about 4 % of the signal from a 5 % change in $\sigma$. The window therefore needs the
$y$-split at 0 and about 32 nodes in each direction. The claim that the first window is "smooth because only
$\partial_y c$ appears" is too optimistic.

#### Implementation used in training
- **Scaling to vol points.** Each residual is converted to the vol error it implies, like the strong residual:
  $R^{\rm WF}_m$ is multiplied by $100\sqrt{2\pi T}/h$ (a $\varphi$-weighted mean of $R$, since $\int\varphi_m=h$), and
  $R^{\rm ST}_m$ by $100\sqrt{2\pi}\,\tfrac12(\sqrt{T_a}+\sqrt{T_b})/h$. With the true price and $\sigma$ + 1 vp, all
  three residual families then read about −1.1 vp at the money, so $\lambda_r=1$ means the same for every method.
- **Sampling.** WF uses 64 maturities per Adam step from the same $u^2$ map as the collocation points, resampled
  every 100 steps (128, frozen, for L-BFGS). STWF uses a fixed quadrature: 7 windows on the full grid (the held-out
  maturity is not a window edge), 20 hats each, 8 × 8 nodes per hat half and 16 × 16 in the first window, 40 960
  points in all.
- **Node counts** were chosen so that the quadrature error is below 1 % of the signal on the closed form. On
  trained networks it is at most 0.03 vp of residual (median 0.0003 vp), far below the $\sigma$ errors compared below.
- **Stage 1 is shared.** It does not involve the PDE, so WF and STWF start from the saved stage-1 network of the
  strong-form run on the same data set. All three PINNs therefore share stage 1, and the comparison is paired up to
  the residual. Re-running the strong form from the saved stage 1 reproduces it bit for bit.
- **Tuning.** The same 12-point $(\lambda_r,\lambda_s)$ grid and one-standard-error rule as for the strong form gave the
  same $\lambda_r=1,\ \lambda_s=0$ for both weak forms. Again all twelve configurations were within one standard error.
- **What is not removed.** The arbitrage penalty needs $\partial_{yy}c$, so the weak-form PINNs avoid second derivatives
  in the PDE residual only, not in training altogether.

The cell below runs the training code's own residuals on the closed-form surface: the truth residual must vanish to
quadrature accuracy, a 5 % change in $\sigma$ must show up at about 1 vp, and a constant-vol Black–Scholes surface must
give zero.

%% code: weak-form checks
# Weak-form test cell: the residuals used in training (WFQuadrature / STWFQuadrature with the frozen node counts),
# evaluated on the closed-form Surface A (a lognormal mixture), whose true sigma solves Dupire exactly.
def surface_a_price_torch(y: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    return sum(float(weight) * c_bs_torch(y, T, float(vol)) for weight, vol in zip(MIX_WEIGHTS, MIX_VOLS))


def surface_a_sigma_torch(y: torch.Tensor, T: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    log_terms = [np.log(weight) - (y + 0.5 * vol**2 * T) ** 2 / (2 * vol**2 * T) - 0.5 * torch.log(2 * np.pi * vol**2 * T)
                 for weight, vol in zip(MIX_WEIGHTS, MIX_VOLS)]
    posterior = torch.softmax(torch.stack(log_terms), dim=0)
    return scale * torch.sqrt(sum(float(vol) ** 2 * posterior[i] for i, vol in enumerate(MIX_VOLS)))


def max_abs_vp(residuals: torch.Tensor) -> float:
    return float(residuals.detach().abs().max())


bumped_sigma = lambda y, T: surface_a_sigma_torch(y, T, 1.05)  # noqa: E731
flat_price, flat_sigma = (lambda y, T: c_bs_torch(y, T, 0.2)), (lambda y, T: 0.2 + 0.0 * y)  # noqa: E731
pool_maturities = np.delete(MATURITIES, TEST_MATURITY_INDEX)
wf_quad = WFQuadrature((-2.5, 1.5), n_per_half=DEFAULT_CONFIG["wf_n_per_half"])
stwf_quad = STWFQuadrature(pool_maturities, (-2.5, 1.5), n_y=DEFAULT_CONFIG["stwf_n_y"], n_t=DEFAULT_CONFIG["stwf_n_t"],
                           n_y_first=DEFAULT_CONFIG["stwf_n_y_first"], n_t_first=DEFAULT_CONFIG["stwf_n_t_first"])
T_check = torch.tensor([1 / 52, 1 / 12, 0.5, 2.0])
rows = [
    ("WF, 4 maturities × 20 hats", wf_residuals(surface_a_price_torch, surface_a_sigma_torch, T_check, wf_quad),
     wf_residuals(surface_a_price_torch, bumped_sigma, T_check, wf_quad), wf_residuals(flat_price, flat_sigma, T_check, wf_quad)),
    ("STWF, first window [0, 1/12]", *(stwf_residuals(p, s, stwf_quad)[0] for p, s in
     ((surface_a_price_torch, surface_a_sigma_torch), (surface_a_price_torch, bumped_sigma), (flat_price, flat_sigma)))),
    ("STWF, later windows", *(stwf_residuals(p, s, stwf_quad)[1:] for p, s in
     ((surface_a_price_torch, surface_a_sigma_torch), (surface_a_price_torch, bumped_sigma), (flat_price, flat_sigma)))),
]
print(f"{'residual family':30s} {'truth':>9s} {'sigma x 1.05':>13s} {'constant vol':>13s}   (max |R| in vol points)")
for label, truth, bumped, constant in rows:
    print(f"{label:30s} {max_abs_vp(truth):9.1e} {max_abs_vp(bumped):13.2f} {max_abs_vp(constant):13.1e}")

%% code: demo
# Demonstration training (always runs, also in LOAD mode): Surface A, eta = 0.5, seed 0, with a schedule about
# ten times shorter than the real runs, so it takes a minute or two. Not used in any result below.
seed_everything(0)
demo_data = load_dataset(ROOT / "data" / f"{dataset_name('A', 0.5, 21, 8, 0)}.npz")
demo_config = {**FROZEN_OVERRIDES, "seed": 0, "stage1_steps": 1500, "stage2_steps": 1500, "lbfgs_max_iterations": 100}
t_demo = time.perf_counter()
demo = train_pinn(demo_data, demo_config)
for method, sigma_fn, price_net in (("R0", r0_net_sigma(demo["stage1_net"]), demo["stage1_net"]),
                                    ("Strong", vol_net_sigma(demo["vol_net"]), demo["price_net"])):
    metrics = evaluate_method(sigma_fn, price_net, demo_data, surface_a_sigma)
    print(f"{method:6s}: sigma-RMSE {metrics['sigma_rmse']:.2f} vp, solver repricing (held-out strikes) "
          f"{metrics['reprice_test_strike_clean']:.3f} vp")
print(f"demonstration run: {time.perf_counter() - t_demo:.0f} s")

%% code: train
if MODE == "TRAIN":
    if not any((ROOT / "data").glob("*.npz")):
        generate_all_datasets(ROOT / "data")
    torch.set_num_threads(3)  # the stored results were produced with 3 threads per run
    for job in job_list():
        if not (ROOT / "results" / "phase3" / "runs" / f"{run_name(job)}.json").exists():
            run_experiment(job, ROOT)
    # Weak-form PINNs (WF, STWF) on every default data set, reusing the stage-1 nets saved above
    for job in phase5_jobs("sweep", ROOT):
        if not (ROOT / "results" / "phase5" / "runs" / f"{phase5_run_name(job)}.json").exists():
            run_phase5(job, ROOT)
    aggregate(ROOT)

%% experiments
## Experiments

**Evaluation region and metrics.**
- **Region.** $\Omega_{\text{eval}}$ is the quoted region: $T\in[1/12,2]$ and, at each $T$, the quoted band
  $z\in[-2.5,1.5]$, on a 100 × 100 grid. A separate **outer band** of width 0.5 in $z$ on either side shows where
  $\sigma$ is not identified.
- **Seeds.** Every number is a mean ± s.d. over seeds. The seed fixes the noise draw *and* the network
  initialisation, and R0 and the PINN (Strong) come from the same run, so their comparison is paired.
- **The metrics:**
  1. $\sigma$-RMSE and max error against the true $\sigma$ on $\Omega_{\text{eval}}$.
  2. Implied-vol RMSE on the held-out strikes and on the held-out maturity $T=9/12$, after **repricing with the
     Crank–Nicolson solver**: the learned $\sigma$ is put into the solver from the payoff at $T=0$ ($n_y=2401$,
     $\Delta T=1/2000$; the true $\sigma$ reprices to 0.002–0.02 vp). It is measured against the clean quotes (the
     headline, possible on synthetic data) and against the noisy ones (what real data allow).
  3. Smoothness $\overline{|\nabla\sigma|^2}$ on $\Omega_{\text{eval}}$, relative to the true surface's.
  4. The fraction of grid points with calendar or butterfly arbitrage.
  5. Training time over all stages, measured with four runs in parallel at 3 CPU threads each.
- **Runs** (50 strong-form, 30 weak-form):
  - main: A and B, $\eta=0.5$, full grid, 5 seeds;
  - noise sweep: A, $\eta\in\{0,0.25,0.5,1\}$, 5 seeds;
  - sparsity sweep: A, $\eta=0.5$, strikes $\{21,11,6\}$ × maturities $\{8,4\}$, 3 seeds;
  - ablation: Strong with the smoothness prior on ($\lambda_s=10^{-5}$), A and B, 5 seeds;
  - weak forms, WF and STWF: A at $\eta\in\{0,0.5\}$ and B at $\eta=0.5$, full grid, 5 seeds. They use the same
    data sets and the same stage-1 networks as Strong, so all four methods are paired on these 15 data sets. The
    noise sweep at $\eta\in\{0.25,1\}$ and the sparsity sweep were *not* run for the weak forms, for lack of
    compute time (an STWF run takes about 35 minutes). This cut was made before any weak-form sweep result was seen.

%% code: load results
results = pd.read_csv(ROOT / "results" / "results.csv")
print(f"{len(results)} result rows; per method: {results['method'].value_counts().reindex(METHODS).to_dict()} "
      f"(R0 and Strong from the 50 strong-form runs, incl. 10 ablation rows for Strong)")
display(Markdown("**T1. Main results** (η = 0.5, full grid, mean ± s.d. over 5 seeds; errors in vol points)"))
display(Markdown(to_markdown(t1_table(results))))

%% t1-text
**T1** is the main result. The PINN's mean $\sigma$-RMSE is lower than R0's on both surfaces:
- A: <<A_Strong_sig>> against <<A_R0_sig>> vp;
- B: <<B_Strong_sig>> against <<B_R0_sig>> vp.

Its maximum error is about half of R0's, and its seed spread is smaller. Three columns qualify this:
- **Solver repricing.** The PINN is *not* better here (A: <<A_Strong_rep_k>> against <<A_R0_rep_k>> vp on held-out
  strikes).
- **Smoothness.** R0 is rougher than the truth (ratio <<A_R0_smooth>> on A, <<B_R0_smooth>> on B), while the PINN
  is smoother than the truth on A (<<A_Strong_smooth>>).
- **Arbitrage.** Violations are essentially zero for every method: the arbitrage penalty does its job in both stages.

**The weak forms** sit inside Strong's seed spread on both surfaces (A: WF <<A_WF_sig>>, STWF <<A_STWF_sig>> vp;
B: WF <<B_WF_sig>>, STWF <<B_STWF_sig>> vp), with somewhat smaller maximum errors on A. STWF has the lowest mean
repricing error of the four methods on held-out strikes on both surfaces. These are means over 5 seeds; the paired
tests are in T2w–T3w.

%% code: paired tests
display(Markdown("**T2. Paired per-seed differences** (first minus second; negative = first is better)"))
display(Markdown(to_markdown(t2_paired(results))))
display(Markdown("**T3. Strong − R0 pooled over every paired run of all sweeps** (exploratory, see text)"))
display(Markdown(to_markdown(pooled_paired(results))))

%% paired-text
**T2: per setting, the PINN's advantage is not significant at 5 seeds.**
- Strong has the lower mean $\sigma$-RMSE in all five settings.
- The paired t-test p-values range from <<p_A_eta1>> ($\eta=1$) to <<p_B_eta0.5>> (B), because the seed-to-seed
  spread, especially R0's, is as large as the effect.
- Taken one at a time, these comparisons are *indistinguishable at this sample size*.

**T3 pools the <<n_runs_default>> paired runs.** This pooling was decided after seeing T2, and the pairs are not
independent: they share two surfaces, and data sets with the same seed share noise draws. So its p-values overstate
the evidence and should be read as moderate evidence, not proof.
- **$\sigma$ in the quoted region:** Strong is better in <<pool_sig_wins>>. The median difference is
  <<pool_sig_diff>> vp (Wilcoxon p = <<pool_sig_wil>>).
- **Outer band:** Strong is better in <<pool_out_wins>> (p = <<pool_out_wil>>). The errors there (medians
  <<pool_out_r0>> and <<pool_out_strong>> vp) are several times the in-region errors for both methods. This is the
  non-identifiability from the introduction: the PDE plus a bounded $\sigma$ network give a tamer extrapolation, not a
  measurement.
- **Repricing:** the PINN is slightly *worse*:
  - <<pool_rep_k_diff>> vp on held-out strikes (p = <<pool_rep_k_wil>>);
  - <<pool_rep_t_diff>> vp on the held-out maturity (p = <<pool_rep_t_wil>>).

  It wins on repricing only with clean data ($\eta=0$: <<A_Strong_eta0_rep_k>> against <<A_R0_eta0_rep_k>> vp,
  F5). We have not established why the method with the better $\sigma$ reprices slightly worse. Candidates are the
  PINN's over-smoothing on A, and the solver integrating from $T=0$ where the vol network only sees collocation
  points above $T_{\min}=1/52$.

%% code: weak paired tests
display(Markdown("**T2w. WF and STWF against Strong: σ-RMSE on Ω_eval** (paired over 5 seeds; Holm over these 6 "
                 "tests; declared before the runs)"))
display(Markdown(to_markdown(weak_paired(results))))
display(Markdown("**T2s. Short maturities: σ-RMSE on T ∈ [1/12, 1/4]** (paired over 5 seeds; Holm over these 6 tests; "
                 "declared before the runs)"))
display(Markdown(to_markdown(short_maturity_paired(results))))
display(Markdown("**T3w. Pooled over the 15 data sets that have all four methods** (declared before the runs; "
                 "not corrected for the 21 tests, see text)"))
display(Markdown(to_markdown(weak_pooled(results))))

%% weak-paired-text
**RQ 4(i): do the weak forms help with noise? We find no evidence that they do.**
- **T2w.** In all three settings the mean differences WF − Strong and STWF − Strong are within ±0.3 vp, and every
  95 % interval contains zero. The smallest Holm-corrected p is <<t2w_min_holm>>.
- **The one uncorrected p below 0.05 goes the other way.** On clean data WF is *worse* than Strong in every seed
  (<<t2w_A_eta0_WF_Strong_diff>> vp, p = <<t2w_A_eta0_WF_Strong_p>>, Holm <<t2w_A_eta0_WF_Strong_holm>>).
- **Pooled (T3w).** STWF beats Strong in <<pool_STWF_Strong_sigma_rmse_wins>> pairs (median
  <<pool_STWF_Strong_sigma_rmse_diff>> vp, Wilcoxon p = <<pool_STWF_Strong_sigma_rmse_wil>>); WF does so in only
  <<pool_WF_Strong_sigma_rmse_wins>>.
- **F5 agrees.** At $\eta=0.5$ the three PINNs' error bars overlap almost completely.

The weak and strong forms are *indistinguishable at this sample size*. One possible reason, which we have not
tested: all three PINNs start from the same stage-1 price fit, and the σ error may be set mostly by the noisy data
term rather than by how the PDE residual is written.

**RQ 4(ii): does STWF help at short maturities? There is weak evidence of a small gain.**
- **T2s (per setting).** STWF has the lower short-maturity error in 3 or 4 of 5 seeds in every setting, against both
  Strong and WF. No comparison survives the Holm correction (smallest p = <<t2s_min_holm>>).
- **Pooled (T3w), STWF − Strong:**
  - on $T\in[1/12,1/4]$, median <<pool_STWF_Strong_sigma_rmse_short_diff>> vp
    (<<pool_STWF_Strong_sigma_rmse_short_wins>>, p = <<pool_STWF_Strong_sigma_rmse_short_wil>>);
  - below the first quoted maturity, $T\in[1/52,1/12]$, median <<pool_STWF_Strong_sigma_rmse_unquoted_diff>> vp
    (<<pool_STWF_Strong_sigma_rmse_unquoted_wins>>, p = <<pool_STWF_Strong_sigma_rmse_unquoted_wil>>).
- **Pooled, STWF − WF** on $T\in[1/12,1/4]$: median <<pool_STWF_WF_sigma_rmse_short_diff>> vp
  (<<pool_STWF_WF_sigma_rmse_short_wins>>, p = <<pool_STWF_WF_sigma_rmse_short_wil>>).
- **Caveat on T3w.** It runs 21 tests without correction, on pairs that share surfaces and noise draws. Under a Holm
  correction over all 21, only two kinds of result survive: the PDE-residual differences (T7 below) and STWF's better
  held-out-strike repricing against WF (<<pool_STWF_WF_reprice_test_strike_clean_wins>>,
  p = <<pool_STWF_WF_reprice_test_strike_clean_wil>>).

So the evidence is weak, and the size is uncertain. The median *paired* gain is about 0.3 vp, but the two methods'
median short-maturity errors, <<Strong_short_median>> vp (Strong) and <<STWF_short_median>> vp (STWF), differ by much
less: the gain is largest on noisy A (T2s), not spread evenly. F8 below shows where it occurs.

%% code: f3
plot_f3(f3_panels(ROOT, results), ROOT / "figures" / "F3_sigma_heatmaps.png")
display(Image(ROOT / "figures" / "F3_sigma_heatmaps.png", width=1000))

%% f3-text
**F3** shows the median seed (by Strong's $\sigma$-RMSE) for each surface: the true $\sigma$ and the error of each
of the four methods, all on the same seed. Errors are clipped at ±10 vp; dots are training and validation quotes, and dashed lines
bound $\Omega_{\text{eval}}$.
- Inside the quoted band both methods are mostly within a few vol points.
- The largest errors sit on the downside edge (A) and outside the band, where both methods are extrapolating.
- R0's errors are larger and more structured, for example the band along $y\approx-0.2$ on B.
- The three PINNs make errors of the same shape and sign, consistent with their shared stage-1 price fit. STWF's
  downside-wing error on A is lighter on this seed; WF has the strongest downside error on B.

%% code: f4
plot_f4(f4_slices(ROOT, (0.25, 1.0, 2.0)), (0.25, 1.0, 2.0), ROOT / "figures" / "F4_sigma_slices.png")
display(Image(ROOT / "figures" / "F4_sigma_slices.png", width=1000))

%% f4-text
**F4** shows slices at $T$ = 3 months, 1 year and 2 years: the truth, with each method's mean and its min–max band
over 5 seeds. The three PINNs' means nearly coincide except at the 3-month downside wing of A, where Strong flattens
the smile most and STWF least.
- The PINN's band is narrower almost everywhere.
- R0's bands flare at the edges of the quoted range: the "fit, then differentiate" blow-ups that dominate its max
  error.
- **The PINN misses too.** It flattens the downside wing of A at short maturities. On B it has its own seed-dependent
  bumps, mostly from seed 1, its one failure (T2, T3).

%% code: sweeps
plot_f5(f5_data(results), ROOT / "figures" / "F5_noise_sweep.png")
plot_f6(f6_data(results), ROOT / "figures" / "F6_sparsity_sweep.png")
display(Image(ROOT / "figures" / "F5_noise_sweep.png", width=950))
display(Image(ROOT / "figures" / "F6_sparsity_sweep.png", width=600))

%% sweeps-text
**F5 (noise).** WF and STWF were run only at $\eta\in\{0,0.5\}$ (see the run list). They sit on top of Strong
at both noise levels. Strong and R0 degrade roughly linearly with $\eta$, and the gap widens with noise. Mean
$\sigma$-RMSE, PINN against R0:

| $\eta$ (vp) | PINN (vp) | R0 (vp) |
|---|---|---|
| 0 | <<A_Strong_eta0_sig>> | <<A_R0_eta0_sig>> |
| 0.25 | <<A_Strong_eta0.25_sig>> | <<A_R0_eta0.25_sig>> |
| 0.5 | <<A_Strong_eta0.5_sig>> | <<A_R0_eta0.5_sig>> |
| 1 | <<A_Strong_eta1_sig>> | <<A_R0_eta1_sig>> |

On clean data the PINN reaches <<A_Strong_eta0_sig>> ± <<A_Strong_eta0_sig_sd>> vp. That is close to the
development target of 0.5 vp, which seed 0 meets. Solver repricing (right panel) grows with noise for both methods,
and the methods' bands overlap.

**F6 (sparsity, 3 seeds; R0 and Strong only).** There is no clear trend with the number of quotes for either method. The PINN stays
between about 3 and 5 vp from 95 quotes down to 20. R0 is worst at the sparsest grid, but the bands overlap
everywhere: *indistinguishable at this sample size*. What the sweep does show is that the PINN does not break down
with very few quotes.

%% ablation-text
**Ablation: smoothness prior** ($\lambda_s=10^{-5}$, T1 and T2).
- **On A it changes nothing:** a difference of <<diff_A_eta0.5_abl>> vp, p = <<p_A_eta0.5_abl>>. It over-smooths
  further and costs repricing accuracy.
- **On B it lowers the mean:** <<B_Strong_ls_sig>> against <<B_Strong_sig>> vp, with p = <<p_B_eta0.5_abl>> and
  only <<wins_B_eta0.5_abl>> seeds improving.
  - The gain is concentrated in seed 1, the PINN's failure seed.
  - The seed spread shrinks (s.d. <<B_Strong_ls_sig_sd>> against <<B_Strong_sig_sd>> vp).

This is weak evidence that a light Tikhonov prior removes the failure mode on noisy B, with no measurable gain in the
typical case. The frozen configuration was **not** changed after seeing this: changing it now would be tuning on the
truth.

%% code: tracking
display(Markdown("**T4. Does held-out price error rank the seeds by σ error?** (Spearman, ranks within each setting)"))
display(Markdown(to_markdown(price_sigma_tracking(results))))
display(Markdown("**T5. Does validation error track σ error during training?** (diagnostic; the true σ was "
                 "logged but never used for selection)"))
display(Markdown(to_markdown(validation_tracking_summary(validation_tracking(ROOT)))))

%% tracking-text
**Can price errors tell us how good $\sigma$ is?** This is the question that matters for real data, where only price
errors are observable. The answer is only partly.
- **T4, PINN.** Within a setting, the PINN's solver-repricing error ranks its seeds by $\sigma$ error reasonably well
  ($\rho$ = <<track_Strong_rho>>, p = <<track_Strong_p>>).
- **T4, R0.** For R0 it barely does ($\rho$ = <<track_R0_rho>>, p = <<track_R0_p>>).
- **Across methods** it ranks them the wrong way round (T3).
- **T5, checkpoint selection.**
  - Selecting the checkpoint with the lowest validation error gives a lower $\sigma$ error than the final state in
    nine of the ten rows. The exception is R0 on clean data, by 0.2 vp. It is a useful regulariser, as in the course
    labs.
  - How well validation tracks $\sigma$ depends strongly on the seed. Per run, $\rho$ ranges from −0.98 to +0.99
    (`results/validation_tracking_runs.csv`).
  - The three failed runs on noisy B are exactly the three with clearly negative $\rho$: fitting the noisy prices
    better made $\sigma$ worse there, which is the ill-posedness in action.
  - The oracle column (the best checkpoint by true $\sigma$, not attainable in practice) shows the head-room left
    for a better regulariser.

%% code: f7
history_seed0 = json.loads((ROOT / "results" / "phase3" / "runs" / "A_eta0.5_n21x8_seed0_default.json").read_text())["history"]
plot_f7(history_seed0, ROOT / "figures" / "F7_training_curves.png", "Training curves: Surface A, η = 0.5, seed 0")
display(Image(ROOT / "figures" / "F7_training_curves.png", width=800))

%% f7-text
**F7** shows the training curves of one run (A, $\eta=0.5$, seed 0), with the stage switches marked.
- **Stage 1.** The training error keeps falling while the validation error creeps up. The diagnostic $\sigma$ error
  of R0 (bottom) wanders between 3 and 12 vp. Differentiating a price fit is unstable even when the fit looks fine.
- **Stage 2.** When the PDE term switches on, $\sigma$ error drops to about 2.5 vp within 1000 steps and stays
  there.
- **Arbitrage and PDE terms.** The arbitrage penalty is active only intermittently. The PDE residual settles near
  0.1 vp, an order of magnitude below the data misfit.

%% code: f8
plot_f8(f8_data(pd.read_csv(ROOT / "results" / "phase6_profiles.csv")), ROOT / "figures" / "F8_sigma_error_by_maturity.png")
display(Image(ROOT / "figures" / "F8_sigma_error_by_maturity.png", width=1000))

%% f8-text
**F8** shows the $\sigma$ error as a function of maturity: the RMS over the quoted band at each of 60 maturities, from
one week to two years, as a mean ± s.d. over 5 seeds. The shaded strip $T<1/12$ lies below the first quote, so it is
outside $\Omega_{\text{eval}}$ and not in T1.
- **Clean A.** STWF is lowest at every maturity, not only the short ones (median σ-RMSE: STWF <<A_eta0_STWF_sig_median>> vp, Strong
  <<A_eta0_Strong_sig_median>>, T7).
- **Noisy A.** The STWF curve separates from the others only below about 3 months, which is where the short-maturity
  gain in T2s and T3w comes from.
- **Noisy B.** The three PINNs are within each other's bands at every maturity.
- **R0.** Its error grows at long maturities on A, where the quoted maturities are half a year apart, and is large
  and erratic at every maturity on B. This is consistent with $\partial_T$ of the price fit being least constrained
  between widely spaced quotes.

%% code: runtime
display(Markdown("**T6. Training cost** (mean ± s.d. over the 15 data sets; 4 runs in parallel × 3 threads; "
                 "stage 1 is the shared price-only fit, which is all of R0)"))
display(Markdown(to_markdown(runtime_table(results, adam_step_ms(ROOT)))))
plot_f9(f9_data(results), ROOT / "figures" / "F9_runtime.png")
display(Image(ROOT / "figures" / "F9_runtime.png", width=700))

%% runtime-text
**RQ 4(iii): what does each cost?** T6 and F9 give the training time per run, with all four methods measured under
the same load.
- **Total time per run:** R0 <<min_R0>> min, Strong <<min_Strong>> min, WF <<min_WF>> min, STWF <<min_STWF>> min.
  That is <<ratio_WF>> and <<ratio_STWF>> times Strong.
- **Stages 2 and 3 alone**, where the methods differ: Strong <<later_min_Strong>> min, WF <<later_min_WF>> min,
  STWF <<later_min_STWF>> min.
- **Per Adam step** (T6, 8 threads, no other load): about 2.5 times Strong for WF and 5 times for STWF. The strong
  residual needs one second derivative per collocation point. WF needs quadrature over hats at 64 maturities per
  step. STWF evaluates the networks on 40,960 fixed quadrature points.

At these sizes, the weak forms buy no accuracy under noise (RQ 4(i)) for 2–4.5 times the training time. STWF's
short-maturity gain, if real, costs about 4.5 times Strong.

%% code: pde consistency
display(Markdown("**T7. How well does each PINN satisfy the strong Dupire equation pointwise?** (residual "
                 "$\\sqrt{T}\\,(c_T-\\tfrac12\\sigma^2(c_{yy}-c_y))$ in vol points on the 100 × 100 "
                 "$\\Omega_{\\text{eval}}$ grid, which includes maturities between quotes)"))
display(Markdown(to_markdown(pde_consistency(results))))

%% pde-text
**T7: a weak solution is not a pointwise one.** WF and STWF minimise the residual only *tested against hats*, and the
strong residual they leave behind is larger than Strong's: for WF in 14 of the 15 pairs
(p = <<pool_WF_Strong_pde_residual_rms_wil>>), for STWF in all 15 (p = <<pool_STWF_Strong_pde_residual_rms_wil>>; T3w).
- **Typical size.** Median RMS residual: Strong <<pde_Strong_median>>, WF <<pde_WF_median>>, STWF <<pde_STWF_median>>
  vp. All are small next to the σ errors.
- **One outlier.** STWF on B, seed 0, has an RMS residual of <<pde_STWF_max>> vp and a pointwise maximum of
  <<B_seed0_STWF_pde_max>> vp. Yet on that seed it has the lowest $\sigma$ error of the four methods (<<B_seed0_STWF_sig>> vp, against <<B_seed0_Strong_sig>> for Strong) and the
  lowest repricing error.

The pointwise residual is therefore not a proxy for $\sigma$ accuracy. On clean A, STWF has the *largest* residual
and the *smallest* $\sigma$ error. A weak-form $\sigma$ need not exactly price under the strong PDE between hats;
solver repricing (T1, T3w) is the check that matters, and there STWF does at least as well as Strong.

%% summary
## Summary

**Research questions.**
1. **Does the PDE constraint recover $\sigma$ better than differentiating a fitted price surface?** On average yes,
   by about 1 vp at 0.5 vp noise (T1, T3; moderate evidence, since no single 5-seed test is significant). The gain is
   mostly robustness:
   - R0 exceeds 6 vp in <<frac_R0_above6>> % of runs, the PINN in <<frac_Strong_above6>> %;
   - R0's maximum errors are about twice as large;
   - in the unidentified outer band the PINN is better in <<pool_out_wins>> runs.

   On solver repricing of held-out quotes the PINN is slightly worse, except on clean data. Following the plan's
   honest note, the PDE term acts mainly as a physically motivated regulariser for $\sigma$.
2. **How do the methods degrade?** Roughly linearly with noise, with the PINN's advantage widening (F5). With fewer
   quotes neither method shows a clear trend at 3 seeds, and the PINN does not break down with 20 quotes (F6).
3. **Where is $\sigma$ identified, and do price errors tell us how good it is?**
   - Inside the quoted band, errors are a few vol points; in the band 0.5 in $z$ beyond the quotes they are several
     times larger, for both methods (T3, F3).
   - Price errors are a partial proxy at best. Within one method they rank the seeds moderately well for the PINN
     and poorly for R0 (T4), and across methods they point the wrong way (T3).
   - Validation-based checkpoint selection helps, but how well validation tracks $\sigma$ depends on the seed (T5).

4. **Do weak forms of the residual help (Extension A)?**
   - (i) *Noise:* no. WF and STWF are indistinguishable from Strong in all three settings (T2w; smallest
     Holm-corrected p = <<t2w_min_holm>>; F5). On clean data WF is slightly worse in every seed.
   - (ii) *Short maturities:* weak evidence that STWF helps, by about 0.3 vp on $T<1/4$ and below the first
     quote (T2s, T3w, F8). It is not significant per setting and does not survive a correction over all pooled
     tests.
   - (iii) *Cost:* <<ratio_WF>> (WF) and <<ratio_STWF>> (STWF) times Strong's training time (T6, F9). The weak forms
     satisfy the strong PDE less well pointwise (T7), without a worse $\sigma$.

**Limitations.**
- **Identifiability.** $\sigma$ is not identified in the wings, and any method returns a prior there.
- **Two synthetic surfaces only.** The noise model is a simplification of real quotes.
- **Few seeds.** Five seeds (three for sparsity) give little power: several differences are suggestive but not
  significant.
- **Noisy B.** It produced one PINN failure that a light smoothness prior removed. The prior was not adopted, to avoid
  tuning on the truth.
- **Unexplained repricing gap.** Why the PINN's better $\sigma$ does not reprice better has not been explained.
- **Hardware.** All results come from a single machine (bit-for-bit reproducible only there).
- **Weak forms on 15 data sets only.** They were not run in the $\eta\in\{0.25,1\}$ noise sweep or the sparsity
  sweep. Their λ and quadrature were frozen on Surface A seed 0 and not tuned for B.
- **STWF design.** The time hats are fixed per window between quoted maturities, so in long windows the hats cover
  only part of the window, and the first window starts at $T_{\min}=1/52$, not at 0.

**Next steps.**
1. Diagnose the repricing gap (short-maturity $\sigma$ error).
2. A validation-based way to choose $\lambda_s$ that can see the noisy-B failure mode.
3. STWF with more time hats per window, to test whether the short-maturity gain grows with resolution in $T$.
4. A real SPX snapshot (Extension B).

%% references
## References

[1] L. Andersen and R. Brotherton-Ratcliffe, "The equity option volatility smile: an implicit finite-difference
approach," *Journal of Computational Finance* 1(2), 1998.
[2] H.-O. Bae, S. Kang and M. Lee, "Option pricing and local volatility surface by physics-informed neural network,"
*Computational Economics* 64(5), 3143–3159, 2024.
[3] D. T. Breeden and R. H. Litzenberger, "Prices of state-contingent claims implicit in option prices," *Journal of
Business* 51(4), 621–651, 1978.
[4] D. Brigo and F. Mercurio, "Lognormal-mixture dynamics and calibration to market volatility smiles,"
*International Journal of Theoretical and Applied Finance* 5(4), 2002.
[5] M. Chataigner, S. Crépey and M. Dixon, "Deep local volatility," *Risks* 8(3), 82, 2020. arXiv:2007.10462.
[6] M. Chataigner, A. Cousin, S. Crépey, M. Dixon and D. Gueye, "Beyond surrogate modeling: learning the local
volatility via shape constraints," *SIAM Journal on Financial Mathematics*, doi:10.1137/20M1381538.
arXiv:2212.09957.
[7] S. Crépey, "Calibration of the local volatility in a generalized Black–Scholes model using Tikhonov
regularization," *SIAM Journal on Mathematical Analysis* 34(5), 2003. doi:10.1137/S0036141001400202.
[8] B. Dupire, "Pricing with a smile," *Risk* 7(1), 18–20, 1994.
[10] J. Gatheral, *The Volatility Surface: A Practitioner's Guide*, Wiley, 2006.
[15] A. S. Krishnapriyan, A. Gholami, S. Zhe, R. M. Kirby and M. W. Mahoney, "Characterizing possible failure modes
in physics-informed neural networks," *NeurIPS* 34, 2021. arXiv:2109.01050.
[16] A. Paszke et al., "PyTorch: an imperative style, high-performance deep learning library," *NeurIPS* 32, 2019.
[17] M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural networks: a deep learning framework for
solving forward and inverse problems involving nonlinear partial differential equations," *Journal of Computational
Physics* 378, 686–707, 2019.
[19] Z. Wang, A. Shaa, N. Privault and C. Guet, "Deep self-consistent learning of local volatility," *Journal of
Computational Finance* 29(2), 1–25, 2025. arXiv:2201.07880.

Libraries: NumPy, SciPy, pandas, Matplotlib, PyTorch [16]. Course material: the SIR PINN tutorial of PHY 4936
(H. Prosper) for the training and checkpointing conventions.

> **TODO (author):** numbering follows the project plan, and the weak-form and SVI references [9, 11–14, 18] are
> left out because the core does not use them. Renumber, check every entry against the source, and add the
> earlier diffusion project if its code or ideas are reused.

%% ai-disclosure
## AI-usage disclosure

> **To be written by the author** from `AI_LOG.md` (tools and dates, what AI produced by function name, what was
> done by hand, how AI output was verified, and AI errors that were caught).
