# preate: Pre-exposure Strata Average Treatment Effects

This package implements the method proposed in

<!-- paper:start -->
Ferrari, D. (2027). “When Experiments Find No Effect: Pre-Exposure and the Identification of Information Effects.” *Political Analysis*, conditionally accepted.

```bibtex
@article{ferrari2027when,
  author  = {Ferrari, Diogo},
  year    = {2027},
  title   = {When Experiments Find No Effect: Pre-Exposure and the Identification of Information Effects},
  journal = {Political Analysis},
  note    = {Conditionally accepted}
}
```
<!-- paper:end -->

## Website

[preate documentation](https://www.diogoferrari.com/preate/) · [Quick start](#quick-start)

## Details

In surveys that include information experiments (experiments that expose subjects to some type of information), some subjects may have been *pre-exposed* to the information. That is, they may have encountered it outside the study before the experiment began. Others may encounter the information for the first time during the experiment. The average treatment effect (ATE) of the experiment therefore mixes two different effects: the effect of a first exposure among those not pre-exposed, and the effect of a repeated exposure among those already pre-exposed. The weight of each effect depends on how far the information had spread before the study.

Pre-exposure strata effects are ATEs within pre-exposure strata. These effects are important because, when an experiment contains many pre-exposed subjects and the information has already moved those it reached, the experiment can produce a small or null ATE even if the information has large effects on those it had not yet reached. Pre-exposure strata effects may show that the effect among those not pre-exposed is much larger, which would indicate the causal relevance of the information. However, estimating these effects directly requires measuring the pre-exposure status of the experimental subjects. Measuring pre-exposure within the experiment is often not an option because doing so can contaminate the study; that is, it can change how people answer the outcome question, or vice versa.

**The method implemented in the `preate` package is designed to recover pre-exposure strata effects when pre-exposure cannot be measured, and to investigate whether the causal effects within pre-exposure strata differ from the usual ATE.** The package recovers, among other quantities:

- `tau_E0`, τ₀ᴱ — the effect of a first exposure, among those not
  pre-exposed,
- `delta_1`, δ₁ — the effect of a repeated exposure, among those already
  pre-exposed,
- `pi`, π — the share of the population that was pre-exposed.

The ATE is their weighted average (see [Ferrari](https://www.diogoferrari.com/preate/citation/)):

ATE = (1 − π) τ₀ᴱ + π δ₁

The package also provides:

- sharp bounds on the effects, which rely on weaker assumptions than
  the point estimates,
- bootstrap standard errors and confidence intervals,
- diagnostics of the fit,
- a sensitivity analysis that reports how large a violation of the
  separability assumption would overturn each conclusion,
- a search over candidate predictors of pre-exposure and adjustment
  variables (`estimate.select`), and
- sample-size calculations to plan the experiment and the pre-exposure
  survey (`power`).

## Installation

From PyPI,

``` bash
pip install preate
```

or the development version from GitHub,

``` bash
pip install git+https://github.com/DiogoFerrari/preate.git
```

From a clone of the repository, `pip install -e .` gives an editable
install. Either way, pip also installs the packages `preate` depends
on, `numpy`, `pandas`, `polars`, `scipy`, `tidypolars4sci`, and
`matplotlib` (for the plots).

## Quick start

The analysis uses two samples from the same population.

- **The experiment**, with the outcome `Y`, the randomized exposure `E`
  and the covariates `Z` and `V`.
- **The pre-exposure survey**, with the indicator `P` of prior exposure
  and the same `Z` and `V`, but no experiment conducted.

`Z` are predictors of pre-exposure, such as interest in politics. They
give the design its leverage, so the share pre-exposed must differ
across their levels. `V` are adjustment variables, such as
partisanship. The effects may differ across `V` cells but are assumed
not to vary with `Z` within a cell. Both must be discrete, so coarsen
continuous variables first.

This example uses simulated data only to illustrate the method. For your own study, pass your experiment and pre-exposure survey data directly to `estimate.ate`.

``` python
from preate import simulate, estimate

sim = simulate.data(n_exp=4000, n_pre=2000, seed=1)
fit = estimate.ate(sim.data['exp'], sim.data['pre'],
                   Y='Y', E='E', P='P',
                   Z=['interest', 'education'],
                   V=['partisanship', 'ideology'],
                   boot=1000, seed=1)
fit.summary()
```

The data may be `tidypolars4sci` tibbles or `polars` or `pandas` data
frames. `Y`, `E` and `P` may be coded 0/1 or with two labels, and the
report prints the coding it used. Its core is the table of estimates.

    Estimates      est.     (se)      CI
    --------------------------------------------------------------
    pi             0.5080  (0.0106)  [  0.4868,   0.5277]
    ate            0.1204  (0.0149)  [  0.0922,   0.1485]
    Strata parameters --------------------------------------------
    tau_E0         0.1803  (0.0472)  [  0.0896,   0.2737]
    delta_1        0.0624  (0.0455)  [ -0.0320,   0.1446]
    Delta_10      -0.1179  (0.0877)  [ -0.2971,   0.0482]
    Population parameters ----------------------------------------
    tau_E          0.1741  (0.0484)  [  0.0821,   0.2725]
    delta          0.0483  (0.0472)  [ -0.0461,   0.1369]
    Delta         -0.1258  (0.0898)  [ -0.3059,   0.0452]

### Reading the estimates

In the simulation `Y` is binary, so the effects are differences in the
probability that `Y = 1`.

- `pi` — 51% of the population had already met the information.
- `ate` — the usual experimental effect, 0.12, averages the two
  groups.
- `tau_E0` — among those who had not met it, a first exposure raises
  the probability by 0.18, with a 95% interval from 0.09 to 0.27.
- `delta_1` — among those who had, a second exposure adds 0.06, and
  the interval includes zero.
- `Delta_10` — the gap is -0.12. Its interval also includes zero, so
  these data cannot tell whether repetition does less than a first
  exposure.
- `tau_E`, `delta`, `Delta` — the same effects averaged over the whole
  population instead of within each stratum. They need one more
  assumption, M.

The report lists the assumptions under the table.

- **T, transport.** The share pre-exposed in each `(z, v)` cell is the
  same in the experiment and in the pre-exposure survey, as when both
  are samples of the same population.
- **S, separability.** Within a `V` cell, `tau_E0` and `delta_1` do not
  vary with `Z`. `Z` only shifts the share pre-exposed.
- **M, pre-exposure mean independence**, for the population parameters
  only. At the same covariate profile, the pre-exposed and the not
  pre-exposed would respond alike to the same exposure.

Below the estimates, the report gives sharp bounds on the same
parameters, which assume transport only.

## Checking the fit

`fit.summary(diagnostics=True)` adds a block of diagnostics. For the
quick-start fit it reads

    Diagnostics
    --------------------------------------------------------------
    assignment rate: mean 0.503 (min 0.105, max 0.833)
    support: 225 experimental cells; 12 below the pre-exposure floor (5.4% of units); 12 dropped (5.4%)
    leverage: 9/9 V rows retained; trimmed weight share tau_E0 0.0%, delta_1 -0.0%, population 0.0%; min R 0.429, pooled R 0.640
    linearity: global p = 0.065 (9 testable rows); sigma_e pooled 0.2474 (noise-corrected 0.0886); sigma_pi pooled 0.2534 (noise-corrected 0.2027)
    bounds: rows with empty I_tau 9, empty I_delta 8; tau_E0(v) outside I_tau 9, delta_1(v) outside I_delta 9
    anchor cells: 130
    ATE identity gap: 1.39e-17 (exact for method='cells' with weights='shares')

Four lines deserve attention.

- **leverage, pooled R.** The reliability of the estimated pre-exposure
  rates. The estimates divide by it, so a low value makes them noisy
  and their intervals too narrow. `estimate.ate` warns below 0.7, as
  it does here (0.64). The remedy is a larger pre-exposure sample or
  `model_pre='logit'`, which fits the rates additively in `Z` and `V`.
- **linearity.** Within each `V` row the method fits a line of cell
  effects on cell pre-exposure rates. A small `p`-value, globally or
  per row in `fit.by_v['p_linearity']`, is evidence against
  separability or against the choice of `V`.
- **support and leverage.** Experimental units in cells with too little
  pre-exposure data are dropped (5.4% here), and `V` rows whose rates
  barely vary are trimmed from the aggregates (the trimmed weight
  share). Large shares change the population the estimates describe.
- **bounds.** The number of rows whose cell bounds have no common point.
  With few units per cell this happens by sampling noise alone, as
  here, so read it together with the bootstrap intervals of the
  endpoints in `fit.by_v`.

Here the logit model raises the pooled reliability to 0.94, removes
the warning and narrows the intervals of `tau_E0` and `delta_1`.

``` python
fit_logit = estimate.ate(sim.data['exp'], sim.data['pre'],
                         Y='Y', E='E', P='P',
                         Z=['interest', 'education'],
                         V=['partisanship', 'ideology'],
                         model_pre='logit', boot=1000, seed=1)
```

`fit.ar_set()` gives per-row confidence sets for `tau_E0(v)` and
`delta_1(v)` that stay valid when `Z` predicts pre-exposure only
weakly. They need larger cells than this example has, about 30 or
more experimental units per arm and cell. With about 9, as here, they
miss the true value in about 30% of the rows instead of 5% and are
often empty.

## How robust is the conclusion?

Separability cannot be fully tested, so
`fit.summary(sensitivity=True)` asks how large a violation would
overturn each conclusion. Its main table, for the quick-start fit, is

    Sensitivity table (pooled RV and k against the benchmark)
    --------------------------------------------------------------
    conclusion        RV    (raw)      sigma_V      k
    --------------------------------------------------------------
    tau_E0 = 0     0.1154 (0.2583)    0.0510    2.26
    delta_1 = 0    0.0924 (0.2526)    0.0130    7.09
    Delta_10 = 0   0.0919 (0.2477)    0.0510    1.80

- `RV` — the robustness value, the standard deviation across `Z`
  levels of a violation of separability that would bring the estimate
  to zero, in outcome units.
- `k` — `RV` divided by `sigma_V`, the spread of the estimated effect
  across the levels of a measured `V` variable, the benchmark (here
  `ideology`; set it with `benchmark`). For `tau_E0`, `k = 2.26` means
  the violation would have to be 2.26 times the variation of `tau_E0`
  across ideology.

A `k` below 1 means that a violation smaller than the effect
modification already seen in the data would overturn the conclusion.
`k` depends on the benchmark. Against partisanship, which modifies
`delta_1` much more than ideology does, `k` for `delta_1` is 0.85 (see
the benchmark table of the full report). The interval of `RV` reaches
0 when the data cannot tell it from zero, as for all three
conclusions here. For the population parameters the report also gives
the contrast between the pre-exposed and the not pre-exposed that
would null each conclusion.

## Planning a study

`power.calculate` gives the experimental and pre-exposure samples
needed to detect a stratum effect, the smallest effect that given
samples detect, or the power of a planned design. Take an effect of
10 points on a binary outcome (residual SD about 0.5), half the
population pre-exposed, and predictors that explain 10% or 20% of the
variance of pre-exposure within the `V` cells.

``` python
from preate import power

power.calculate(effect=.1, sigma=.5, pibar=.5, rho2=[.1, .2],
                cells=16, adjustment_cells=2).summary()
```

    parameter  rho2   n_a     R kappa n_obs      n
    --------------------------------------------------------------------------------
       tau_E0 0.100 1,135 0.900  6.06 1,570 11,883
      delta_1 0.100 1,135 0.900  6.06 1,570 11,883
       tau_E0 0.200   505 0.900  3.28 1,570  6,432
      delta_1 0.200   505 0.900  3.28 1,570  6,432

`n` is the experimental sample and `n_a` the pre-exposure sample.
`n` is `kappa` times the sample that a design with observed
pre-exposure would need (`n_obs`), times a safety margin of 1.25, and
stronger predictors of pre-exposure shrink `kappa`. `pibar` and `rho2`
come from a pilot or an earlier survey with the same predictors,
through `power.pilot`.

## Documentation website

The MkDocs Material site lives in [website/](website/). From the repository
root, run these commands in a Python 3.10+ virtual environment.

```bash
python -m pip install -r website/requirements.txt
python -m mkdocs serve -f website/mkdocs.yml
```

Open the local URL printed by MkDocs. To generate the static site in
`website/dist/`, run `python -m mkdocs build --strict -f website/mkdocs.yml`.
The build reads the public signatures and docstrings from `preate/`.

To publish from the repository root, run
`python -m mkdocs gh-deploy --strict -f website/mkdocs.yml`.
GitHub Pages serves the root of the `gh-pages` branch under `/preate/`.


When the paper is published, update the reference and BibTeX entry at the
top of this README with the final publication details and DOI, then redeploy.
The citation page uses that block at build time.
