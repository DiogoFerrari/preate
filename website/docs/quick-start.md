# Quick start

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

```python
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

## Reading the estimates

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

[Check the fit](diagnostics.md) or [explore the assumptions](methods.md).
