# Checking the fit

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

```python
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

[Assess sensitivity](sensitivity.md)
