# Planning a study

`power.calculate` gives the experimental and pre-exposure samples
needed to detect a stratum effect, the smallest effect that given
samples detect, or the power of a planned design. Take an effect of
10 points on a binary outcome (residual SD about 0.5), half the
population pre-exposed, and predictors that explain 10% or 20% of the
variance of pre-exposure within the `V` cells.

```python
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
