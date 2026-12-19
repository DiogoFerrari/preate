# How robust is the conclusion?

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
