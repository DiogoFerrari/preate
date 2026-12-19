# Pre-exposure and treatment effects

Imagine a survey experiment that tells voters about a policy. Some voters have already read about it in the news. Randomization identifies the average effect of showing the message, but that average combines two responses.

| Parameter | Meaning |
| --- | --- |
| `tau_E0` | Effect of a first exposure among people who had never seen the information |
| `delta_1` | Effect of a repeated exposure among people who had seen it |
| `pi` | Proportion already exposed |
| `Delta_10` | Repeated exposure effect minus first exposure effect |

The experimental average is **ATE = (1 − π) τ₀ᴱ + π δ₁**. If a first exposure increases support by 18 percentage points and repetition adds 6, a population with 75% prior exposure has an average effect of 9 points.

## Why use a separate survey?

Asking participants whether they recognize the information can reveal the message before treatment. A separate survey measures prior exposure without changing what participants see in the experiment. Both samples need the same discrete predictors (`Z`) and adjustment variables (`V`).

## Identification

**Transport** means that within each combination of predictors and adjustment variables, the share previously exposed is the same in both samples.

**Relevance** requires variation in pre-exposure across predictor levels within each adjustment group. With little variation, the two effects are hard to distinguish.

**Separability** means that within an adjustment group, the first and repeated exposure effects stay constant across predictor levels. The share previously exposed can change across those levels.

Under these conditions, plot each cell’s experimental effect against its pre-exposure rate. The fitted line at zero gives the first exposure effect. At one it gives the repeated exposure effect. The estimator corrects for noise in the survey rates and averages the endpoints using each stratum’s distribution of adjustment variables.

**Pre-exposure mean independence** is an additional assumption for the population effects `tau_E` and `delta`. At the same covariate profile, both groups would respond alike to the same exposure.

## Uncertainty and bounds

For bootstrap intervals, the package resamples the experiment and survey separately and repeats the estimation. The sharp bounds for stratum effects use transport without requiring separability or relevance. Wide bounds indicate how much the point estimates depend on stronger assumptions.

[Check support and reliability](diagnostics.md), then [assess sensitivity to separability](sensitivity.md). For the derivation, see [the paper by Diogo Ferrari](citation.md).
