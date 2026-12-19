'''
Sample size and power for the pre-exposure design (supp-material.org,
section "Sample Size Calculation").

The targets are the stratum effects tau_E0 (fresh-exposure effect
among the not pre-exposed) and delta_1 (re-exposure premium among
the pre-exposed). The benchmark is the design in which pre-exposure
is observed in the experiment, where each stratum effect is a
difference in means within its stratum and a conventional power
analysis gives the experimental sample (eq-os-n-obs)

    n_obs = (z_{1-alpha/2} + z_{1-beta})^2 / (d^2 s q (1 - q)),

with d the effect in residual standard deviations of the outcome, s
the share of the sample in the stratum (1 - pibar for tau_E0, pibar
for delta_1) and q the share exposed. When pre-exposure is latent the
effects are read off the endpoints of the within-cell line and the
experimental sample must grow by the multiplier (eq-os-kappa)

    kappa_tau   = 1 + pibar (1 - rho2 R) / (rho2 R),
    kappa_delta = 1 + (1 - pibar) (1 - rho2 R) / (rho2 R),

where rho2 is the share of the variance of pre-exposure explained by
its predictors Z within the adjustment cells (the R^2 of P on the Z
groups) and R the reliability of the estimated pre-exposure rates.
With a saturated pre-exposure model and n_a respondents spread evenly
over C = K M cells (K predictor groups in each of M adjustment cells),
the expected reliability and the pre-exposure sample that attains a
target R are (eq-os-na-rule)

    R* = rho2 n_a / (rho2 n_a + (1 - rho2) M (K - 1)),
    n_a = M (K - 1) (1 - rho2) / rho2 * R / (1 - R),

where M (K - 1) = C - M counts the within-cell contrasts that carry
leverage: each adjustment cell spends one degree of freedom on its own
mean rate. With a single adjustment cell this is C - 1.

Planning sequence of the paper: n_obs from the benchmark formula;
pibar and rho2 from a pilot or an earlier pre-exposure survey with
the same predictors (`pilot`); n_a such that R* >= 0.90; and
n = safety * kappa * n_obs with kappa at R = 0.90 and a safety margin
of 25 percent, which covers the excess of the simulated multipliers
over the rule at that reliability (the correction divides by an
estimated reliability, whose noise the closed form ignores). At a
reliability of 0.85 coverage stays nominal but the excess is up to
29 percent; between 0.70 and 0.85 it is 40 to 71 percent; below 0.70
the design should not be fielded.

`calculate` solves for whichever quantity is not supplied:

  effect given            -> required n (and n_a)
  n given                 -> smallest detectable effect
  n and effect given      -> power

Every numeric input accepts a single value or a list of values; the
result is one row per combination (Cartesian product) and per
stratum parameter.

Example
-------
>>> from preate import power
>>> # sample size for an effect of 0.3 SD with weak / moderate predictors
>>> p = power.calculate(effect=.3, pibar=.5, rho2=[.1, .2], cells=16)
>>> p.summary()
>>> p.table                       # tibble with one row per design
>>> # detectable effect for given samples
>>> power.calculate(n=4000, n_a=1000, pibar=.5, rho2=.1).summary()
>>> # power of a planned design
>>> power.calculate(n=4000, n_a=1000, effect=.3, rho2=.1).summary()
>>> # planning inputs from a pilot pre-exposure sample
>>> inputs = power.pilot(sim.data['pre'], P='P', Z=['interest', 'education'],
...                      V=['partisanship', 'ideology'])
>>> power.calculate(effect=.3, **inputs).summary()
'''

import itertools as it
import warnings

import numpy as np
import polars as pl
from scipy import stats
import tidypolars4sci as tp

from .estimate import _to_polars, _as_list, _binary, _keys

# defaults of the planning sequence (supp-material, "Recommendations")
ALPHA = .05        # two-sided test level
POWER = .80        # power 1 - beta
Q = .50            # share of the experimental sample exposed
R_TARGET = .90     # target expected reliability of the pre-exposure rates
SAFETY = 1.25      # margin on kappa, calibrated at R = 0.90
SIGMA = .20        # residual SD of the outcome (effects in outcome units)
R_MARGIN = .85     # below: the margin no longer covers the simulated excess
R_FLOOR = .70      # below: the design should not be fielded
PARAMETERS = ('tau_E0', 'delta_1')

# inputs that may be given as lists; the grid is their Cartesian product
INPUTS = ['n', 'n_a', 'effect', 'pibar', 'rho2', 'cells',
          'adjustment_cells', 'q', 'sigma', 'alpha', 'power', 'R',
          'safety']
RANGES = {'pibar': (0, 1, 'open'), 'rho2': (0, 1, 'left'),
          'q': (0, 1, 'open'), 'alpha': (0, 1, 'open'),
          'power': (0, 1, 'open'), 'R': (0, 1, 'open')}


MODES = {
    'n': "effect given; solves for the samples n and n_a",
    'effect': "n given; solves for the smallest detectable effect",
    'power': "n and effect given; solves for the power"}
LEGEND = {
    'parameter': "stratum effect: tau_E0, fresh-exposure effect among the "
                 "not pre-exposed; delta_1, re-exposure premium among the "
                 "pre-exposed",
    'n': "experimental sample (both arms) with pre-exposure latent: "
         "safety x kappa x n_obs",
    'n_a': "pre-exposure sample; given, or the size at which the expected "
           "reliability reaches the target R (eq-os-na-rule)",
    'effect': "stratum effect in outcome units (SD of the outcome when "
              "sigma = 1)",
    'd': "stratum effect in residual SD of the outcome: effect / sigma",
    'effect_obs': "smallest effect the benchmark (pre-exposure observed) "
                  "detects with the same n",
    'd_obs': "effect_obs in SD units",
    'power': "power of the two-sided test against the effect",
    'power_obs': "power of the benchmark (pre-exposure observed) with the "
                 "same n",
    'pibar': "share of the population pre-exposed",
    'rho2': "share of the variance of pre-exposure explained by the "
            "predictors Z within the adjustment cells (R^2 of P on the Z "
            "groups)",
    'cells': "number of (z, v) cells of the pre-exposure model",
    'adjustment_cells': "number of adjustment (V) cells among them; the "
                        "n_a rule uses cells - adjustment_cells",

    'q': "share of the experimental sample exposed",
    'sigma': "residual SD of the outcome; effects are effect / sigma SD",
    'alpha': "level of the two-sided test",
    'R': "reliability of the estimated pre-exposure rates used in kappa: "
         "the expected reliability of the given n_a, or the target",
    'safety': "margin on kappa for the noise of the estimated reliability, "
              "which the closed form ignores (1.25 at R = 0.90)",
    'kappa': "sample-size multiplier: factor by which the experimental "
             "sample exceeds the benchmark because pre-exposure is latent "
             "(eq-os-kappa)",
    'n_obs': "experimental sample of the benchmark with pre-exposure "
             "observed (eq-os-n-obs); in the effect and power modes, "
             "n / (safety x kappa), the benchmark-equivalent size of n"}


# ---------------------------------------------------------------------
# Closed-form rules
# ---------------------------------------------------------------------
def _z(alpha, power):
    return stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)


def share(pibar, parameter):
    '''Share of the sample in the stratum of the effect.'''
    return 1 - pibar if parameter == 'tau_E0' else pibar


def n_observed(d, share, alpha=ALPHA, power=POWER, q=Q):
    '''
    Experimental sample of the benchmark (pre-exposure observed) for a
    two-sided test of a stratum effect of `d` residual standard
    deviations when the stratum is a `share` of the sample and a share
    `q` is exposed (eq-os-n-obs).
    '''
    return _z(alpha, power) ** 2 / (d ** 2 * share * q * (1 - q))


def mde_observed(n, share, alpha=ALPHA, power=POWER, q=Q):
    '''Smallest stratum effect (in SD) detected by the benchmark with
    `n` experimental units: inverse of `n_observed`.'''
    return _z(alpha, power) / np.sqrt(n * share * q * (1 - q))


def power_observed(n, d, share, alpha=ALPHA, q=Q):
    '''Power of the benchmark two-sided test against a stratum effect
    of `d` SD with `n` experimental units.'''
    lam = d * np.sqrt(n * share * q * (1 - q))
    z = stats.norm.ppf(1 - alpha / 2)
    return stats.norm.cdf(lam - z) + stats.norm.cdf(-lam - z)


def kappa(pibar, rho2, R=1.0, parameter='tau_E0'):
    '''
    Sample-size multiplier (eq-os-kappa): factor by which the
    experimental sample must grow, relative to the benchmark, when
    pre-exposure is latent. The predictor strength enters net of the
    reliability of the estimated rates, rho2 * R; R = 1 when the rates
    are known.
    '''
    r = rho2 * R
    return 1 + share(1 - pibar, parameter) * (1 - r) / r


def expected_reliability(rho2, n_a, cells, adjustment_cells=1):
    '''Expected reliability R* of the saturated pre-exposure rates with
    `n_a` respondents spread evenly over `cells` (z, v) cells, of which
    `adjustment_cells` are the V cells (eq-os-na-rule). The noise term
    carries cells - adjustment_cells = M (K - 1): the weighted mean of
    the rates is estimated within each adjustment cell from its own K
    groups.'''
    return rho2 * n_a / (rho2 * n_a + (1 - rho2) * (cells - adjustment_cells))


def n_pre(rho2, cells, R=R_TARGET, adjustment_cells=1):
    '''Pre-exposure sample at which the expected reliability reaches
    `R`: inverse of `expected_reliability`.'''
    return (cells - adjustment_cells) * (1 - rho2) / rho2 * R / (1 - R)


# ---------------------------------------------------------------------
# Planning inputs from a pilot
# ---------------------------------------------------------------------
def pilot(data, P='P', Z=None, V=None, level=None):
    '''
    Planning inputs from a pre-exposure sample (a pilot or an earlier
    survey with the same predictors).

    Input
    -----
    data   tibble / polars / pandas data frame with the pre-exposure
           indicator `P` and the columns in `Z` and `V`.
    P      pre-exposure column (binary; coded as in `estimate.ate`).
    Z      predictors of pre-exposure (required).
    V      adjustment variables (optional). rho2 is the variance of the
           cell rates pi(z, v) across z within each v, net of their
           binomial sampling noise, relative to pibar(v)(1 - pibar(v)),
           pooled over v with the cell shares.
    level  value of `P` coded as pre-exposed (see `estimate.ate`).

    Output
    ------
    dict(pibar=..., rho2=..., cells=..., adjustment_cells=..., n_a=...)
    ready to be passed to `calculate` (drop `n_a` to size the
    pre-exposure sample anew). `cells` is the number of (z, v) cells
    observed and `adjustment_cells` the number of V cells.
    '''
    Z, V = _as_list(Z), _as_list(V)
    if not Z:
        raise ValueError("At least one Z predictor is required")
    df = _to_polars(data).drop_nulls([P] + Z + V)
    p, _ = _binary(df[P], P, level)
    z_keys, v_keys = _keys(df, Z), _keys(df, V)
    cells = {}
    for zk, vk, pi in zip(z_keys, v_keys, p):
        cells.setdefault((vk, zk), []).append(pi)
    n_a = len(p)
    pibar = float(p.mean())
    num = den = 0.0
    for vk in set(v_keys):
        rows = {zk: np.asarray(v) for (v_, zk), v in cells.items()
                if v_ == vk}
        n_v = sum(len(v) for v in rows.values())
        w = np.array([len(v) / n_v for v in rows.values()])
        pi = np.array([v.mean() for v in rows.values()])
        m = np.array([len(v) for v in rows.values()])
        pibar_v = float(w @ pi)
        signal = float(w @ (pi - pibar_v) ** 2)
        # noise of the weighted spread: sum w (1 - w) eta
        # (eq-est-noise-moments), eta the unbiased binomial variance
        noise = float(w @ ((1 - w) * pi * (1 - pi) / np.maximum(m - 1, 1)))
        num += n_v * max(signal - noise, 0.0)
        den += n_v * pibar_v * (1 - pibar_v)
    rho2 = num / den if den > 0 else np.nan
    if not np.isfinite(rho2) or rho2 <= 0:
        warnings.warn("The predictors explain no variance of pre-exposure "
                      "net of sampling noise; rho2 set to NaN", stacklevel=2)
        rho2 = np.nan
    return dict(pibar=pibar, rho2=float(rho2), cells=len(cells),
                adjustment_cells=len(set(v_keys)), n_a=n_a)


# ---------------------------------------------------------------------
# Calculator
# ---------------------------------------------------------------------
class calculate():

    def __init__(self, *, n=None, n_a=None, effect=None,
                 pibar=.5, rho2=.10, cells=16, adjustment_cells=1, q=Q,
                 sigma=SIGMA,
                 alpha=ALPHA, power=POWER, R=R_TARGET, safety=SAFETY,
                 parameter=PARAMETERS, round_to=1):
        '''
        Sample size, smallest detectable effect or power for the
        stratum effects tau_E0 and delta_1 of the pre-exposure design.

        Give `effect` to obtain the samples n and n_a; give `n` (and
        `n_a`) to obtain the smallest detectable effect; give `n` and
        `effect` to obtain the power. Any numeric input may be a list;
        the table then has one row per combination of the listed
        values and per parameter.

        Input
        -----
        n        experimental sample (both arms).
        n_a      pre-exposure sample. When omitted, the reliability
                 target `R` is used and the n_a that attains it is
                 reported; when given, the expected reliability of
                 that sample replaces `R`.
        effect   stratum effect to detect, in outcome units (in SD of
                 the outcome when sigma = 1). The same value is used
                 for tau_E0 and delta_1; list two designs to differ.
        pibar    share pre-exposed in the population (default 0.5).
        rho2     share of the variance of pre-exposure explained by
                 the predictors Z within the adjustment cells: the R^2
                 of P on the Z groups (default 0.10; a handful of
                 binary predictors of political awareness typically
                 gives 0.05 to 0.20). Obtain pibar and rho2 from a
                 pilot with `pilot`.
        cells    number of (z, v) cells of the pre-exposure model
                 (default 16).
        adjustment_cells  number of V cells among them (default 1).
                 The n_a rule uses cells - adjustment_cells = M (K - 1)
                 (eq-os-na-rule); the application has 16 cells in 2
                 adjustment cells.
        q        share of the experiment exposed (default 0.5).
        sigma    residual standard deviation of the outcome (default
                 0.2); the effect is converted to d = effect / sigma
                 SD. Set sigma = 1 to give effects in SD units; for a
                 binary outcome use sqrt(p (1 - p)).
        alpha    two-sided test level (default 0.05).
        power    target power (default 0.80). Ignored when both n and
                 effect are given (power is then the output).
        R        target expected reliability of the pre-exposure rates
                 (default 0.90), used when n_a is not given.
        safety   margin on the multiplier (default 1.25, calibrated by
                 simulation at R = 0.90; about 1.10 suffices at
                 R >= 0.95, and 1.30 at 0.85).
        parameter  'tau_E0', 'delta_1' or both (default).
        round_to   the samples are rounded up to a multiple of this
                 (default 1).

        Output
        ------
        An object with:
          .mode    'n', 'effect' or 'power', the quantity solved for.
          .table   tibble, one row per design and parameter, with the
                   inputs, the reliability R used, the multiplier
                   kappa, the benchmark sample n_obs (pre-exposure
                   observed), and the solved quantity:
                     mode 'n'      n_a, n
                     mode 'effect' effect, d (in SD), and effect_obs,
                                   d_obs of the benchmark with the same
                                   n
                     mode 'power'  power and power_obs of the benchmark
          .tidy()  the table.
          .summary()  print the table with the varying inputs.
        A warning is issued when the reliability falls below 0.85 (the
        margin no longer covers the simulated excess) or 0.70 (the
        design should not be fielded).
        '''
        given = dict(n=n, n_a=n_a, effect=effect, pibar=pibar, rho2=rho2,
                     cells=cells, adjustment_cells=adjustment_cells, q=q,
                     sigma=sigma, alpha=alpha, power=power, R=R,
                     safety=safety)
        if n is None and effect is None:
            raise ValueError("Give `effect` (to solve for n), `n` (to solve "
                             "for the detectable effect) or both (power)")
        self.mode = ('n' if n is None else
                     'effect' if effect is None else 'power')
        self.parameters = _as_list(parameter)
        bad = set(self.parameters) - set(PARAMETERS)
        if bad:
            raise ValueError(f"parameter must be among {PARAMETERS}; "
                             f"got {sorted(bad)}")
        self.n_a_given = n_a is not None
        self.round_to = int(round_to)
        if self.n_a_given:
            given['R'] = None         # replaced by the expected reliability
        if self.mode == 'power':
            given['power'] = None     # the output
        self.inputs = {k: self._values(k, v) for k, v in given.items()}
        self.varying = [k for k, v in self.inputs.items()
                        if v is not None and len(v) > 1]
        rows = [self._row(dict(zip(INPUTS, combo)), par)
                for combo in it.product(*[self.inputs[k] or [None]
                                          for k in INPUTS])
                for par in self.parameters]
        self.table = self._tibble(rows)
        self._check_reliability()

    # -----------------------------------------------------------------
    @staticmethod
    def _values(name, v):
        if v is None:
            return None
        arr = np.atleast_1d(np.asarray(v, dtype=float)).ravel()
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name!r} must be finite; got {v!r}")
        if name in RANGES:
            lo, hi, kind = RANGES[name]
            ok = (arr > lo) & ((arr <= hi) if kind == 'left' else (arr < hi))
            if not ok.all():
                raise ValueError(f"{name!r} must be in ({lo}, {hi}"
                                 f"{']' if kind == 'left' else ')'}; "
                                 f"got {v!r}")
        elif name == 'effect':
            if np.any(arr == 0):
                raise ValueError("`effect` must be non-zero")
            arr = np.abs(arr)
        elif name == 'safety':
            if np.any(arr < 1):
                raise ValueError("`safety` must be at least 1")
        elif np.any(arr <= 0):
            raise ValueError(f"{name!r} must be positive; got {v!r}")
        return arr.tolist()

    def _row(self, g, par):
        s = share(g['pibar'], par)
        if self.n_a_given:
            n_a = g['n_a']
            R = expected_reliability(g['rho2'], n_a, g['cells'],
                                     g['adjustment_cells'])
        else:
            R = g['R']
            n_a = n_pre(g['rho2'], g['cells'], R, g['adjustment_cells'])
        k = kappa(g['pibar'], g['rho2'], R, par)
        out = {'parameter': par,
               **{key: g[key] for key in INPUTS if g[key] is not None},
               'R': R, 'kappa': k, 'n_a': self._ceil(n_a)}
        if self.mode == 'n':
            d = g['effect'] / g['sigma']
            n_obs = n_observed(d, s, g['alpha'], g['power'], g['q'])
            out.update(d=d, n_obs=self._ceil(n_obs),
                       n=self._ceil(g['safety'] * k * n_obs))
        else:
            n_obs = g['n'] / (g['safety'] * k)
            out['n'] = int(g['n'])
            if self.mode == 'effect':
                d = mde_observed(n_obs, s, g['alpha'], g['power'], g['q'])
                d_obs = mde_observed(g['n'], s, g['alpha'], g['power'],
                                     g['q'])
                out.update(n_obs=n_obs, d=d, effect=d * g['sigma'],
                           d_obs=d_obs, effect_obs=d_obs * g['sigma'])
            else:
                d = g['effect'] / g['sigma']
                out.update(n_obs=n_obs, d=d,
                           power=power_observed(n_obs, d, s, g['alpha'],
                                                g['q']),
                           power_obs=power_observed(g['n'], d, s,
                                                    g['alpha'], g['q']))
        return out

    def _ceil(self, x):
        return int(self.round_to * np.ceil(x / self.round_to))

    def _tibble(self, rows):
        first = ['parameter'] + [k for k in INPUTS if k in self.varying]
        by_mode = {'n': ['R', 'kappa', 'n_obs', 'n_a', 'n'],
                   'effect': ['R', 'kappa', 'n_obs', 'effect', 'd',
                              'effect_obs', 'd_obs'],
                   'power': ['R', 'kappa', 'n_obs', 'power', 'power_obs']}
        df = pl.DataFrame(rows, infer_schema_length=None)
        order = list(dict.fromkeys(first + by_mode[self.mode] + df.columns))
        return tp.tibble(df.select(order))

    def _check_reliability(self):
        R = self.table.to_polars()['R'].to_numpy()
        if R.min() < R_FLOOR:
            warnings.warn(
                f"Expected reliability of the pre-exposure rates below "
                f"{R_FLOOR} in some designs (min {R.min():.2f}); the "
                f"design should not be fielded there. Raise n_a or rho2",
                stacklevel=3)
        elif R.min() < R_MARGIN:
            warnings.warn(
                f"Expected reliability below {R_MARGIN} in some designs "
                f"(min {R.min():.2f}); the safety margin of "
                f"{max(self.inputs['safety']):.2f} does not cover the "
                f"excess of the simulated multipliers over the rule at "
                f"that reliability (up to 1.71 between 0.70 and 0.85)",
                stacklevel=3)

    # -----------------------------------------------------------------
    def tidy(self):
        '''The table of designs (tibble).'''
        return self.table

    def summary(self, n=None, verbose=False):
        '''
        Print the designs: the parameter, the varying inputs and the
        solved quantities. `n` limits the rows printed (None for all);
        verbose=True adds a legend of every element shown.
        '''
        df = self.table.to_polars()
        rows = list(df.iter_rows(named=True))
        shown = rows if n is None else rows[:n]
        fixed = {k: v[0] for k, v in self.inputs.items()
                 if v is not None and len(v) == 1}
        cols = ['parameter'] + self.varying
        cols += {'n': ['n_a', 'R', 'kappa', 'n_obs', 'n'],
                 'effect': ['n_a', 'R', 'kappa', 'n_obs', 'effect',
                            'effect_obs'],
                 'power': ['n_a', 'R', 'kappa', 'n_obs', 'power',
                           'power_obs']}[self.mode]
        if self.mode == 'effect' and any(s != 1 for s in self.inputs['sigma']):
            cols += ['d', 'd_obs']
        cols = [c for c in dict.fromkeys(cols) if c in df.columns]
        widths = {c: max(len(c), max(len(self._fmt(c, r[c])) for r in shown))
                  for c in cols}
        title = {'n': "Sample sizes for the stratum effects",
                 'effect': "Smallest detectable stratum effects",
                 'power': "Power against the stratum effects"}[self.mode]
        n_a_note = ("n_a given; R is its expected reliability"
                    if self.n_a_given else
                    "n_a sized for the target reliability R")
        s = ['=' * 80, f"{title} (mode: {self.mode})", '-' * 80,
             "fixed: " + ", ".join(f"{k} = {self._fmt(k, v)}"
                                   for k, v in fixed.items()),
             n_a_note + "; n_obs is the benchmark with pre-exposure observed",
             '',
             ' '.join(f"{c:>{widths[c]}}" for c in cols), '-' * 80]
        for r in shown:
            s.append(' '.join(f"{self._fmt(c, r[c]):>{widths[c]}}"
                              for c in cols))
        if len(rows) > len(shown):
            s.append(f"... {len(rows) - len(shown)} more rows in .table")
        if verbose:
            s += ['-' * 80, "Legend"]
            s += [f"  {k:<10} {LEGEND[k]}"
                  for k in dict.fromkeys(cols + list(fixed)) if k in LEGEND]
            s += [f"  {'mode':<10} {MODES[self.mode]}",
                  f"  {'fixed':<10} inputs with a single value; the "
                  f"columns are the inputs given as lists"]
        s.append('=' * 80)
        print('\n'.join(s))

    @staticmethod
    def _fmt(col, v):
        if v is None:
            return '-'
        if col in ('n', 'n_a', 'cells', 'adjustment_cells') or (col == 'n_obs' and
                                             isinstance(v, int)):
            return f"{int(v):,}"
        if col == 'n_obs':
            return f"{v:,.0f}"
        if col in ('kappa',):
            return f"{v:.2f}"
        if isinstance(v, str):
            return v
        return f"{v:.3f}"
