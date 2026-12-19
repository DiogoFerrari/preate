'''
Estimation, inference, diagnostics and sensitivity for the
pre-exposure design (.notes/01-notation-id-est-sensitivity.org,
section "Estimation, inference, diagnostics").

Targets: the triad (tau_E0, delta_1, pi), the gap Delta_10 = delta_1 -
tau_E0, the ATE, and their per-V-cell versions.

Pipeline (cell-by-cell, Steps E1-E5 of the notes)
-------------------------------------------------
E1  pi_hat(z, v)      pre-exposure sample cell means of P (saturated),
                      or an additive LPM/logit in Z and V dummies
E2  tau_hat(z, v)     treated-control mean difference per cell in the
                      experiment, with variance nu_hat(z, v)
E3  line within v     weighted least squares of tau_hat(z, v) on
                      (1, pi_hat(z, v)) with weights w_z = p_hat(z|v)
                      a(v) = tau_E0(v), a(v) + b(v) = delta_1(v)
E4  attenuation       reliability R(v) of pi_hat across z; corrected
                      b^c = b / R, a^c = taubar - b^c pibar
E5  stratum averages  tau_E0 = sum_v w0(v) a(v), delta_1 = sum_v w1(v)
                      (a(v) + b(v)), with w0, w1 the stratum shares
                      built from the experimental cell shares and pi_hat

Inference: stratified two-sample bootstrap (resample within (z, v, E)
cells in the experiment and within (z, v) cells in the pre-exposure
sample, independently), replaying the whole pipeline. The intervals of
the corrected targets are pivoted on the uncorrected estimate, where
the replicates centre (resampled pi_hat carries a second layer of
sampling error that the replicate correction removes). Analytical
delta-method standard errors per v are also reported, split into the
experimental and pre-exposure-sample contributions.

Precision: tau_E0 and delta_1 extrapolate the within-v line to pi = 0
and pi = 1, so their standard errors are about pibar / sigma_pi times
the ATE's (2-3 in typical designs) even with pi known. Noise in pi_hat
adds to that through the attenuation correction 1/R: with the
saturated pi model and few pre-exposure observations per (z, v) cell,
R is itself noisy and the corrected estimates are much more variable
than the bootstrap reports. A warning is issued when the pooled
reliability is below R_POOL_WARN; prefer model_pre='logit' (or 'lpm')
or a larger pre-exposure sample in that case.

Diagnostics: balance and assignment rates; support of the experimental
cells in the pre-exposure sample; the pi_hat(z, v) table with spread,
reliability and weight shares; the bootstrap linearity test under a
null that treats pi_hat as estimated; sharp-bounds intersection per v
(falsification of separability with two or more Z levels); anchor
cells (pi_hat near 0 or 1).

Population parameters: tau_E = E[tau_E(X)] and delta = E[delta(X)]
over the whole population, with Delta = delta - tau_E. Under
pre-exposure mean independence tau_E(v) = tau_E0(v) and delta(v) =
delta_1(v), so they are the same per-v lines averaged with the
experimental weights p(v) instead of the stratum weights (the
leverage-trimmed share under p(v) is reported with the other two).
They differ from the stratum parameters when pi(v) varies across v.

Bounds (`bounds`, and the bound_* columns of `estimates`): the sharp
bounds of each cell (transport only: no separability, no relevance)
are pooled into bounds on the aggregate parameters. For the stratum
parameters tau_E0 = E[tau_E0(X) | P = 0] and delta_1 = E[delta_1(X) |
P = 1] the weights are those of the strata, p(z, v)(1 - pi(z, v)) and
p(z, v) pi(z, v); Delta_10 is the difference. For the population
parameters tau_E = E[tau_E(X)] and delta = E[delta(X)], under
pre-exposure mean independence tau_E(x) = tau_E0(x) and delta(x) =
delta_1(x) in every cell, so the same cell bounds apply with the
population weights p(z, v); Delta = delta - tau_E. The two pairs
coincide when pi(z, v) is constant. Each endpoint carries the basic
bootstrap interval of the identified set (ci_low, ci_high). The
bounds are what the data say without separability; the point
estimates are what separability buys.

Sensitivity: critical values of the violation slope B, robustness
values RV (in outcome units) with their raw upper bounds, external
benchmark k = RV / sigma_V against every measured modifier in V (the
strongest, or `benchmark`, is the reference), and bias-adjusted
estimates over a grid of B. For the population parameters the
analysis is selection on gains (`sensitivity.population`): the
contrast gamma between the strata at the same profile that nulls each
conclusion, RV = |tau_E| / pi, |delta| / (1 - pi), |Delta|, with k
against the same benchmark, the identified between-cell gap G =
tau_E - tau_E0 (delta - delta_1) in gamma units as internal benchmark
(fragile when RV < |gamma_between|), and the range bound 2W.

Selection of Z and V (`select`): given candidate lists, every
admissible (Z subset, V subset) pair is fit with a short bootstrap and
ranked first by the diagnostics gates (linearity, pooled reliability,
trimmed leverage, support, bounds falsification net of sampling noise)
and then by the width of the intervals of the strata parameters
tau_E0 and delta_1, the main criterion; the best pair is refit with
the full bootstrap. The robustness values are reported for every pair
and can be gated on request.

Caveats
-------
- The RVs use sigma_pi and sigma_e net of the sampling noise of
  pi_hat and tau_hat (by_v: sigma_pi_c, sigma_e_c; the raw sigma_pi,
  sigma_e are shown alongside). Their intervals are basic-bootstrap on
  the squared scale, so a lower endpoint of 0 means the RV is not
  distinguishable from 0 at this sample size.
- The bounds intersection I(v) is the intersection of one interval per
  used cell. With thin cells, cells with pi_hat near 0 or 1 contribute
  near-degenerate intervals and sampling noise alone empties I(v);
  read the intersection together with the bootstrap intervals of its
  endpoints (by_v: I_*_low / I_*_high) and the anchor-cell table.
- The pooled sharp bounds are plug-in averages of per-cell trimmed
  means, which are inward-biased in thin cells (with a binary Y a
  cell endpoint sits at 0 or 1 and can only move inward); the point
  bound is therefore too narrow at small cell sizes. The interval of
  the set (bound_ci_low, bound_ci_high) is the basic bootstrap
  interval, which reflects the replicates outward and covers the
  population bound; read the point bound together with it.
- V must be discrete; coarsen a continuous V before calling. The
  continuous-V parametric specification of the notes is not
  implemented.

Example
-------
>>> from preate import simulate, estimate
>>> sim = simulate.data(n_exp=4000, n_pre=2000, seed=1)
>>> fit = estimate.ate(sim.data['exp'], sim.data['pre'], Y='Y', E='E', P='P',
...                    Z=['interest', 'education'],
...                    V=['partisanship', 'ideology'], boot=1000, seed=1)
>>> # or, equivalently, estimate.ate(sim.data, ...) with the dict
>>> fit.estimates        # tibble: parameter, estimate, se, low, high,
...                      # bound_low/high (pooled sharp bounds) + their CI;
...                      # strata (tau_E0, delta_1) and population (tau_E, delta)
>>> fit.bounds           # sharp bounds of the stratum and population parameters
>>> fit.by_v             # per-V-cell lines, leverage, sensitivity
>>> fit.cells            # the pi_hat(z, v) / tau_hat(z, v) table
>>> fit.compare(sim)     # error and coverage against the simulated truth
>>> fit.sensitivity.tidy()     # pooled RV, raw bound, B*, sigma_V, k
>>> fit.sensitivity.summary()  # + RVs with CIs, k for every V variable
>>> fit.summary()          # add diagnostics=True, sensitivity=True; bounds=False
>>> fit.power_parameters   # n, n_a, pibar, rho2, cells, q, sigma for power.calculate
>>> sel = estimate.select(sim.data, Y='Y', E='E', P='P',
...                       Z=['interest', 'education'],
...                       V=['partisanship', 'ideology'], seed=1)
>>> sel.summary()        # ranked combinations; sel.fit is the refit
'''

import inspect
import textwrap
import warnings

import numpy as np
import polars as pl
from scipy import stats
import tidypolars4sci as tp


POSITIVE_LABELS = {'1', 'yes', 'y', 'true', 't', 'favor', 'favour',
                   'exposed', 'treated', 'treatment', 'pre-exposed',
                   'preexposed', 'know', 'knows', 'aware', 'high'}

MAIN_PARAMETERS = ['pi', 'ate', 'tau_E0', 'delta_1', 'Delta_10',
                   'tau_E', 'delta', 'Delta',
                   'tau_E0_unc', 'delta_1_unc', 'Delta_10_unc',
                   'tau_E_unc', 'delta_unc', 'Delta_unc']
# population parameters (weights p(v); add pre-exposure mean independence)
POPULATION_PARAMETERS = ['tau_E', 'delta', 'Delta']
# TeX labels of the parameters for plots
PARAMETER_TEX = {'pi': r'$\pi$', 'ate': r'ATE $\tau$',
                 'tau_E0': r'$\tau_0^E$', 'delta_1': r'$\delta_1$',
                 'Delta_10': r'$\Delta_{10}$', 'tau_E': r'$\tau^E$',
                 'delta': r'$\delta$', 'Delta': r'$\Delta$'}
# LaTeX code of every parameter of fit.estimates (fit.parameters_latex)
PARAMETER_LATEX = {'pi': r'$\pi$', 'ate': r'$\tau$',
                   'tau_E0': r'$\tau_0^E$', 'delta_1': r'$\delta_1$',
                   'Delta_10': r'$\Delta_{10}$', 'tau_E': r'$\tau^E$',
                   'delta': r'$\delta$', 'Delta': r'$\Delta$',
                   'tau_E0_unc': r'$\tau_0^{E,\mathrm{unc}}$',
                   'delta_1_unc': r'$\delta_1^{\mathrm{unc}}$',
                   'Delta_10_unc': r'$\Delta_{10}^{\mathrm{unc}}$',
                   'tau_E_unc': r'$\tau^{E,\mathrm{unc}}$',
                   'delta_unc': r'$\delta^{\mathrm{unc}}$',
                   'Delta_unc': r'$\Delta^{\mathrm{unc}}$'}
# parameters with a pooled sharp bound in fit.estimates -> key prefix
BOUNDED_PARAMETERS = {'tau_E0': 'bound_tau_E0', 'delta_1': 'bound_delta_1',
                      'Delta_10': 'bound_Delta_10',
                      'tau_E': 'bound_pop_tau_E', 'delta': 'bound_pop_delta',
                      'Delta': 'bound_pop_Delta'}
# rows of fit.bounds: (parameter, target, key prefix in _point)
BOUND_ROWS = [('tau_E0', 'stratum', 'bound_tau_E0'),
              ('delta_1', 'stratum', 'bound_delta_1'),
              ('Delta_10', 'stratum', 'bound_Delta_10'),
              ('tau_E', 'population', 'bound_pop_tau_E'),
              ('delta', 'population', 'bound_pop_delta'),
              ('Delta', 'population', 'bound_pop_Delta')]

# pooled reliability of pi_hat below which the saturated pi model warns
R_POOL_WARN = 0.7


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _to_polars(df):
    if hasattr(df, 'to_polars'):
        return pl.DataFrame(df.to_polars())
    if isinstance(df, pl.DataFrame):
        return df
    try:
        import pandas as pd
        if isinstance(df, pd.DataFrame):
            return pl.from_pandas(df)
    except ImportError:
        pass
    raise TypeError("data must be a tidypolars4sci tibble, a polars "
                    "DataFrame or a pandas DataFrame")


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return list(x)


def _binary(series, name, level=None):
    '''Code a binary column as 0/1. Returns (int array, label coded 1).'''
    dt = series.dtype
    if dt == pl.Boolean:
        return series.cast(pl.Int64).to_numpy().astype(int), True
    if dt.is_numeric():
        x = series.cast(pl.Float64).to_numpy()
        if level is not None:
            return (x == float(level)).astype(int), level
        vals = set(np.unique(x[~np.isnan(x)]).tolist())
        if not vals <= {0.0, 1.0}:
            raise ValueError(f"{name!r} is numeric but not 0/1; pass "
                             f"levels={{{name!r}: <value coded 1>}}")
        return x.astype(int), 1
    labels = np.array(series.cast(pl.Utf8).to_list(), dtype=object)
    uniq = sorted({u for u in labels if u is not None})
    if level is None:
        if len(uniq) != 2:
            raise ValueError(f"{name!r} must have exactly 2 levels, "
                             f"found {uniq}")
        if dt == pl.Enum:
            cats = list(dt.categories)
            level = [c for c in cats if c in uniq][-1]
        else:
            match = [u for u in uniq if str(u).lower() in POSITIVE_LABELS]
            level = match[0] if len(match) == 1 else uniq[-1]
    return (labels == str(level)).astype(int), level


def _keys(df, cols):
    '''Tuples of level values per row (empty tuple when cols is empty).'''
    n = df.height
    if not cols:
        return [()] * n
    return list(zip(*[df[c].to_list() for c in cols]))


def _sorted_levels(keys):
    uniq = list(set(keys))
    try:
        return sorted(uniq)
    except TypeError:
        return sorted(uniq, key=lambda t: tuple(str(x) for x in t))


def _label(t):
    return 'all' if len(t) == 0 else '|'.join(str(x) for x in t)


def _nan(n):
    return np.full(n, np.nan)


def _safe_div(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.asarray(a, dtype=float) / np.asarray(b, dtype=float)
    return out


# ---------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------
class ate():

    def __init__(self, data_exp, data_pre=None, *,
                 Y='Y', E='E', P='P', Z=None, V=None, levels=None,
                 method='cells', model_pre='saturated', weights='shares',
                 correct=True, R_floor=.3, min_cell_pre=5, min_cell_exp=2,
                 exclude_anchors=False, anchor_z=2.0,
                 boot=2000, boot_pre='nonparametric',
                 ci=.95, ci_method='percentile',
                 linearity_boot=None, benchmark=None,
                 B_grid=None, seed=None):
        '''
        Estimate (tau_E0, delta_1, pi) from an experimental sample and a
        pre-exposure sample.

        Input
        -----
        data_exp  experimental sample (tibble / polars / pandas) with
                  Y, E, Z and V; or a dict {'exp': ..., 'pre': ...} such
                  as simulate.data(...).data, in which case data_pre is
                  taken from the dict.
        data_pre  pre-exposure sample with P, Z and V.

        Y, E, P  column names of the outcome, the exposure (0/1 or two
                 labels) and the pre-exposure indicator (same).
        Z        list of column names of the pre-exposure predictors
                 (discrete). Required.
        V        list of column names of the adjustment variables
                 (discrete). None for the unconditional analysis.
        levels   dict {column: label coded 1} to override the automatic
                 coding of Y (if binary), E and P. By default the level
                 matching a positive label (yes/1/true/favor/...) or the
                 last level is coded 1; the coding is printed in the
                 summary.

        method   'cells': the cell-by-cell estimator (Steps E1-E5).
                 'regression': the interaction outcome model, baseline
                 saturated in (z, v) cells, E x [beta_0v + beta_piv
                 pi_hat] with V saturated (eq. linear-model-full-v);
                 everything else (R, weights, aggregation) is shared.
        model_pre  'saturated' (cell means of P; default), 'lpm' or
                 'logit' (additive in Z and V dummies; extrapolates to
                 experimental cells missing from the pre-exposure
                 sample, at the cost of the functional form). Prefer
                 'logit' or 'lpm' when the pre-exposure sample is thin
                 per cell (a warning reports a low pooled reliability):
                 the saturated pi_hat is then noisy and the attenuation
                 correction inflates the variance of tau_E0 and delta_1.
        weights  cell weights within v for the line of Step E3:
                 'shares' p_hat(z|v) (default), 'blocked'
                 p_hat(z|v) q(1-q), or 'ivw' 1/nu_hat.
        correct  apply the attenuation correction of Step E4. Both the
                 corrected (main) and uncorrected estimates are kept.
        R_floor  rows v with reliability R(v) below this are treated as
                 lacking leverage and trimmed from the stratum averages
                 (their weight share is reported).
        min_cell_pre  cells (z, v) with fewer pre-exposure-sample
                 observations are dropped (saturated model only).
        min_cell_exp  minimum experimental observations per arm and
                 cell.
        exclude_anchors  drop anchor cells (pi_hat within anchor_z
                 standard errors of 0 or 1) from the line, so the
                 anchor comparison is out of sample.

        boot     bootstrap replications (0 to skip). boot_pre is
                 'nonparametric' (resample within cells) or 'parametric'
                 (binomial draws of the cell means).
        ci       confidence level. ci_method 'percentile', 'bc'
                 (bias-corrected percentile) or 'normal'. With
                 correct=True the intervals of tau_E0, delta_1 and
                 Delta_10 (aggregate and per v) under 'percentile' and
                 'bc' are pivoted on the uncorrected estimate, where
                 the bootstrap replicates centre.
        linearity_boot  replications for the linearity test null
                 (default: boot).
        benchmark  name of the V variable used as external benchmark
                 for the robustness values; default: the strongest.
        B_grid   grid of violation slopes for the bias-adjusted curves
                 (default: 41 points between -2|b| and 2|b|).
        seed     integer seed.

        Output
        ------
        An object with tibbles `estimates`, `bounds`, `by_v`, `cells`,
        `sensitivity`, `bias_adjusted`, dicts `diagnostics`, `boot`
        (replicates), `info`, `parameters_latex` (LaTeX code of each
        parameter of `estimates`, e.g. 'tau_E0': '$\\tau_0^E$'), the
        property `power_parameters` (planning inputs of
        `power.calculate` estimated from the fit), and the method
        `ar_set()` (identification-robust confidence sets of the
        per-row stratum effects).
        '''
        self.rng = np.random.default_rng(seed)
        self.opts = dict(method=method, model_pre=model_pre,
                         weights=weights, correct=correct,
                         R_floor=R_floor, min_cell_pre=min_cell_pre,
                         min_cell_exp=min_cell_exp,
                         exclude_anchors=exclude_anchors,
                         anchor_z=anchor_z, boot=boot, boot_pre=boot_pre,
                         ci=ci, ci_method=ci_method,
                         linearity_boot=boot if linearity_boot is None
                         else linearity_boot, benchmark=benchmark,
                         seed=seed)
        if boot_pre == 'parametric' and model_pre != 'saturated':
            warnings.warn("boot_pre='parametric' applies to the saturated "
                          "pi model; using nonparametric resampling")
            self.opts['boot_pre'] = 'nonparametric'
        if method not in ('cells', 'regression'):
            raise ValueError("method must be 'cells' or 'regression'")
        if model_pre not in ('saturated', 'lpm', 'logit'):
            raise ValueError("model_pre must be saturated, lpm or logit")
        if weights not in ('shares', 'blocked', 'ivw'):
            raise ValueError("weights must be shares, blocked or ivw")

        if isinstance(data_exp, dict):
            data_pre = data_exp['pre']
            data_exp = data_exp['exp']
        if data_pre is None:
            raise ValueError("The pre-exposure sample `data_pre` is required")
        self.names = dict(Y=Y, E=E, P=P, Z=_as_list(Z), V=_as_list(V))
        if not self.names['Z']:
            raise ValueError("At least one Z variable is required")
        self.levels = dict(levels or {})
        self.parameters_latex = dict(PARAMETER_LATEX)

        self._prepare(_to_polars(data_exp), _to_polars(data_pre))
        self._point = self._fit(self._exp_moments(self._y),
                                self._pre_moments(self._p), self._y)
        self._check_pre_noise()
        self._bootstrap()
        self._linearity_test()
        self._tables()
        self._diagnostics()
        self._sensitivity(B_grid)

    def _check_pre_noise(self):
        '''
        Warn when pi_hat is too noisy for the attenuation correction to
        be reliable: with the saturated pi model and few pre-exposure
        observations per cell, the reliability R is itself noisy and
        dividing by it inflates the variance of tau_E0 and delta_1 well
        beyond what the bootstrap reports (its replicates centre on the
        uncorrected line; see `_ci`). Triggered by a pooled reliability
        below R_POOL_WARN.
        '''
        pt = self._point
        R = float(pt['R_pool'])
        if self.opts['model_pre'] != 'saturated' or not np.isfinite(R):
            return
        if R >= R_POOL_WARN:
            return
        n_a = pt['n_a'][pt['use']]
        mean_na = float(n_a.mean()) if len(n_a) else np.nan
        warnings.warn(
            f"Pooled reliability of pi_hat is {R:.2f} (mean {mean_na:.0f} "
            "pre-exposure observations per used cell): the attenuation "
            "correction of tau_E0 and delta_1 is noisy and their bootstrap "
            "intervals may undercover. Use a parametric pi model "
            "(model_pre='logit' or 'lpm') or a larger pre-exposure sample.",
            stacklevel=3)

    # =================================================================
    # Data preparation
    # =================================================================
    def _prepare(self, exp, pre):
        nm = self.names
        for c in [nm['Y'], nm['E']] + nm['Z'] + nm['V']:
            if c not in exp.columns:
                raise KeyError(f"{c!r} not in the experimental sample")
        for c in [nm['P']] + nm['Z'] + nm['V']:
            if c not in pre.columns:
                raise KeyError(f"{c!r} not in the pre-exposure sample")
        keep = [nm['Y'], nm['E']] + nm['Z'] + nm['V']
        exp = exp.select(keep).drop_nulls()
        pre = pre.select([nm['P']] + nm['Z'] + nm['V']).drop_nulls()
        self.n = {'exp': exp.height, 'pre': pre.height}

        # outcome
        ys = exp[nm['Y']]
        if ys.dtype.is_numeric() or ys.dtype == pl.Boolean:
            y = ys.cast(pl.Float64).to_numpy()
            self.coding = {'Y': 'numeric'}
        else:
            yb, lab = _binary(ys, nm['Y'], self.levels.get(nm['Y']))
            y = yb.astype(float)
            self.coding = {'Y': f'1 = {lab!r}'}
        e, elab = _binary(exp[nm['E']], nm['E'], self.levels.get(nm['E']))
        p, plab = _binary(pre[nm['P']], nm['P'], self.levels.get(nm['P']))
        self.coding['E'] = f'1 = {elab!r}'
        self.coding['P'] = f'1 = {plab!r}'
        self.y_binary = set(np.unique(y).tolist()) <= {0.0, 1.0}

        # cells
        zk_e, zk_p = _keys(exp, nm['Z']), _keys(pre, nm['Z'])
        vk_e, vk_p = _keys(exp, nm['V']), _keys(pre, nm['V'])
        self.zlevels = _sorted_levels(zk_e + zk_p)
        self.vlevels = _sorted_levels(vk_e + vk_p)
        zmap = {k: i for i, k in enumerate(self.zlevels)}
        vmap = {k: i for i, k in enumerate(self.vlevels)}
        K, M = len(self.zlevels), len(self.vlevels)
        self.K, self.M, self.C = K, M, K * M
        C = self.C
        self.cell_z = np.repeat(np.arange(K), M)
        self.cell_v = np.tile(np.arange(M), K)
        cell_e = np.array([zmap[z] * M + vmap[v] for z, v in zip(zk_e, vk_e)])
        cell_p = np.array([zmap[z] * M + vmap[v] for z, v in zip(zk_p, vk_p)])

        # experimental sample sorted by (cell, arm)
        key = cell_e * 2 + e
        order = np.argsort(key, kind='stable')
        self._key = key[order]
        self._y = y[order]
        self._e = e[order]
        self._cell_u = cell_e[order]
        self._ksize = np.bincount(self._key, minlength=2 * C)
        self._kstart = np.concatenate([[0], np.cumsum(self._ksize)[:-1]])
        self._ustart = self._kstart[self._key]
        self._usize = self._ksize[self._key]

        # pre-exposure sample sorted by cell
        order = np.argsort(cell_p, kind='stable')
        self._p = p[order].astype(float)
        self._cell_p = cell_p[order]
        self._psize = np.bincount(self._cell_p, minlength=C)
        self._pstart = np.concatenate([[0], np.cumsum(self._psize)[:-1]])
        self._pustart = self._pstart[self._cell_p]
        self._pusize = self._psize[self._cell_p]

        # design for the additive pre-exposure model
        if self.opts['model_pre'] != 'saturated':
            self._Xpre = self._additive_design(self._cell_p)
            self._Xcell = self._additive_design(np.arange(C))
            # a cell's pi is identified only if its design row lies in
            # the row space of the pre-exposure design (e.g. not when
            # its Z or V level is absent from the pre-exposure sample)
            X, Xc = self._Xpre, self._Xcell
            resid = Xc - Xc @ np.linalg.pinv(X) @ X
            self._pi_ident = np.max(np.abs(resid), axis=1) < 1e-8

        # raw covariate tables for balance diagnostics
        self._exp_df = exp.with_columns(pl.Series('_E', e))
        self._pre_df = pre

    def _additive_design(self, cells):
        z = self.cell_z[cells]
        v = self.cell_v[cells]
        cols = [np.ones(len(cells))]
        for k in range(1, self.K):
            cols.append((z == k).astype(float))
        for m in range(1, self.M):
            cols.append((v == m).astype(float))
        return np.column_stack(cols)

    # =================================================================
    # Moments
    # =================================================================
    def _exp_moments(self, y):
        '''Per (cell, arm): n, mean, variance. Arrays of shape (C, 2).'''
        C2 = 2 * self.C
        n = self._ksize.astype(float)
        s1 = np.bincount(self._key, y, minlength=C2)
        s2 = np.bincount(self._key, y * y, minlength=C2)
        with np.errstate(divide='ignore', invalid='ignore'):
            ybar = s1 / n
            var = (s2 - n * ybar ** 2) / (n - 1)
        return {'n': n.reshape(self.C, 2), 'ybar': ybar.reshape(self.C, 2),
                'var': var.reshape(self.C, 2)}

    def _pre_moments(self, p):
        n_a = self._psize.astype(float)
        if self.opts['model_pre'] == 'saturated':
            pi = _safe_div(np.bincount(self._cell_p, p, minlength=self.C),
                           n_a)
            return {'n_a': n_a, 'pi': pi}
        pi, eta, Sigma = self._fit_pi_model(p)
        return {'n_a': n_a, 'pi': pi, 'eta': eta, 'Sigma': Sigma}

    def _fit_pi_model(self, p):
        '''Additive pre-exposure model. Returns (pi_hat, Var(pi_hat))
        per cell; the variance is HC0 for the LPM and the inverse
        Fisher information for the logit (delta method to the
        probability scale).'''
        X, Xc = self._Xpre, self._Xcell
        if self.opts['model_pre'] == 'lpm':
            beta = np.linalg.lstsq(X, p, rcond=None)[0]
            r = p - X @ beta
            XtX_inv = np.linalg.pinv(X.T @ X)
            V = XtX_inv @ (X.T * r ** 2) @ X @ XtX_inv
            pi = np.clip(Xc @ beta, 0, 1)
            # x'Vx >= 0 in exact arithmetic; rounding can leave -1e-19
            # when the design is rank deficient and residuals are ~0
            Sigma = Xc @ V @ Xc.T
            eta = np.maximum(np.diag(Sigma), 0)
            return self._unident_nan(pi, eta, Sigma)
        # logit by IRLS
        beta = np.zeros(X.shape[1])
        w = None
        for _ in range(50):
            lin = X @ beta
            mu = 1 / (1 + np.exp(-lin))
            w = mu * (1 - mu) + 1e-10
            z = lin + (p - mu) / w
            new = np.linalg.lstsq(X * np.sqrt(w)[:, None],
                                  z * np.sqrt(w), rcond=None)[0]
            done = np.max(np.abs(new - beta)) < 1e-8
            beta = new
            if done:
                break
        V = np.linalg.pinv((X * w[:, None]).T @ X)
        pi = 1 / (1 + np.exp(-(Xc @ beta)))
        D = pi * (1 - pi)
        Sigma = D[:, None] * (Xc @ V @ Xc.T) * D[None, :]
        eta = np.maximum(np.diag(Sigma), 0)
        return self._unident_nan(pi, eta, Sigma)

    def _unident_nan(self, pi, eta, Sigma=None):
        '''NaN out cells whose pi is not identified by the model, so
        they are excluded rather than given a spurious Var of ~0; the
        rows and columns of the covariance of such cells are zeroed.'''
        ok = self._pi_ident
        pi, eta = np.where(ok, pi, np.nan), np.where(ok, eta, np.nan)
        if Sigma is None:
            return pi, eta
        return pi, eta, np.where(ok[:, None] & ok[None, :], Sigma, 0.0)

    def _spread_noise(self, w, eta, Sigma=None):
        '''
        Expected sampling noise in the weighted spread of pi_hat within
        each V row (eq-est-noise-moments):
            sum_z w_z Var(pi_hat_z) - Var(sum_z w_z pi_hat_z),
        which is sum_z w_z (1 - w_z) eta_z with independent cell means
        (saturated pi model) and sum_z w_z eta_z - w' Sigma w when the
        fitted rates are correlated (additive lpm / logit), Sigma being
        their covariance.
        '''
        M, vid = self.M, self.cell_v
        first = np.bincount(vid, w * eta, minlength=M)
        if Sigma is None:
            return first - np.bincount(vid, w ** 2 * eta, minlength=M)
        S = np.nan_to_num(Sigma)
        second = np.array([w[vid == v] @ S[np.ix_(vid == v, vid == v)]
                           @ w[vid == v] for v in range(M)])
        return first - second

    # =================================================================
    # Estimator (one pass over cell moments)
    # =================================================================
    def _fit(self, me, mp, y=None):
        o = self.opts
        C, M, vid = self.C, self.M, self.cell_v
        n0, n1 = me['n'][:, 0], me['n'][:, 1]
        ncell = n0 + n1
        n_a, pi = mp['n_a'], mp['pi']
        tau = me['ybar'][:, 1] - me['ybar'][:, 0]
        nu = _safe_div(me['var'][:, 1], n1) + _safe_div(me['var'][:, 0], n0)
        if 'eta' in mp:
            eta = mp['eta']
        else:
            # unbiased Var(pi_hat) of a cell mean: pi(1-pi)/(n_a-1)
            eta = _safe_div(pi * (1 - pi), np.maximum(n_a - 1, 1))

        ok = ((n0 >= o['min_cell_exp']) & (n1 >= o['min_cell_exp'])
              & np.isfinite(pi) & np.isfinite(tau) & np.isfinite(nu))
        if o['model_pre'] == 'saturated':
            ok &= n_a >= o['min_cell_pre']
        se_pi = np.sqrt(np.where(ok, eta, 0))
        anchor0 = ok & (pi - o['anchor_z'] * se_pi <= 0)
        anchor1 = ok & (pi + o['anchor_z'] * se_pi >= 1)
        use = ok & ~(o['exclude_anchors'] & (anchor0 | anchor1))

        pi_u = np.where(use, pi, 0.0)
        tau_u = np.where(use, tau, 0.0)
        nu_u = np.where(use, nu, 0.0)
        eta_u = np.where(use, eta, 0.0)

        # weights within v
        if o['weights'] == 'shares':
            raw = ncell * use
        elif o['weights'] == 'blocked':
            q = _safe_div(n1, ncell)
            raw = ncell * q * (1 - q) * use
        else:
            raw = _safe_div(use, nu_u)
            raw = np.where(use, raw, 0.0)
        wsum = np.bincount(vid, raw, minlength=M)
        w = _safe_div(raw, wsum[vid])
        w = np.where(use, w, 0.0)

        K_v = np.bincount(vid, use.astype(float), minlength=M)
        pibar = np.bincount(vid, w * pi_u, minlength=M)
        taubar = np.bincount(vid, w * tau_u, minlength=M)
        dpi = np.where(use, pi_u - pibar[vid], 0.0)
        dtau = np.where(use, tau_u - taubar[vid], 0.0)
        Spp = np.bincount(vid, w * dpi ** 2, minlength=M)
        Spt = np.bincount(vid, w * dpi * dtau, minlength=M)
        b = _safe_div(Spt, Spp)
        a = taubar - b * pibar

        if o['method'] == 'regression' and y is not None:
            a_r, b_r = self._regression_line(y, pi_u, use)
            a = np.where(np.isfinite(a_r), a_r, a)
            b = np.where(np.isfinite(b_r), b_r, b)

        resid = np.where(use, tau_u - a[vid] - b[vid] * pi_u, 0.0)
        T = np.bincount(vid, w * resid ** 2, minlength=M)
        # noise term of E[Spp] (eq-est-noise-moments, prop-unbiasedness):
        # sum_z w_z Var(pi_hat_z) - Var(pibar_hat); with independent cell
        # means sum_z w_z (1 - w_z) eta_z, with a parametric pi model the
        # covariance of the fitted rates enters the second term
        noise = self._spread_noise(w, eta_u, mp.get('Sigma'))
        R = 1 - _safe_div(noise, Spp)
        if o['correct']:
            bc = _safe_div(b, R)
        else:
            bc = b.copy()
        ac = taubar - bc * pibar

        row_data = K_v >= 1
        row_ok = (K_v >= 2) & (Spp > 0) & np.isfinite(b) & (R >= o['R_floor'])
        if not o['correct']:
            row_ok = (K_v >= 2) & (Spp > 0) & np.isfinite(b)

        # stratum weights and aggregates
        n_v = np.bincount(vid, ncell, minlength=M)
        p_v = n_v / n_v.sum()
        p_data = np.where(row_data, p_v, 0.0)
        p_data = p_data / p_data.sum() if p_data.sum() > 0 else p_data
        pi_hat = np.sum(p_data * np.where(row_data, pibar, 0.0))
        w0 = np.where(row_data, p_data * (1 - pibar), 0.0) / (1 - pi_hat)
        w1 = np.where(row_data, p_data * pibar, 0.0) / pi_hat
        ate_hat = np.sum(p_data * np.where(row_data, taubar, 0.0))

        w0_ok = np.where(row_ok, w0, 0.0)
        w1_ok = np.where(row_ok, w1, 0.0)
        p_ok = np.where(row_ok, p_data, 0.0)      # population weights
        trim0 = 1 - w0_ok.sum()
        trim1 = 1 - w1_ok.sum()
        trimp = 1 - p_ok.sum()

        def agg(vals, wt):
            s = wt.sum()
            return np.sum(wt * np.where(row_ok, vals, 0.0)) / s if s > 0 \
                else np.nan

        out = {
            # per cell
            'tau': tau, 'nu': nu, 'pi': pi, 'eta': eta, 'n0': n0, 'n1': n1,
            'n_a': n_a, 'ok': ok, 'use': use, 'w': w, 'resid': resid,
            'anchor0': anchor0, 'anchor1': anchor1,
            # per v
            'K_v': K_v, 'pibar': pibar, 'taubar': taubar, 'Spp': Spp,
            'sigma_pi': np.sqrt(Spp), 'a': a, 'b': b, 'ac': ac, 'bc': bc,
            'T': T, 'sigma_e': np.sqrt(T), 'R': R, 'noise': noise,
            'Sigma': mp.get('Sigma'), 'row_ok': row_ok,
            'row_data': row_data, 'p_v': p_v, 'w0': w0, 'w1': w1,
            'tau_E0_v': ac, 'delta_1_v': ac + bc, 'Delta_10_v': bc,
            'tau_E0_v_unc': a, 'delta_1_v_unc': a + b, 'Delta_10_v_unc': b,
            # aggregates
            'pi_hat': pi_hat, 'ate': ate_hat,
            'tau_E0': agg(ac, w0_ok), 'delta_1': agg(ac + bc, w1_ok),
            'tau_E0_unc': agg(a, w0_ok), 'delta_1_unc': agg(a + b, w1_ok),
            # population parameters: the same lines with weights p(v)
            # (tau_E(v) = tau_E0(v), delta(v) = delta_1(v) under
            # pre-exposure mean independence)
            'tau_E': agg(ac, p_ok), 'delta': agg(ac + bc, p_ok),
            'tau_E_unc': agg(a, p_ok), 'delta_unc': agg(a + b, p_ok),
            'trim_tau_E0': trim0, 'trim_delta_1': trim1, 'trim_pop': trimp,
        }
        out['Delta_10'] = out['delta_1'] - out['tau_E0']
        out['Delta_10_unc'] = out['delta_1_unc'] - out['tau_E0_unc']
        out['Delta'] = out['delta'] - out['tau_E']
        out['Delta_unc'] = out['delta_unc'] - out['tau_E_unc']

        # analytical (delta-method) variances per v, eq. est-gradients
        c = np.where(use, _safe_div(w * dpi, Spp[vid]), 0.0)
        db_dpi = np.where(use, _safe_div(w * (resid - b[vid] * dpi),
                                         Spp[vid]), 0.0)
        da_dtau = np.where(use, w - pibar[vid] * c, 0.0)
        da_dpi = np.where(use, -pibar[vid] * db_dpi - b[vid] * w, 0.0)
        for name, gt, gp in (('b', c, db_dpi), ('a', da_dtau, da_dpi),
                             ('d', da_dtau + c, da_dpi + db_dpi)):
            ve = np.bincount(vid, gt ** 2 * nu_u, minlength=M)
            vp = np.bincount(vid, gp ** 2 * eta_u, minlength=M)
            out[f'var_{name}_exp'] = ve
            out[f'var_{name}_pre'] = vp
            out[f'se_{name}'] = np.sqrt(ve + vp)

        # sensitivity per v (corrected line as input) and pooled
        self._add_sensitivity(out, use_corrected=True)

        # sharp bounds and their intersection per v
        if y is not None:
            self._add_bounds(out, y, pi_u, use)
        return out

    def _regression_line(self, y, pi_u, use):
        '''OLS of eq. linear-model-full-v on units in used cells.'''
        M = self.M
        cells = np.flatnonzero(use)
        if len(cells) == 0:
            return _nan(M), _nan(M)
        keep = use[self._cell_u]
        yy, e, cu = y[keep], self._e[keep], self._cell_u[keep]
        cidx = np.searchsorted(cells, cu)
        vu = self.cell_v[cu]
        vs = np.unique(vu)
        n = len(yy)
        X = np.zeros((n, len(cells) + 2 * len(vs)))
        X[np.arange(n), cidx] = 1.0
        vidx = np.searchsorted(vs, vu)
        X[np.arange(n), len(cells) + vidx] = e
        X[np.arange(n), len(cells) + len(vs) + vidx] = e * pi_u[cu]
        beta = np.linalg.lstsq(X, yy, rcond=None)[0]
        a, b = _nan(M), _nan(M)
        a[vs] = beta[len(cells):len(cells) + len(vs)]
        b[vs] = beta[len(cells) + len(vs):]
        return a, b

    def _add_sensitivity(self, out, use_corrected=True):
        '''
        Robustness values RV = sqrt(B^2 sigma_pi^2 + sigma_e^2), with
        sigma_pi^2 and sigma_e^2 the noise-free dispersions of the cell
        pi and of the cell tau around the line. Their sample analogues
        Spp and T carry the sampling noise of pi_hat and tau_hat, so
        they are corrected by their expected noise:
            Spp_c = Spp - noise      (noise of eq-est-noise-moments)
            T_c   = T - sum w (nu + b_c^2 R eta) (1 - h)
        with h = w (1 + dpi^2 / Spp) the leverage of the cell in the
        line, and errors in pi_hat adding b^2 R eta to its residuals.

        RV_*_sq hold the unclipped squares and RV_*_sq_plug the squares
        with the uncorrected ingredients (Spp, T and the uncorrected
        line): the RV^2 of the bootstrap world, the pivot of the RV
        intervals in _ci.
        '''
        a = out['ac'] if use_corrected else out['a']
        b = out['bc'] if use_corrected else out['b']
        pibar, Spp, T = out['pibar'], out['Spp'], out['T']
        use, w, vid, M = out['use'], out['w'], self.cell_v, self.M
        eta = np.where(use, out['eta'], 0.0)
        nu = np.where(use, out['nu'], 0.0)
        dpi = np.where(use, out['pi'] - pibar[vid], 0.0)
        h = w * (1 + _safe_div(dpi ** 2, Spp[vid]))
        R = out['R']
        Spp_c = Spp - out['noise']
        T_c = T - np.bincount(vid, w * (nu + b[vid] ** 2 * R[vid] * eta)
                              * (1 - h), minlength=M)
        out['sigma_pi_c'] = np.sqrt(np.maximum(Spp_c, 0))
        out['sigma_e_c'] = np.sqrt(np.maximum(T_c, 0))

        def put(name, B, S, T, B0, S0, T0):
            out[f'{name}_sq'] = B ** 2 * S + T
            out[f'{name}_sq_plug'] = B0 ** 2 * S0 + T0
            out[name] = np.sqrt(np.maximum(out[f'{name}_sq'], 0))

        B_tau = _safe_div(-a, pibar)
        B_delta = _safe_div(a + b, 1 - pibar)
        out['B_tau_E0'] = B_tau
        out['B_delta_1'] = B_delta
        out['B_Delta_10'] = b
        a0, b0 = out['a'], out['b']
        put('RV_tau_E0', B_tau, Spp_c, T_c, _safe_div(-a0, pibar), Spp, T)
        put('RV_delta_1', B_delta, Spp_c, T_c,
            _safe_div(a0 + b0, 1 - pibar), Spp, T)
        put('RV_Delta_10', b, Spp_c, T_c, b0, Spp, T)
        ok = out['row_ok']
        p = np.where(ok, out['p_v'], 0.0)
        p = p / p.sum() if p.sum() > 0 else p

        def pool(x):
            return np.sum(p * np.where(ok, x, 0.0))
        Spp_pool, T_pool = pool(Spp), pool(T)
        Spp_pool_c, T_pool_c = pool(Spp_c), pool(T_c)
        A, Bs, pib = out['tau_E0'], out['Delta_10'], out['pi_hat']
        A0, Bs0 = out['tau_E0_unc'], out['Delta_10_unc']
        # a common violation slope B across rows moves the aggregates by
        # q_tau B and -q_delta B (eq-sensitivity-bias-V-averaged): the
        # stratum weights carry pibar(v)(1 - pibar(v)) B; over the
        # retained rows, q_tau = E[pibar(1 - pibar)] / E[1 - pibar] and
        # q_delta = E[pibar(1 - pibar)] / E[pibar] (pi_hat and 1 - pi_hat
        # only when pibar(v) is constant across rows)
        pb_ok = np.where(ok, pibar, 0.0)
        m_pq = np.sum(p * pb_ok * (1 - pb_ok))
        q_tau = _safe_div(m_pq, np.sum(p * np.where(ok, 1 - pibar, 0.0)))
        q_delta = _safe_div(m_pq, np.sum(p * pb_ok))
        out['q_tau_agg'], out['q_delta_agg'] = q_tau, q_delta
        out['sigma_pi_pool'] = np.sqrt(Spp_pool)
        out['sigma_e_pool'] = np.sqrt(T_pool)
        out['sigma_pi_pool_c'] = np.sqrt(max(Spp_pool_c, 0))
        out['sigma_e_pool_c'] = np.sqrt(max(T_pool_c, 0))
        # pooled reliability: share of the pooled spread of pi_hat that
        # is not sampling noise (1 - pooled noise / pooled Spp)
        out['R_pool'] = _safe_div(max(Spp_pool_c, 0), Spp_pool)
        out['B_tau_E0_agg'] = -A / q_tau
        out['B_delta_1_agg'] = (A + Bs) / q_delta
        out['B_Delta_10_agg'] = Bs / (q_tau + q_delta)
        # pooled RV: root of the p(v)-average of sigma_omega(v)^2 at the
        # common critical B (the per-row RVs' root mean square)
        pooled = (Spp_pool_c, T_pool_c)
        put('RV_tau_E0_agg', A / q_tau, *pooled, A0 / q_tau, Spp_pool, T_pool)
        put('RV_delta_1_agg', (A + Bs) / q_delta, *pooled,
            (A0 + Bs0) / q_delta, Spp_pool, T_pool)
        put('RV_Delta_10_agg', Bs / (q_tau + q_delta), *pooled,
            Bs0 / (q_tau + q_delta), Spp_pool, T_pool)
        for k in ('tau_E0', 'delta_1', 'Delta_10'):
            for sfx in ('', '_sq', '_sq_plug'):
                x = np.where(ok, out[f'RV_{k}{sfx}'], np.nan)
                out[f'RV_{k}_worst{sfx}'] = np.nanmin(x) if ok.any() else np.nan

        # population parameters: selection on gains. The sensitivity
        # parameter is the contrast gamma (tau_E1 - tau_E0, or delta_1 -
        # delta_0) between the strata at the same profile, in outcome
        # units: tau_E(gamma) = tau_E + pi gamma, delta(gamma) = delta -
        # (1 - pi) gamma, Delta(gamma) = Delta - gamma (gap-neutral
        # direction). RV_pop = |tau_E| / pi, |delta| / (1 - pi), |Delta|
        # (eq. senspop-rv); the between-cell gap G = tau_E - tau_E0,
        # delta - delta_1 is the identified analogue, and gamma_between =
        # G / pi, -G / (1 - pi) its size in gamma units (eq.
        # senspop-between-gap). The _unc versions are the pivots of _ci.
        q0 = pib if pib > 0 else np.nan
        q1 = 1 - pib if pib < 1 else np.nan
        for sfx in ('', '_unc'):
            tE, dl = out['tau_E' + sfx], out['delta' + sfx]
            Dl, t0, d1 = out['Delta' + sfx], out['tau_E0' + sfx], out['delta_1' + sfx]
            out['RV_pop_tau_E' + sfx] = abs(tE) / q0
            out['RV_pop_delta' + sfx] = abs(dl) / q1
            out['RV_pop_Delta' + sfx] = abs(Dl)
            out['G_tau_E' + sfx] = tE - t0
            out['G_delta' + sfx] = dl - d1
            out['gamma_between_tau_E' + sfx] = (tE - t0) / q0
            out['gamma_between_delta' + sfx] = -(dl - d1) / q1
        out['gamma_crit_tau_E'] = -out['tau_E'] / q0
        out['gamma_crit_delta'] = out['delta'] / q1
        out['gamma_crit_Delta'] = out['Delta']

    # ---- sharp bounds -----------------------------------------------
    def _trimmed_means(self, ys, cs, f):
        '''Mean of the lowest and highest fraction f of each (cell, arm).'''
        start, size = self._kstart, self._ksize
        t = f * size
        j = np.floor(t).astype(int)
        part = t - j
        jc = np.minimum(j, size - 1)
        lo_idx = np.minimum(start + jc, len(ys) - 1)
        low = (cs[start + j] - cs[start]
               + np.where(j < size, part * ys[lo_idx], 0.0))
        hi_start = start + size - j
        hi_idx = np.maximum(hi_start - 1, 0)
        high = (cs[start + size] - cs[hi_start]
                + np.where(j < size, part * ys[hi_idx], 0.0))
        with np.errstate(divide='ignore', invalid='ignore'):
            return low / t, high / t

    def _add_bounds(self, out, y, pi_u, use):
        C, M, vid = self.C, self.M, self.cell_v
        order = np.lexsort((y, self._key))
        ys = y[order]
        cs = np.concatenate([[0.0], np.cumsum(ys)])
        pi_k = np.repeat(pi_u, 2)             # per (cell, arm)
        f0 = np.where(np.repeat(use, 2), 1 - pi_k, 0.0)
        f1 = np.where(np.repeat(use, 2), pi_k, 0.0)
        lo0, hi0 = self._trimmed_means(ys, cs, f0)   # mu_{0e|0}
        lo1, hi1 = self._trimmed_means(ys, cs, f1)   # mu_{1e|1}
        lo0, hi0 = lo0.reshape(C, 2), hi0.reshape(C, 2)
        lo1, hi1 = lo1.reshape(C, 2), hi1.reshape(C, 2)
        tau_lo = lo0[:, 1] - hi0[:, 0]
        tau_hi = hi0[:, 1] - lo0[:, 0]
        del_lo = lo1[:, 1] - hi1[:, 0]
        del_hi = hi1[:, 1] - lo1[:, 0]
        out['bound_tau_lo'], out['bound_tau_hi'] = tau_lo, tau_hi
        out['bound_delta_lo'], out['bound_delta_hi'] = del_lo, del_hi

        def intersect(lo, hi):
            L = np.full(M, -np.inf)
            H = np.full(M, np.inf)
            m = use & np.isfinite(lo) & np.isfinite(hi)
            np.maximum.at(L, vid[m], lo[m])
            np.minimum.at(H, vid[m], hi[m])
            L[~np.isfinite(L)] = np.nan
            H[~np.isfinite(H)] = np.nan
            return L, H
        out['I_tau_lo'], out['I_tau_hi'] = intersect(tau_lo, tau_hi)
        out['I_delta_lo'], out['I_delta_hi'] = intersect(del_lo, del_hi)

        # pooled sharp bounds on the stratum parameters, without
        # separability: tau_E0 = E[tau_E0(Z, V) | P = 0] averages the
        # cell bounds with weights p(z, v)(1 - pi(z, v)), delta_1 with
        # p(z, v) pi(z, v), over the used cells with finite bounds (no
        # leverage is needed, so no row is trimmed)
        ncell = (out['n0'] + out['n1']).astype(float)
        fin_t = use & np.isfinite(tau_lo) & np.isfinite(tau_hi)
        fin_d = use & np.isfinite(del_lo) & np.isfinite(del_hi)

        def pool(lo, hi, wt):
            s = wt.sum()
            if s <= 0:
                return np.nan, np.nan
            return (np.sum(wt * np.nan_to_num(lo)) / s,
                    np.sum(wt * np.nan_to_num(hi)) / s)
        w0c = np.where(fin_t, ncell * (1 - pi_u), 0.0)
        w1c = np.where(fin_d, ncell * pi_u, 0.0)
        t_lo, t_hi = pool(tau_lo, tau_hi, w0c)
        d_lo, d_hi = pool(del_lo, del_hi, w1c)
        out['bound_tau_E0_lo'], out['bound_tau_E0_hi'] = t_lo, t_hi
        out['bound_delta_1_lo'], out['bound_delta_1_hi'] = d_lo, d_hi
        out['bound_Delta_10_lo'] = d_lo - t_hi
        out['bound_Delta_10_hi'] = d_hi - t_lo
        out['bound_share'] = _safe_div(ncell[fin_t | fin_d].sum(), ncell.sum())

        # population parameters tau_E, delta and Delta = delta - tau_E:
        # under pre-exposure mean independence tau_E(x) = tau_E0(x) and
        # delta(x) = delta_1(x) in every cell, so the same cell bounds
        # apply, averaged with the population weights p(z, v)
        pt_lo, pt_hi = pool(tau_lo, tau_hi, np.where(fin_t, ncell, 0.0))
        pd_lo, pd_hi = pool(del_lo, del_hi, np.where(fin_d, ncell, 0.0))
        out['bound_pop_tau_E_lo'], out['bound_pop_tau_E_hi'] = pt_lo, pt_hi
        out['bound_pop_delta_lo'], out['bound_pop_delta_hi'] = pd_lo, pd_hi
        out['bound_pop_Delta_lo'] = pd_lo - pt_hi
        out['bound_pop_Delta_hi'] = pd_hi - pt_lo
        out['I_tau_empty'] = out['I_tau_lo'] > out['I_tau_hi']
        out['I_delta_empty'] = out['I_delta_lo'] > out['I_delta_hi']
        out['tau_E0_v_in_I'] = ((out['tau_E0_v'] >= out['I_tau_lo'])
                                & (out['tau_E0_v'] <= out['I_tau_hi']))
        out['delta_1_v_in_I'] = ((out['delta_1_v'] >= out['I_delta_lo'])
                                 & (out['delta_1_v'] <= out['I_delta_hi']))

    # =================================================================
    # Bootstrap
    # =================================================================
    def _resample_exp(self):
        u = self.rng.random(self.n['exp'])
        idx = self._ustart + np.floor(u * self._usize).astype(int)
        return self._y[idx]

    def _resample_pre(self):
        u = self.rng.random(self.n['pre'])
        idx = self._pustart + np.floor(u * self._pusize).astype(int)
        return self._p[idx]

    def _bootstrap(self):
        B = self.opts['boot']
        self.boot = {}
        if B <= 0:
            return
        keep = [k for k, v in self._point.items()
                if np.isscalar(v) or (isinstance(v, np.ndarray)
                                      and v.ndim == 1 and v.dtype != bool
                                      and len(v) in (1, self.M))]
        reps = {k: [] for k in keep}
        pt = self._point
        for _ in range(B):
            yb = self._resample_exp()
            me = self._exp_moments(yb)
            if self.opts['boot_pre'] == 'parametric':
                n_a = self._psize
                pib = _safe_div(self.rng.binomial(n_a, np.nan_to_num(pt['pi'])),
                                n_a)
                mp = {'n_a': n_a.astype(float), 'pi': pib}
            else:
                mp = self._pre_moments(self._resample_pre())
            r = self._fit(me, mp, yb)
            for k in keep:
                reps[k].append(r[k])
        self.boot = {k: np.array(v, dtype=float) for k, v in reps.items()}

    def _ci(self, key):
        '''
        (se, low, high) for a scalar or per-v quantity.

        Quantities whose bootstrap replicates are not centred on the
        estimate get, for the 'percentile' and 'bc' methods, a basic
        (pivotal) interval around their value in the bootstrap world:
        est - quantiles(rep - plug).

        - The attenuation-corrected targets (tau_E0, delta_1, Delta_10
          and their per-v versions): resampling pi_hat adds a second
          layer of sampling error, so the replicate correction undoes
          only that layer and the replicates centre on the uncorrected
          estimate, which is therefore the plug. Without the pivot the
          percentile interval is shifted toward the uncorrected value.
        - The noise-corrected RVs (keys with `<key>_sq_plug`): the same
          on the squared scale, sq - quantiles(rep_sq - sq_plug),
          mapped back by sqrt(max(., 0)); the squared scale is smooth
          at RV = 0, where the RV is not.
        '''
        est = np.atleast_1d(np.asarray(self._point[key], dtype=float))
        if key not in self.boot:
            return _nan(len(est)), _nan(len(est)), _nan(len(est))
        arr = self.boot[key]
        if arr.ndim == 1:
            arr = arr[:, None]
        alpha = 1 - self.opts['ci']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            se = np.nanstd(arr, axis=0, ddof=1)
            m = self.opts['ci_method']
            if m == 'normal':
                z = stats.norm.ppf(1 - alpha / 2)
                return se, est - z * se, est + z * se
            if self.opts['correct'] and key + '_unc' in self.boot:
                plug = np.atleast_1d(np.asarray(self._point[key + '_unc'],
                                                dtype=float))
                d = arr - plug[None, :]
                lo = est - np.nanpercentile(d, 100 * (1 - alpha / 2), axis=0)
                hi = est - np.nanpercentile(d, 100 * alpha / 2, axis=0)
                return se, lo, hi
            if key + '_sq_plug' in self._point:
                sq = np.atleast_1d(self._point[key + '_sq'])
                plug = np.atleast_1d(self._point[key + '_sq_plug'])
                d = np.atleast_2d(self.boot[key + '_sq'].T).T - plug[None, :]
                lo = sq - np.nanpercentile(d, 100 * (1 - alpha / 2), axis=0)
                hi = sq - np.nanpercentile(d, 100 * alpha / 2, axis=0)
                return (se, np.sqrt(np.maximum(lo, 0)),
                        np.sqrt(np.maximum(hi, 0)))
            if m == 'bc':
                lo, hi = _nan(arr.shape[1]), _nan(arr.shape[1])
                for j in range(arr.shape[1]):
                    col = arr[:, j][np.isfinite(arr[:, j])]
                    if len(col) < 10 or not np.isfinite(est[j]):
                        continue
                    frac = np.clip(np.mean(col < est[j]), 1e-6, 1 - 1e-6)
                    z0 = stats.norm.ppf(frac)
                    zl, zh = stats.norm.ppf([alpha / 2, 1 - alpha / 2])
                    ql, qh = stats.norm.cdf([2 * z0 + zl, 2 * z0 + zh])
                    lo[j], hi[j] = np.percentile(col, [100 * ql, 100 * qh])
                return se, lo, hi
            lo = np.nanpercentile(arr, 100 * alpha / 2, axis=0)
            hi = np.nanpercentile(arr, 100 * (1 - alpha / 2), axis=0)
        return se, lo, hi

    def _bound_ci(self, pre):
        '''
        Outer bootstrap interval of the pooled sharp bound stored under
        the keys pre + '_lo' and pre + '_hi': the lower confidence
        limit of the low endpoint and the upper limit of the high one.

        Sample trimmed means are inward-biased in thin cells (the
        lowest fraction of a small cell is less extreme than the
        population tail; with a binary Y the endpoint sits at 0 or 1
        and can only move inward), so the bootstrap replicates lie
        inside the sample bound as the sample bound lies inside the
        population bound. The basic (pivotal) interval, 2 est - q(rep),
        reflects the replicates outward and is used for the
        'percentile' and 'bc' methods; 'normal' uses est -/+ z se. The
        result is never narrower than the point bound.
        '''
        lo_key, hi_key = pre + '_lo', pre + '_hi'
        lo, hi = float(self._point[lo_key]), float(self._point[hi_key])
        if lo_key not in self.boot or hi_key not in self.boot:
            return np.nan, np.nan
        alpha = 1 - self.opts['ci']
        rl, rh = self.boot[lo_key], self.boot[hi_key]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if self.opts['ci_method'] == 'normal':
                z = stats.norm.ppf(1 - alpha / 2)
                cl = lo - z * np.nanstd(rl, ddof=1)
                ch = hi + z * np.nanstd(rh, ddof=1)
            else:
                cl = 2 * lo - np.nanpercentile(rl, 100 * (1 - alpha / 2))
                ch = 2 * hi - np.nanpercentile(rh, 100 * alpha / 2)
        return float(min(cl, lo)), float(max(ch, hi))

    # =================================================================
    # Linearity (falsification) test
    # =================================================================
    def _line_T(self, pi, tau, w, vid):
        M = self.M
        pibar = np.bincount(vid, w * pi, minlength=M)
        taubar = np.bincount(vid, w * tau, minlength=M)
        dpi, dtau = pi - pibar[vid], tau - taubar[vid]
        Spp = np.bincount(vid, w * dpi ** 2, minlength=M)
        b = _safe_div(np.bincount(vid, w * dpi * dtau, minlength=M), Spp)
        a = taubar - b * pibar
        e = tau - a[vid] - b[vid] * pi
        return np.bincount(vid, w * e ** 2, minlength=M)

    def _linearity_test(self):
        pt = self._point
        R = self.opts['linearity_boot']
        M = self.M
        use = pt['use']
        vid = self.cell_v
        row = pt['row_ok'] & (pt['K_v'] >= 3)
        self.linearity = {'T_v': pt['T'], 'p_v': _nan(M),
                          'T_null_mean_v': _nan(M),
                          'sigma_e_adj_v': _nan(M),
                          'T_global': np.nan, 'p_global': np.nan,
                          'testable_v': row, 'R': R}
        if R <= 0 or not row.any():
            return
        n_a = np.maximum(self._psize, 1)
        pi0 = np.where(use, pt['pi'], 0.0)
        line = pt['a'][vid] + pt['b'][vid] * pi0
        sd = np.sqrt(np.where(use, pt['nu'], 0.0))
        w = pt['w']
        saturated = self.opts['model_pre'] == 'saturated'
        pi_unit = np.nan_to_num(pt['pi'])[self._cell_p]
        Tb = np.empty((R, M))
        for r in range(R):
            if saturated:
                pib = self.rng.binomial(n_a, pi0) / n_a
            else:
                pb = (self.rng.random(self.n['pre']) < pi_unit).astype(float)
                pib = self._fit_pi_model(pb)[0]
            taub = line + self.rng.normal(0, 1, self.C) * sd
            pib = np.where(use, pib, 0.0)
            taub = np.where(use, taub, 0.0)
            Tb[r] = self._line_T(pib, taub, w, vid)
        T = pt['T']
        p_v = np.where(row, np.mean(Tb >= T[None, :], axis=0), np.nan)
        Tnull = np.mean(Tb, axis=0)
        # global statistic sum_v p_hat(v) T(v) over the testable rows
        # (eq-linearity-test-statistic); the null uses the same weights
        pv = pt['p_v']
        Tg = float(np.sum(pv[row] * T[row]))
        Tgb = Tb[:, row] @ pv[row]
        self.linearity.update({
            'p_v': p_v, 'T_null_mean_v': Tnull,
            'sigma_e_adj_v': np.sqrt(np.maximum(T - Tnull, 0)),
            'T_global': Tg, 'p_global': float(np.mean(Tgb >= Tg)),
            'sigma_e_adj_pool': np.sqrt(max(
                np.sum(pt['p_v'][row] * (T - Tnull)[row])
                / pt['p_v'][row].sum(), 0)),
        })

    # =================================================================
    # Tables
    # =================================================================
    def _tables(self):
        pt = self._point
        # ---- main estimates
        rows = []
        for k in MAIN_PARAMETERS:
            key = 'pi_hat' if k == 'pi' else k
            se, lo, hi = self._ci(key)
            row = dict(parameter=k, estimate=float(pt[key]),
                       se=float(se[0]), low=float(lo[0]),
                       high=float(hi[0]),
                       bound_low=np.nan, bound_high=np.nan,
                       bound_ci_low=np.nan, bound_ci_high=np.nan)
            # pooled sharp bounds (no separability) on the strata
            # parameters, with the outer bootstrap interval of the
            # identified set [low endpoint's lower CI, high's upper CI]
            # the bounds do not involve the line, so the uncorrected
            # rows carry the same bound as their corrected parameter
            pre = BOUNDED_PARAMETERS.get(k.replace('_unc', ''))
            if pre is not None and pre + '_lo' in pt:
                blo, bhi = self._bound_ci(pre)
                row.update(bound_low=float(pt[pre + '_lo']),
                           bound_high=float(pt[pre + '_hi']),
                           bound_ci_low=blo, bound_ci_high=bhi)
            rows.append(row)
        self.estimates = tp.tibble(pl.DataFrame(rows))

        # ---- sharp bounds of the stratum and population parameters
        rows = []
        for k, target, pre in BOUND_ROWS:
            if pre + '_lo' not in pt:
                continue
            blo, bhi = self._bound_ci(pre)
            rows.append(dict(parameter=k, target=target,
                             low=float(pt[pre + '_lo']),
                             high=float(pt[pre + '_hi']),
                             ci_low=blo, ci_high=bhi,
                             share=float(pt['bound_share'])))
        self.bounds = tp.tibble(pl.DataFrame(rows)) if rows else None

        # ---- per v
        nmV = self.names['V']
        cols = {}
        for j, name in enumerate(nmV):
            cols[name] = pl.Series([lv[j] for lv in self.vlevels])
        cols['v'] = pl.Series([_label(lv) for lv in self.vlevels])
        n_v = np.bincount(self.cell_v, pt['n0'] + pt['n1'], minlength=self.M)
        na_v = np.bincount(self.cell_v, pt['n_a'], minlength=self.M)
        cols.update({
            'n': n_v, 'n_a': na_v, 'cells_used': pt['K_v'], 'p_v': pt['p_v'],
            'pibar': pt['pibar'], 'taubar': pt['taubar'],
            'sigma_pi': pt['sigma_pi'], 'R': pt['R'],
            'w0': pt['w0'], 'w1': pt['w1'], 'retained': pt['row_ok'],
        })
        for k in ('tau_E0_v', 'delta_1_v', 'Delta_10_v'):
            se, lo, hi = self._ci(k)
            cols[k[:-2]] = pt[k]
            cols[k[:-2] + '_se'] = se
            cols[k[:-2] + '_low'] = lo
            cols[k[:-2] + '_high'] = hi
        cols.update({
            'tau_E0_unc': pt['a'], 'delta_1_unc': pt['a'] + pt['b'],
            'tau_E0_se_delta': pt['se_a'], 'delta_1_se_delta': pt['se_d'],
            'Delta_10_se_delta': pt['se_b'],
            'var_share_pre_tau_E0': _safe_div(pt['var_a_pre'],
                                              pt['var_a_exp'] + pt['var_a_pre']),
            'var_share_pre_delta_1': _safe_div(pt['var_d_pre'],
                                               pt['var_d_exp'] + pt['var_d_pre']),
            'sigma_e': pt['sigma_e'],
            'sigma_e_adj': self.linearity['sigma_e_adj_v'],
            'sigma_pi_c': pt['sigma_pi_c'], 'sigma_e_c': pt['sigma_e_c'],
            'p_linearity': self.linearity['p_v'],
            'I_tau_empty': pt.get('I_tau_empty', np.zeros(self.M, bool)),
            'tau_E0_in_I': pt.get('tau_E0_v_in_I', np.zeros(self.M, bool)),
            'I_delta_empty': pt.get('I_delta_empty', np.zeros(self.M, bool)),
            'delta_1_in_I': pt.get('delta_1_v_in_I', np.zeros(self.M, bool)),
            'B_tau_E0': pt['B_tau_E0'], 'B_delta_1': pt['B_delta_1'],
            'B_Delta_10': pt['B_Delta_10'],
            'RV_tau_E0': pt['RV_tau_E0'], 'RV_delta_1': pt['RV_delta_1'],
            'RV_Delta_10': pt['RV_Delta_10'],
        })
        # bounds-intersection endpoints with bootstrap intervals
        for k in ('I_tau_lo', 'I_tau_hi', 'I_delta_lo', 'I_delta_hi'):
            if k in pt:
                se, lo, hi = self._ci(k)
                cols[k] = pt[k]
                cols[k + '_low'] = lo
                cols[k + '_high'] = hi
        self.by_v = tp.tibble(pl.DataFrame(
            {k: (pl.Series(v) if not isinstance(v, pl.Series) else v)
             for k, v in cols.items()}))

        # ---- per cell
        nmZ = self.names['Z']
        cz, cv = self.cell_z, self.cell_v
        cols = {}
        for j, name in enumerate(nmZ):
            cols[name] = pl.Series([self.zlevels[i][j] for i in cz])
        for j, name in enumerate(nmV):
            cols[name] = pl.Series([self.vlevels[i][j] for i in cv])
        cols['z'] = pl.Series([_label(self.zlevels[i]) for i in cz])
        cols['v'] = pl.Series([_label(self.vlevels[i]) for i in cv])
        se_pi = np.sqrt(np.where(pt['ok'], pt['eta'], np.nan))
        cols.update({
            'n0': pt['n0'], 'n1': pt['n1'], 'n_a': pt['n_a'],
            'q': _safe_div(pt['n1'], pt['n0'] + pt['n1']),
            'pi': pt['pi'], 'pi_se': se_pi,
            'tau': pt['tau'], 'tau_se': np.sqrt(pt['nu']),
            'w': pt['w'], 'fitted': np.where(pt['use'], pt['tau'] - pt['resid'],
                                             np.nan),
            'resid': np.where(pt['use'], pt['resid'], np.nan),
            'ok': pt['ok'], 'used': pt['use'],
            'anchor_pi0': pt['anchor0'], 'anchor_pi1': pt['anchor1'],
            'bound_tau_lo': pt.get('bound_tau_lo', _nan(self.C)),
            'bound_tau_hi': pt.get('bound_tau_hi', _nan(self.C)),
            'bound_delta_lo': pt.get('bound_delta_lo', _nan(self.C)),
            'bound_delta_hi': pt.get('bound_delta_hi', _nan(self.C)),
        })
        self.cells = tp.tibble(pl.DataFrame(
            {k: (pl.Series(v) if not isinstance(v, pl.Series) else v)
             for k, v in cols.items()}))
        self.cells = self.cells.filter(tp.col('n0') + tp.col('n1')
                                       + tp.col('n_a') > 0)

    # =================================================================
    # Diagnostics
    # =================================================================
    def _diagnostics(self):
        pt = self._point
        nm = self.names
        d = {}
        # 1. randomization: balance of Z and V across arms
        bal = []
        for c in nm['Z'] + nm['V']:
            ct = (self._exp_df.group_by([c, '_E']).len()
                  .pivot(on='_E', index=c, values='len')
                  .fill_null(0).sort(c))
            t0 = ct['0'].to_numpy() if '0' in ct.columns else np.zeros(ct.height)
            t1 = ct['1'].to_numpy() if '1' in ct.columns else np.zeros(ct.height)
            table = np.column_stack([t0, t1])
            try:
                pval = stats.chi2_contingency(table)[1]
            except ValueError:
                pval = np.nan
            for lvl, a0, a1 in zip(ct[c].to_list(), t0, t1):
                bal.append(dict(variable=c, level=str(lvl),
                                share_control=a0 / max(t0.sum(), 1),
                                share_exposed=a1 / max(t1.sum(), 1),
                                p_chi2=pval))
        d['balance'] = tp.tibble(pl.DataFrame(bal))
        q = _safe_div(pt['n1'], pt['n0'] + pt['n1'])
        q = q[np.isfinite(q)]
        d['assignment_rate'] = dict(mean=float(np.mean(q)) if len(q) else np.nan,
                                    min=float(np.min(q)) if len(q) else np.nan,
                                    max=float(np.max(q)) if len(q) else np.nan)
        # 2. transport / support
        ncell = pt['n0'] + pt['n1']
        share = ncell / ncell.sum()
        exp_cells = ncell > 0
        unsupported = exp_cells & (pt['n_a'] < self.opts['min_cell_pre'])
        d['support'] = dict(
            exp_cells=int(exp_cells.sum()),
            unsupported_cells=int(unsupported.sum()),
            unsupported_share=float(share[unsupported].sum()),
            dropped_cells=int((exp_cells & ~pt['use']).sum()),
            dropped_share=float(share[exp_cells & ~pt['use']].sum()))
        # 3. relevance and leverage
        d['leverage'] = dict(
            rows=int(self.M), rows_retained=int(pt['row_ok'].sum()),
            trimmed_share_tau_E0=float(pt['trim_tau_E0']),
            trimmed_share_delta_1=float(pt['trim_delta_1']),
            trimmed_share_pop=float(pt['trim_pop']),
            R_min=float(np.nanmin(np.where(pt['row_data'], pt['R'], np.nan)))
            if pt['row_data'].any() else np.nan,
            R_pool=float(pt['R_pool']))
        # 5. linearity
        d['linearity'] = dict(p_global=self.linearity['p_global'],
                              T_global=self.linearity['T_global'],
                              testable_rows=int(self.linearity['testable_v'].sum()))
        # 6. bounds
        d['bounds'] = dict(
            rows_I_tau_empty=int(np.nansum(pt.get('I_tau_empty', 0))),
            rows_I_delta_empty=int(np.nansum(pt.get('I_delta_empty', 0))),
            rows_tau_E0_outside=int(np.sum(pt['row_ok']
                                           & ~pt.get('tau_E0_v_in_I', True))),
            rows_delta_1_outside=int(np.sum(pt['row_ok']
                                            & ~pt.get('delta_1_v_in_I', True))))
        # 7. anchor cells
        anc = []
        for c in np.flatnonzero(pt['anchor0'] | pt['anchor1']):
            v = self.cell_v[c]
            if pt['anchor0'][c]:
                ref, refse, target = pt['tau_E0_v'][v], pt['se_a'][v], 'tau_E0'
            else:
                ref, refse, target = pt['delta_1_v'][v], pt['se_d'][v], 'delta_1'
            diff = pt['tau'][c] - ref
            se = np.sqrt(pt['nu'][c] + (refse ** 2 if np.isfinite(refse) else 0))
            anc.append(dict(z=_label(self.zlevels[self.cell_z[c]]),
                            v=_label(self.vlevels[v]), target=target,
                            pi=pt['pi'][c], tau_cell=pt['tau'][c],
                            model=ref, diff=diff, diff_se=se,
                            excluded=bool(self.opts['exclude_anchors'])))
        d['anchors'] = tp.tibble(pl.DataFrame(anc)) if anc else None
        # identity check: ATE reproduced by the aggregates (retained rows)
        d['ate_identity_gap'] = float(
            pt['ate'] - ((1 - pt['pi_hat']) * pt['tau_E0_unc']
                         + pt['pi_hat'] * pt['delta_1_unc']))
        self.diagnostics = d

    # =================================================================
    # Sensitivity
    # =================================================================
    def _benchmark_sigma(self, var, effect):
        '''SD across the experimental sample of the fitted effect
        modification by V-variable `var`.'''
        j = self.names['V'].index(var)
        pt = self._point
        ncell = pt['n0'] + pt['n1']
        n_v = np.bincount(self.cell_v, ncell, minlength=self.M)
        eff = np.where(pt['row_ok'], pt[effect], np.nan)
        lev = np.array([lv[j] for lv in self.vlevels], dtype=object)
        g = np.full(self.M, np.nan)
        for u in set(lev.tolist()):
            m = (lev == u) & np.isfinite(eff)
            if m.any():
                g[(lev == u)] = np.average(eff[m], weights=n_v[m])
        m = np.isfinite(g)
        if not m.any():
            return np.nan
        mean = np.average(g[m], weights=n_v[m])
        sd = float(np.sqrt(np.average((g[m] - mean) ** 2, weights=n_v[m])))
        return sd if sd > 0 else np.nan

    def _sensitivity(self, B_grid):
        pt = self._point
        # robustness values with CIs
        conclusions = ('tau_E0', 'delta_1', 'Delta_10')
        rows, agg = [], {}
        for k in conclusions:
            for scope in ('agg', 'worst'):
                key = f'RV_{k}_{scope}'
                se, lo, hi = self._ci(key)
                r = dict(conclusion=k, scope=scope, RV=float(pt[key]),
                         RV_raw=float(np.sqrt(max(pt[f'{key}_sq_plug'], 0))),
                         RV_se=float(se[0]), RV_low=float(lo[0]),
                         RV_high=float(hi[0]),
                         B_critical=float(pt[f'B_{k}_agg']))
                rows.append(r)
                if scope == 'agg':
                    agg[k] = r
        robustness = tp.tibble(pl.DataFrame(rows))

        # benchmark against V modifiers: the spread of the fitted
        # effect modification by each V variable, and k = RV / sigma_V
        # (tau_E0 and Delta_10 against the spread of tau_E0(v), delta_1
        # against the spread of delta_1(v))
        bench, brows = {}, []
        for var in self.names['V']:
            s_t = self._benchmark_sigma(var, 'tau_E0_v')
            s_d = self._benchmark_sigma(var, 'delta_1_v')
            bench[var] = dict(sigma_tau_E0=s_t, sigma_delta_1=s_d)
            brows.append(dict(variable=var, sigma_tau_E0=s_t, sigma_delta_1=s_d,
                              k_tau_E0=_safe_div(agg['tau_E0']['RV'], s_t),
                              k_delta_1=_safe_div(agg['delta_1']['RV'], s_d),
                              k_Delta_10=_safe_div(agg['Delta_10']['RV'], s_t),
                              k_tau_E=_safe_div(pt['RV_pop_tau_E'], s_t),
                              k_delta=_safe_div(pt['RV_pop_delta'], s_d),
                              k_Delta=_safe_div(pt['RV_pop_Delta'], s_t)))
        chosen = self.opts['benchmark']
        if chosen is None and bench:
            chosen = max(bench, key=lambda v: np.nan_to_num(
                bench[v]['sigma_tau_E0'], nan=-1))
        self.benchmark = dict(variable=chosen, sigmas=bench)
        kv = {r['variable']: r for r in brows}
        if chosen is not None:
            self.benchmark['k'] = {k: float(kv[chosen][f'k_{k}'])
                                   for k in [*conclusions, *POPULATION_PARAMETERS]}
        for r in brows:
            r['benchmark'] = r['variable'] == chosen
        benchmarks = tp.tibble(pl.DataFrame(
            brows, schema=dict(variable=pl.Utf8, sigma_tau_E0=pl.Float64,
                               sigma_delta_1=pl.Float64, k_tau_E0=pl.Float64,
                               k_delta_1=pl.Float64, k_Delta_10=pl.Float64,
                               k_tau_E=pl.Float64, k_delta=pl.Float64,
                               k_Delta=pl.Float64, benchmark=pl.Boolean)))

        # final table: one row per conclusion with the pooled RV, its
        # raw upper bound, the critical slope and k against the chosen
        # benchmark (plus one k column per V variable when there are
        # several)
        frows = []
        for k in conclusions:
            r = agg[k]
            sig = 'sigma_delta_1' if k == 'delta_1' else 'sigma_tau_E0'
            d = dict(conclusion=k, RV=r['RV'], RV_se=r['RV_se'],
                     RV_low=r['RV_low'], RV_high=r['RV_high'],
                     RV_raw=r['RV_raw'], B_critical=r['B_critical'],
                     benchmark=chosen,
                     sigma_V=float(bench[chosen][sig]) if chosen else np.nan,
                     k=float(kv[chosen][f'k_{k}']) if chosen else np.nan)
            if len(brows) > 1:
                for var in self.names['V']:
                    d[f'k_{var}'] = float(kv[var][f'k_{k}'])
            frows.append(d)
        table = tp.tibble(pl.DataFrame(frows).with_columns(
            pl.col('benchmark').cast(pl.Utf8)))

        # population parameters: one row per conclusion with RV_pop,
        # its interval, the critical contrast gamma*, the between-cell
        # gap G with interval and in gamma units, the fragility flag
        # RV_pop < |gamma_between|, k against the benchmark and whether
        # the RV is attainable within the range bound 2W of Y
        W = float(np.nanmax(self._y) - np.nanmin(self._y))
        prows = []
        scale = {'tau_E': pt['pi_hat'], 'delta': 1 - pt['pi_hat'],
                 'Delta': 1.0}
        for k in POPULATION_PARAMETERS:
            # RV = |estimate| / scale: its interval is the interval of
            # the signed estimate mapped through |.| / scale (0 when
            # that interval covers 0); the SE is that of the replicates
            se, _, _ = self._ci(f'RV_pop_{k}')
            _, lo, hi = self._ci(k)
            rv = float(pt[f'RV_pop_{k}'])
            q = scale[k] if scale[k] > 0 else np.nan
            lo, hi = float(lo[0]), float(hi[0])
            rv_lo = 0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi)) / q
            rv_hi = max(abs(lo), abs(hi)) / q
            sig = 'sigma_delta_1' if k == 'delta' else 'sigma_tau_E0'
            d = dict(conclusion=k, RV=rv, RV_se=float(se[0]),
                     RV_low=rv_lo, RV_high=rv_hi,
                     gamma_critical=float(pt[f'gamma_crit_{k}']),
                     G=np.nan, G_low=np.nan, G_high=np.nan,
                     gamma_between=np.nan, fragile=False)
            if k in ('tau_E', 'delta'):
                _, glo, ghi = self._ci(f'G_{k}')
                gb = float(pt[f'gamma_between_{k}'])
                d.update(G=float(pt[f'G_{k}']), G_low=float(glo[0]),
                         G_high=float(ghi[0]), gamma_between=gb,
                         fragile=bool(np.isfinite(gb) and rv < abs(gb)))
            d.update(attainable=bool(np.isfinite(rv) and rv <= 2 * W),
                     benchmark=chosen,
                     sigma_V=float(bench[chosen][sig]) if chosen else np.nan,
                     k=float(kv[chosen][f'k_{k}']) if chosen else np.nan)
            if len(brows) > 1:
                for var in self.names['V']:
                    d[f'k_{var}'] = float(kv[var][f'k_{k}'])
            prows.append(d)
        population = tp.tibble(pl.DataFrame(prows).with_columns(
            pl.col('benchmark').cast(pl.Utf8)))
        self.sensitivity = sensitivity(table, robustness, benchmarks, chosen,
                                       population, W)
        self.info = dict(
            W=W,
            R_pool=float(pt['R_pool']),
            sigma_pi_pool=float(pt['sigma_pi_pool']),
            sigma_e_pool=float(pt['sigma_e_pool']),
            sigma_pi_pool_c=float(pt['sigma_pi_pool_c']),
            sigma_e_pool_c=float(pt['sigma_e_pool_c']),
            sigma_e_adj_pool=float(self.linearity.get('sigma_e_adj_pool',
                                                      np.nan)))
        # bias-adjusted curves
        if B_grid is None:
            span = 2 * max(abs(np.nan_to_num(pt['Delta_10'])), 1e-8)
            B_grid = np.linspace(-span, span, 41)
        self.bias_adjusted = self.adjust(B_grid)

    def adjust(self, B):
        '''
        Bias-adjusted aggregate estimates over violation slopes B
        (eq. sensitivity-bias-V-averaged):
            tau_E0(B) = tau_E0 + q_tau B
            delta_1(B) = delta_1 - q_delta B
            Delta_10(B) = Delta_10 - (q_tau + q_delta) B
        with q_tau = E[pibar(V)(1 - pibar(V))] / E[1 - pibar(V)] and
        q_delta = E[pibar(V)(1 - pibar(V))] / E[pibar(V)] over the
        retained rows (pibar and 1 - pibar in a single row), and with
        bootstrap bands (pivoted on the uncorrected line when the
        attenuation correction is on, as in `_ci`). The population
        parameters share the algebra with the selection contrast gamma
        in place of B (eq. senspop-adjusted, gamma_E = gamma_delta =
        gamma for Delta): the columns tau_E, delta, Delta read the grid
        value as gamma.
        '''
        B = np.atleast_1d(np.asarray(B, dtype=float))
        pt, bt, o = self._point, self.boot, self.opts
        alpha = 1 - o['ci']

        def shift(src, k, Bv, sfx=''):
            pi = src['pi_hat']
            qt, qd = src['q_tau_agg'], src['q_delta_agg']
            return {'tau_E0': src['tau_E0' + sfx] + qt * Bv,
                    'delta_1': src['delta_1' + sfx] - qd * Bv,
                    'Delta_10': src['Delta_10' + sfx] - (qt + qd) * Bv,
                    'tau_E': src['tau_E' + sfx] + pi * Bv,
                    'delta': src['delta' + sfx] - (1 - pi) * Bv,
                    'Delta': src['Delta' + sfx] - Bv}[k]
        rows = []
        for Bv in B:
            row = dict(B=float(Bv))
            for k in ('tau_E0', 'delta_1', 'Delta_10',
                      'tau_E', 'delta', 'Delta'):
                est = float(shift(pt, k, Bv))
                row[k] = est
                if not bt:
                    row[k + '_low'] = row[k + '_high'] = np.nan
                    continue
                rep = shift(bt, k, Bv)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    if o['correct']:
                        # replicates centre on the uncorrected line
                        d = rep - shift(pt, k, Bv, '_unc')
                        lo = est - np.nanpercentile(d, 100 * (1 - alpha / 2))
                        hi = est - np.nanpercentile(d, 100 * alpha / 2)
                    else:
                        lo = np.nanpercentile(rep, 100 * alpha / 2)
                        hi = np.nanpercentile(rep, 100 * (1 - alpha / 2))
                row[k + '_low'], row[k + '_high'] = float(lo), float(hi)
            rows.append(row)
        return tp.tibble(pl.DataFrame(rows))

    def ar_set(self, alpha=None, points=401, b_points=401):
        '''
        Identification-robust confidence sets for tau_E0(v) and
        delta_1(v) by inversion of the subset Anderson-Rubin statistic
        (supp-material, Z-relevance, eq-os-ar-statistic). For a
        hypothesized value a_0,
            AR(a_0) = min_b sum_z (tau_z - a_0 - b x_z)^2 / (nu_z + b^2 psi_z),
        with x_z = pi_z for tau_E0 and x_z = pi_z - 1 for delta_1, is
        compared with the chi^2 quantile on K_v - 1 degrees of freedom.
        The set is read off a grid of `points` values of a_0 centred on
        the corrected estimate and widened until both ends are
        rejected (or declared unbounded); the minimum over b is taken
        on a grid of `b_points` slopes, refined by a bounded search,
        together with the limit sum_z x_z^2 / psi_z at |b| -> inf. The
        set is valid whatever the reliability of the row; it is
        unbounded on a side (low = -inf or high = inf) when the rates
        do not separate beyond their sampling error, and it may have
        gaps, which `gaps` flags (low and high are then its hull).
        nu_z and psi_z = eta_z are the cell variances; the covariance
        of the fitted rates under a parametric pi model is ignored.

        Output: tibble with one row per V row with two or more used
        cells and per parameter: v, parameter, K, df, estimate, low,
        high, gaps, crit, alpha (default: 1 - ci).
        '''
        from scipy import optimize
        pt, vid = self._point, self.cell_v
        a_level = 1 - self.opts['ci'] if alpha is None else float(alpha)
        rows = []
        for v in range(self.M):
            idx = np.flatnonzero(pt['use'] & (vid == v))
            K = len(idx)
            if K < 2 or not pt['row_data'][v]:
                continue
            tau, nu = pt['tau'][idx], pt['nu'][idx]
            pi, psi = pt['pi'][idx], pt['eta'][idx]
            if not (np.all(np.isfinite(tau)) and np.all(np.isfinite(pi))):
                continue
            crit = float(stats.chi2.ppf(1 - a_level, K - 1))
            bc = pt['bc'][v] if np.isfinite(pt['bc'][v]) else 0.0
            sb = pt['se_b'][v] if np.isfinite(pt['se_b'][v]) else 0.0
            for par, x, est, se in (
                    ('tau_E0', pi, pt['tau_E0_v'][v], pt['se_a'][v]),
                    ('delta_1', pi - 1, pt['delta_1_v'][v], pt['se_d'][v])):
                if not np.isfinite(est):
                    continue
                f_inf = (float(np.sum(x ** 2 / psi)) if np.all(psi > 0)
                         else np.inf)
                half_b = 10 * max(abs(bc), sb, np.ptp(tau) / max(np.ptp(x), 1e-6),
                                  1e-3)
                bgrid = bc + np.linspace(-half_b, half_b, b_points)

                def AR(a0):
                    r = tau[None, :] - a0 - bgrid[:, None] * x[None, :]
                    den = nu[None, :] + bgrid[:, None] ** 2 * psi[None, :]
                    vals = np.sum(r ** 2 / den, axis=1)
                    j = int(np.argmin(vals))
                    lo_b = bgrid[max(j - 1, 0)]
                    hi_b = bgrid[min(j + 1, b_points - 1)]
                    fun = lambda b: float(np.sum((tau - a0 - b * x) ** 2
                                                 / (nu + b ** 2 * psi)))
                    res = optimize.minimize_scalar(fun, bounds=(lo_b, hi_b),
                                                   method='bounded')
                    return min(float(vals[j]), float(res.fun), f_inf)

                sse = se if np.isfinite(se) and se > 0 else \
                    max(float(np.sqrt(np.mean(nu))), 1e-3)
                half_a = max(10 * sse, 2 * float(np.ptp(tau)), 1e-3)
                low = high = np.nan
                gaps = False
                for _ in range(8):           # widen until the ends reject
                    agrid = est + np.linspace(-half_a, half_a, points)
                    q = np.array([AR(a0) for a0 in agrid])
                    acc = q <= crit
                    if not acc.any():
                        break
                    i = np.flatnonzero(acc)
                    low = -np.inf if acc[0] else float(agrid[i[0]])
                    high = np.inf if acc[-1] else float(agrid[i[-1]])
                    gaps = bool(np.any(~acc[i[0]:i[-1] + 1]))
                    if not (acc[0] or acc[-1]):
                        break
                    half_a *= 4
                rows.append(dict(v=_label(self.vlevels[v]), parameter=par,
                                 K=int(K), df=int(K - 1), estimate=float(est),
                                 low=float(low), high=float(high), gaps=gaps,
                                 crit=crit, alpha=a_level))
        schema = dict(v=pl.Utf8, parameter=pl.Utf8, K=pl.Int64, df=pl.Int64,
                      estimate=pl.Float64, low=pl.Float64, high=pl.Float64,
                      gaps=pl.Boolean, crit=pl.Float64, alpha=pl.Float64)
        return tp.tibble(pl.DataFrame(rows, schema=schema))

    # =================================================================
    # User methods
    # =================================================================
    @property
    def nobs(self):
        '''Experimental observations in the cells used by the outcome
        model (both arms, cells passing the support and anchor filters).
        Rows dropped for missing values or unused cells are excluded;
        `n['exp']` is the count before the cell filter.'''
        pt = self._point
        return int(np.sum((pt['n0'] + pt['n1'])[pt['use']]))

    @property
    def nobs_pre(self):
        '''Pre-exposure observations used by the pi model: those in the
        used cells for the saturated model, all rows for the additive
        lpm/logit (every row informs every fitted cell).'''
        if self.opts['model_pre'] != 'saturated':
            return int(self.n['pre'])
        pt = self._point
        return int(np.sum(pt['n_a'][pt['use']]))

    @property
    def power_parameters(self):
        '''
        Planning inputs of `power.calculate` estimated from the fit,
        as a dict ready to be unpacked into the calculator:

          n      experimental observations in the used cells (nobs).
          n_a    pre-exposure observations used by the pi model
                 (nobs_pre).
          pibar  share pre-exposed, the estimate of pi.
          rho2   share of the variance of pre-exposure explained by Z
                 within the V cells: the spread of pi_hat(z, v) across
                 z within v, net of its sampling noise, relative to
                 pibar(v) (1 - pibar(v)), pooled over v; cells are
                 weighted by their experimental shares, as in the line
                 of Step E3. NaN when the predictors explain no
                 variance net of noise (`power.calculate` then rejects
                 it).
          cells  number of (z, v) cells used.
          adjustment_cells  number of V rows with used cells (the M of
                 the n_a rule, eq-os-na-rule).
          q      share exposed in the used cells.
          sigma  residual SD of the outcome: the SD of Y pooled within
                 (z, v, E) cells.

        `power.calculate(**fit.power_parameters)` gives the smallest
        effect the fielded design detects and, with `effect=`, its
        power; drop `n` and `n_a` to size a new study with the same
        predictors.
        '''
        pt = self._point
        use, vid, M = pt['use'], self.cell_v, self.M
        n0, n1 = pt['n0'], pt['n1']
        ncell = np.where(use, n0 + n1, 0.0)
        n_v = np.bincount(vid, ncell, minlength=M)
        w = _safe_div(ncell, n_v[vid])          # p_hat(z|v) over used cells
        pi = np.where(use, pt['pi'], 0.0)
        eta = np.where(use, pt['eta'], 0.0)
        pibar_v = np.bincount(vid, w * pi, minlength=M)
        dpi = np.where(use, pi - pibar_v[vid], 0.0)
        signal = np.bincount(vid, w * dpi ** 2, minlength=M)
        noise = self._spread_noise(w, eta, pt.get('Sigma'))
        num = float(np.sum(n_v * np.maximum(signal - noise, 0.0)))
        den = float(np.sum(n_v * pibar_v * (1 - pibar_v)))
        rho2 = num / den if den > 0 else np.nan
        if not np.isfinite(rho2) or rho2 <= 0:
            rho2 = np.nan
        # residual SD of Y pooled within (cell, arm)
        me = self._exp_moments(self._y)
        dof = np.where(use[:, None], np.maximum(me['n'] - 1, 0), 0.0)
        var = np.where(dof > 0, np.nan_to_num(me['var']), 0.0)
        sigma = (float(np.sqrt(np.sum(dof * var) / dof.sum()))
                 if dof.sum() > 0 else np.nan)
        return dict(n=self.nobs, n_a=self.nobs_pre,
                    pibar=float(pt['pi_hat']), rho2=float(rho2),
                    cells=int(use.sum()),
                    adjustment_cells=int(np.sum(n_v > 0)),
                    q=float(_safe_div(np.sum(n1[use]), np.sum(ncell))),
                    sigma=sigma)

    def tidy(self):
        return self.estimates

    def _bound_lines(self, rule, population=True, strata=True):
        '''Lines of the sharp-bounds block of summary().'''
        b = self.bounds.to_polars()
        share = float(b['share'][0])

        def block(title, target):
            out = [title, f"{'':12s} [low, high]           CI of the set",
                   rule]
            for r in b.filter(pl.col('target') == target
                              ).iter_rows(named=True):
                out.append(f"{r['parameter']:12s} [{r['low']:8.4f}, "
                           f"{r['high']:8.4f}]  "
                           f"[{r['ci_low']:8.4f}, {r['ci_high']:8.4f}]")
            return out
        s = []
        if strata:
            s = block('Sharp bounds: stratum parameters', 'stratum')
            s.append('(tau_E0, delta_1 among the not / the pre-exposed; '
                     'assumes transport only, no separability)')
        st = b.filter(pl.col('target') == 'stratum')
        po = b.filter(pl.col('target') == 'population')
        if not population:
            po = po.clear()
        differ = (po.height > 0 and not np.allclose(
            st.select('low', 'high').to_numpy(),
            po.select('low', 'high').to_numpy(), atol=1e-8, equal_nan=True))
        if po.height > 0 and (differ or not strata):
            if s:
                s.append('')
            s += block('Sharp bounds: population parameters', 'population')
            s.append('(tau_E, delta in the whole population; assumes '
                     'transport and pre-exposure mean independence)')
        elif po.height > 0:
            s.append('(population parameters tau_E, delta: same bounds, '
                     'pi(z, v) constant)')
        s.append(f"(pooled over the used cells, {share:.1%} of the "
                 f"experimental units; the CI is the basic")
        s.append(" bootstrap interval of the identified set; see .bounds)")
        return s

    def compare(self, truth):
        '''
        Error and coverage against the truth.

        truth  a simulate.data object (its truth() is used) or a tibble
               with columns 'parameter' and 'true'.
        '''
        t = truth.truth() if hasattr(truth, 'truth') else truth
        t = _to_polars(t)
        est = self.estimates.to_polars().with_columns(
            base=pl.col('parameter').str.replace('_unc$', ''))
        res = (est.join(t.rename({'parameter': 'base'}), on='base', how='left')
               .drop('base')
               .with_columns(error=pl.col('estimate') - pl.col('true'),
                             coverage=((pl.col('low') <= pl.col('true'))
                                       & (pl.col('true') <= pl.col('high')))
                             .cast(pl.Int64)))
        return tp.tibble(res)

    def summary(self, diagnostics=False, sensitivity=False, bounds=True,
                population=True, strata=True, uncorrected=False,
                sep_line=True):
        '''
        Print the estimates.

        diagnostics  also print the diagnostics block (balance,
                     support, leverage, linearity, bounds, anchors).
        sensitivity  also print the sensitivity block
                     (fit.sensitivity.summary()).
        bounds       print the pooled sharp bounds (fit.bounds) of the
                     stratum parameters tau_E0, delta_1, Delta_10 and,
                     when they differ, of the population parameters
                     tau_E, delta, Delta, with the bootstrap interval
                     of the identified set.
        population   include the population parameters tau_E, delta,
                     Delta in the estimates table, the bounds block
                     and the sensitivity block (their
                     selection-on-gains analysis).
        strata       include the stratum parameters tau_E0, delta_1,
                     Delta_10 in the same three places.
        uncorrected  also list the _unc versions (without the
                     attenuation correction) of the parameters shown.
        sep_line     separate the groups of the estimates table
                     (strata, population, uncorrected) with a titled
                     line.
        '''
        o = self.opts
        rule = '-' * 62
        s = [
            '=' * 62,
            'Pre-exposure design: (tau_E0, delta_1, pi)',
            rule,
            f"Experimental n = {self.n['exp']} ({self.nobs} in used cells); "
            f"pre-exposure n_a = {self.n['pre']} ({self.nobs_pre} used)",
            f"Z = {self.names['Z']}  ({self.K} levels)",
            f"V = {self.names['V'] or 'none'}  ({self.M} cells)",
            f"Coding: Y {self.coding['Y']}; E {self.coding['E']}; P {self.coding['P']}",
            f"Method: {o['method']}; pi model: {o['model_pre']}; weights: {o['weights']};",
            f"attenuation correction: {o['correct']}; bootstrap: {o['boot']} "
            f"({o['boot_pre']}, {o['ci_method']} {int(o['ci']*100)}% CI)",
            '',
            'Estimates      est.     (se)      CI',
            rule,
        ]
        est = {r['parameter']: r for r in
               self.estimates.to_polars().iter_rows(named=True)}

        def line(k):
            r = est[k]
            return (f"{k:12s} {r['estimate']:8.4f}  ({r['se']:.4f})  "
                    f"[{r['low']:8.4f}, {r['high']:8.4f}]")

        def sep(title):
            if sep_line:
                s.append(f"{title} ".ljust(len(rule), '-'))
        strata_pars = ['tau_E0', 'delta_1', 'Delta_10']
        shown = ((strata_pars if strata else [])
                 + (POPULATION_PARAMETERS if population else []))
        s += [line('pi'), line('ate')]
        if strata:
            sep('Strata parameters')
            s += [line(k) for k in strata_pars]
        if population:
            sep('Population parameters')
            s += [line(k) for k in POPULATION_PARAMETERS]
        if uncorrected and shown:
            sep('Uncorrected')
            s += [line(k + '_unc') for k in shown]
        notes = []
        if strata:
            notes.append('tau_E0, delta_1 among the not / the pre-exposed; '
                         'assumes T and S')
        if population:
            notes.append('tau_E, delta in the whole population, weights '
                         'p(v); assumes T, S, and M')
        if uncorrected and shown:
            notes.append('_unc = without the attenuation correction')
        if notes:
            s.append('(Assumptions: T: transport; S: separability; '
                     'M: pre-exposure mean independence')
            s.append(' ' + '\n '.join(notes) + ')')

        if bounds and self.bounds is not None and (strata or population):
            s += ['', *self._bound_lines(rule, population, strata)]

        if diagnostics:
            d = self.diagnostics
            ar, su, lv = d['assignment_rate'], d['support'], d['leverage']
            li, bd = d['linearity'], d['bounds']
            s += [
                '',
                'Diagnostics',
                rule,
                f"assignment rate: mean {ar['mean']:.3f} (min {ar['min']:.3f}, "
                f"max {ar['max']:.3f})",
                f"support: {su['exp_cells']} experimental cells; "
                f"{su['unsupported_cells']} below the pre-exposure floor "
                f"({su['unsupported_share']:.1%} of units); "
                f"{su['dropped_cells']} dropped ({su['dropped_share']:.1%})",
                f"leverage: {lv['rows_retained']}/{lv['rows']} V rows retained; "
                f"trimmed weight share tau_E0 {lv['trimmed_share_tau_E0']:.1%}, "
                f"delta_1 {lv['trimmed_share_delta_1']:.1%}, "
                f"population {lv['trimmed_share_pop']:.1%}; "
                f"min R {lv['R_min']:.3f}, pooled R {lv['R_pool']:.3f}",
                f"linearity: global p = {li['p_global']:.3f} "
                f"({li['testable_rows']} testable rows); "
                f"sigma_e pooled {self.info['sigma_e_pool']:.4f} "
                f"(noise-corrected {self.info['sigma_e_pool_c']:.4f}); "
                f"sigma_pi pooled {self.info['sigma_pi_pool']:.4f} "
                f"(noise-corrected {self.info['sigma_pi_pool_c']:.4f})",
                f"bounds: rows with empty I_tau {bd['rows_I_tau_empty']}, "
                f"empty I_delta {bd['rows_I_delta_empty']}; "
                f"tau_E0(v) outside I_tau {bd['rows_tau_E0_outside']}, "
                f"delta_1(v) outside I_delta {bd['rows_delta_1_outside']}",
                f"anchor cells: {0 if d['anchors'] is None else d['anchors'].nrow}",
                f"ATE identity gap: {d['ate_identity_gap']:.2e} "
                "(exact for method='cells' with weights='shares')",
            ]

        if sensitivity and (strata or population):
            s += ['', *self.sensitivity._lines(rule, population, strata)]

        s.append('=' * 62)
        print('\n'.join(s))

    def summary_tidy(self):
        self.tidy()
        

class sensitivity():
    '''
    Sensitivity results of an `ate` fit (`fit.sensitivity`).

    tidy()       tibble with one row per conclusion (tau_E0 = 0,
                 delta_1 = 0, Delta_10 = 0): the pooled robustness
                 value RV, its SE, interval and raw upper bound RV_raw
                 (with the sampling noise of pi_hat and tau_hat left
                 in), the critical slope B_critical, and sigma_V and
                 k = RV / sigma_V against the benchmark variable; with
                 several V variables, one column k_<variable> each.
    summary()    print the robustness values, the benchmark table
                 (sigma_V and k for every V variable) and the table
                 above.
    robustness   tibble of the RVs, aggregate and worst-case over the
                 V rows.
    benchmarks   tibble with one row per V variable: the spread of
                 the fitted tau_E0(v) and delta_1(v) across its levels
                 and the k of every conclusion; `benchmark` flags the
                 reference variable (the strongest modifier of
                 tau_E0(v), or the `benchmark` option of `ate`).
    benchmark    name of the reference variable (None without V).
    population   tibble of the selection-on-gains analysis of the
                 population parameters (notes, "Targets (tau_E,
                 delta)"), one row per conclusion (tau_E = 0, delta =
                 0, Delta = 0): RV = |tau_E| / pi, |delta| / (1 - pi),
                 |Delta| (gap-neutral direction), the selection
                 contrast gamma between the strata at the same profile
                 that nulls the conclusion, with SE and interval;
                 gamma_critical (signed); the between-cell gap G =
                 tau_E - tau_E0 (delta - delta_1) with interval and in
                 gamma units gamma_between = G / pi (-G / (1 - pi));
                 fragile = RV < |gamma_between|; attainable = RV <= 2W
                 with W the range of Y; sigma_V and k against the
                 benchmark (tau_E and Delta against sigma_tau_E0,
                 delta against sigma_delta_1).
    W            range of the outcome (max - min).
    '''

    def __init__(self, table, robustness, benchmarks, benchmark,
                 population=None, W=np.nan):
        self.table = table
        self.robustness = robustness
        self.benchmarks = benchmarks
        self.benchmark = benchmark
        self.population = population
        self.W = W

    def tidy(self, population=True):
        '''One row per conclusion: pooled RV, interval, raw upper
        bound, critical value, sigma_V and k (see the class doc). With
        population=True the population rows are stacked below the
        stratum rows (column `target`; columns missing on one side are
        null).'''
        if not population or self.population is None:
            return self.table
        st = self.table.to_polars().with_columns(target=pl.lit('stratum'))
        po = self.population.to_polars().with_columns(
            target=pl.lit('population'))
        return tp.tibble(pl.concat([st, po], how='diagonal'))

    def summary(self, population=True, strata=True):
        '''Print the robustness values, the per-V benchmark table and
        the final table; population=False omits the population
        parameters, strata=False the stratum parameters.'''
        rule = '-' * 62
        print('\n'.join(['=' * 62, *self._lines(rule, population, strata),
                         '=' * 62]))

    def _lines(self, rule, population=True, strata=True):
        population = population and self.population is not None
        conc = {'tau_E0': 'tau_E0 = 0', 'delta_1': 'delta_1 = 0',
                'Delta_10': 'Delta_10 = 0'}
        s = []
        if strata:
            s += ['Sensitivity: robustness values of the pooled line',
                  rule,
                  'conclusion        RV    (raw)      CI               B*',
                  rule]
            for r in self.table.to_polars().iter_rows(named=True):
                s.append(f"{conc[r['conclusion']]:12s} {r['RV']:8.4f} "
                         f"({r['RV_raw']:.4f})  [{r['RV_low']:.4f}, "
                         f"{r['RV_high']:.4f}]   {r['B_critical']:8.4f}")
            s += ['(raw = with the sampling noise of pi_hat and tau_hat, an',
                  ' upper bound; worst-case V rows in .robustness)']
        bench = self.benchmarks.to_polars()
        gap = [''] if s else []        # no leading blank when strata=False
        if bench.height == 0:
            s += [*gap, 'Benchmark: no V variables']
            if population:
                s += ['', *self._population_lines(rule)]
            return s
        chosen = self.benchmark
        w = max(8, max(len(v) for v in bench['variable']))
        head = f"{'V':{w}s}  sigma_tau_E0  sigma_delta_1"
        if strata:
            head += '   k_tau_E0  k_delta_1  k_Delta_10'
        if population:
            head += '  k_tau_E  k_delta  k_Delta'
        wide = '-' * max(len(rule), len(head))
        s += [*gap, 'Benchmark: spread of the fitted effect modification by V, '
              'sigma_V,',
              'and k = RV / sigma_V (tau_E0 and Delta_10 against the spread '
              'of tau_E0(v),',
              'delta_1 against the spread of delta_1(v)'
              + ('; the population k likewise)' if population else ')'),
              wide, head, wide]
        for r in bench.iter_rows(named=True):
            line = (f"{r['variable']:{w}s}  {r['sigma_tau_E0']:12.4f}  "
                    f"{r['sigma_delta_1']:13.4f}")
            if strata:
                line += (f"   {r['k_tau_E0']:8.2f}  {r['k_delta_1']:9.2f}  "
                         f"{r['k_Delta_10']:10.2f}")
            if population:
                line += (f"  {r['k_tau_E']:7.2f}  {r['k_delta']:7.2f}  "
                         f"{r['k_Delta']:7.2f}")
            s.append(line + ('  *' if r['benchmark'] else ''))
        s.append(f"(* = benchmark used in .tidy(): {chosen})")
        if strata:
            s += ['', 'Sensitivity table (pooled RV and k against the '
                  'benchmark)',
                  rule,
                  'conclusion        RV    (raw)      sigma_V      k',
                  rule]
            for r in self.table.to_polars().iter_rows(named=True):
                s.append(f"{conc[r['conclusion']]:12s} {r['RV']:8.4f} "
                         f"({r['RV_raw']:.4f})  {r['sigma_V']:8.4f}  "
                         f"{r['k']:6.2f}")
        if population:
            s += ['', *self._population_lines(rule)]
        return s

    def _population_lines(self, rule):
        '''Lines of the selection-on-gains block of the population
        parameters.'''
        conc = {'tau_E': 'tau_E = 0', 'delta': 'delta = 0',
                'Delta': 'Delta = 0'}
        po = self.population.to_polars()
        s = ['Sensitivity: population parameters (selection on gains, gamma)',
             rule,
             'conclusion        RV      CI                 gamma*       k',
             rule]
        for r in po.iter_rows(named=True):
            s.append(f"{conc[r['conclusion']]:12s} {r['RV']:8.4f}  "
                     f"[{r['RV_low']:.4f}, {r['RV_high']:.4f}]  "
                     f"{r['gamma_critical']:8.4f}  {r['k']:6.2f}"
                     + ('' if r['attainable'] else '  > 2W'))
        s += ['(RV = |tau_E| / pi, |delta| / (1 - pi), |Delta| in the '
              'gap-neutral direction:',
              ' the contrast gamma in responsiveness between the pre-exposed '
              'and the not,',
              ' at the same profile, that nulls the conclusion; gamma* its '
              'signed value;',
              f" k = RV / sigma_V against the benchmark; |gamma| <= 2W = "
              f"{2 * self.W:.4f} for this Y)",
              '',
              'Between-cell gap G = population - stratum, and in gamma units',
              rule,
              'conclusion         G      CI                 gamma_between',
              rule]
        fragile = []
        for r in po.filter(pl.col('conclusion').is_in(['tau_E', 'delta'])
                           ).iter_rows(named=True):
            s.append(f"{conc[r['conclusion']]:12s} {r['G']:8.4f}  "
                     f"[{r['G_low']:.4f}, {r['G_high']:.4f}]  "
                     f"{r['gamma_between']:8.4f}"
                     + ('  !' if r['fragile'] else ''))
            if r['fragile']:
                fragile.append(r['conclusion'])
        s += ['(G = tau_E - tau_E0, delta - delta_1: selection on gains '
              'across the measured',
              ' profiles, identified; gamma_between = G / pi, -G / (1 - pi); '
              '! = fragile,',
              ' RV < |gamma_between|: within-profile selection no larger '
              'than the one',
              f" observed across profiles overturns it"
              + (f" [{', '.join(fragile)}])" if fragile else ')')]
        return s


# ---------------------------------------------------------------------
# Automatic selection of Z and V
# ---------------------------------------------------------------------
# parameters carried in select.table: the strata parameters (reference)
# and the population parameters
SELECT_PARAMETERS = ['pi', 'ate', 'tau_E0', 'delta_1', 'Delta_10',
                     'tau_E', 'delta', 'Delta']
# population counterpart of each stratum parameter
POPULATION_OF = {'tau_E0': 'tau_E', 'delta_1': 'delta', 'Delta_10': 'Delta'}

SELECT_GATES = dict(linearity_alpha=.05, R_pool=R_POOL_WARN,
                    max_trimmed=.2, max_dropped=.2, bounds=True,
                    rv_positive=False, min_k=None)

# the gates, in reporting order, with the short code used in summary()
_GATE_CODES = [('linearity', 'L'), ('R_pool', 'R'), ('trimmed', 'T'),
               ('support', 'S'), ('bounds', 'B'), ('sensitivity', 'V'),
               ('benchmark', 'K')]


def _tight(fig):
    '''Tight layout now and at every later draw (resizes, show).
    tight_layout() leaves a placeholder engine, so the persistent
    engine is set afterwards. A figure the user gave another layout
    engine (e.g. constrained) is left alone.'''
    get = getattr(fig, 'get_layout_engine', None)
    engine = get() if get else None
    if engine is not None and type(engine).__name__ not in (
            'PlaceHolderLayoutEngine', 'TightLayoutEngine'):
        return
    fig.tight_layout()
    try:
        fig.set_layout_engine('tight')
    except (RuntimeError, AttributeError):   # old matplotlib
        pass


def _subsets(items, lo, hi):
    from itertools import combinations
    hi = len(items) if hi is None else min(hi, len(items))
    for k in range(lo, hi + 1):
        yield from combinations(items, k)


class select():

    def __init__(self, data_exp, data_pre=None, *,
                 Y='Y', E='E', P='P', Z=None, V=None, X=None,
                 min_Z=1, max_Z=2, max_V=2, include_no_V=True,
                 target=('tau_E0', 'delta_1'), criterion='sum',
                 boot=300, refit_boot=2000, refit=True, gates=None,
                 keep_fits=True, verbose=False, seed=None, **options):
        '''
        Search the Z / V specification that gives the most precise
        strata parameters among the combinations that pass the
        diagnostics and the sensitivity checks.

        Every admissible pair (Z subset, V subset) built from the
        candidate lists is fit with `ate` and a short bootstrap. The
        combinations are then ranked (1) by whether they pass all the
        gates below, (2) by the number of gates passed, and (3) by the
        width of the confidence intervals of the strata parameters,
        the main criterion. The best combination is refit with the
        full bootstrap.

        Input
        -----
        data_exp, data_pre, Y, E, P  as in `ate`.
        Z        candidate pre-exposure predictors (list of column
                 names). Required unless X is given.
        V        candidate adjustment variables. May overlap with Z:
                 a variable is never used in both roles at once.
        X        candidates for either role: every X variable is tried
                 both as a Z and as a V (never both at once in one
                 combination). Variables given only in Z or only in V
                 keep their role. X may be given alone or with Z and V.
        min_Z, max_Z   size range of the Z subsets (default 1 to 2).
        max_V    largest V subset (default 2). include_no_V also tries
                 the unconditional analysis (V = none).
        target   strata parameters whose interval width is minimised:
                 any of 'tau_E0', 'delta_1', 'Delta_10' (default the
                 first two).
        criterion  'sum' (default) or 'max' of the target widths. The
                 width is the normal-approximation width 2 z se from
                 the screening bootstrap, which is stable with few

         replications; the refit uses your ci_method.
        boot     screening bootstrap replications per combination
                 (default 300; the linearity test uses the same).
        refit_boot, refit  replications of the final fit of the best
                 combination (default 2000); refit=False skips it.
        gates    dict overriding SELECT_GATES:
                   linearity_alpha  fail if the global linearity p-value
                                    is below this (None to skip)
                   R_pool           minimum pooled reliability of pi_hat
                   max_trimmed      maximum weight share trimmed for
                                    lack of leverage (tau_E0 or delta_1)
                   max_dropped      maximum share of experimental units
                                    in dropped cells
                   bounds           fail if in any retained V row the
                                    interval of tau_E0(v) or delta_1(v)
                                    is disjoint from the bootstrap range
                                    of its sharp-bounds intersection
                                    (falsification beyond sampling noise;
                                    the point intersection alone empties
                                    by noise with many cells per row)
                   rv_positive      fail if the pooled robustness value
                                    of a target is 0. Off by default: the
                                    noise-corrected RV clips to 0 by
                                    chance when separability holds
                   min_k            minimum benchmark ratio k = RV /
                                    sigma_V of the targets (None to skip)
                 The robustness values and k are always reported; with
                 the default gates, sensitivity enters the table, not
                 the ranking.
        keep_fits  keep the screening `ate` objects in `fits`.
        verbose  print each combination as it is fit.
        seed     integer seed.
        options  any other `ate` option (method, model_pre, weights,
                 correct, R_floor, ci, ci_method, levels, ...), applied
                 to every fit.

        Output
        ------
        An object with:
          .table   tibble, one row per combination, ranked: Z, V (lists
                   of names; [''] for no V), sizes, estimates and SEs
                   of the strata and the population parameters,
                   the width criterion, the gate metrics, one ok_<gate>
                   flag per active gate, n_pass, pass_all, rank, and
                   the error message of combinations that failed to fit.
          .active_gates  names of the gates in use.
          .pools   dict(Z=[...], V=[...]) of the variables tried in
                   each role (the candidates plus X).
          .best    dict(Z=[...], V=[...]) of the top-ranked combination.
          .fit     the refit `ate` object of the best combination
                   (None when refit=False).
          .fits    dict {(Z tuple, V tuple): screening ate} if kept.
          .tidy()  the table as a tidy tibble; tidy(long=True) has one
                   row per combination and parameter.
          .summary()  print the ranked table.
          .plot()  compare the interval widths across combinations.
          .plot_estimates()  estimates and intervals of the strata
                   parameters across combinations, one panel each.
          .plot_distance()  absolute distance of the strata (and
                   population) parameters from the ATE across
                   combinations.
          .plot_summary()  the default plot_estimates panels plus the
                   default plot_distance panel.
        '''
        for k in ('Z', 'V', 'boot', 'linearity_boot', 'seed'):
            if k in options:
                raise TypeError(f"{k!r} is controlled by select")
        known = inspect.signature(ate.__init__).parameters
        unknown = set(options) - set(known)
        if unknown:
            raise TypeError(f"Unknown ate option(s): {sorted(unknown)}")
        Zc, Vc, Xc = _as_list(Z), _as_list(V), _as_list(X)
        if not Zc and not Xc:
            raise ValueError("At least one Z (or X) candidate is required")
        target = _as_list(target)
        bad = set(target) - {'tau_E0', 'delta_1', 'Delta_10'}
        if bad:
            raise ValueError(f"target must be among tau_E0, delta_1, "
                             f"Delta_10; got {bad}")
        if criterion not in ('sum', 'max'):
            raise ValueError("criterion must be 'sum' or 'max'")
        self.gates = {**SELECT_GATES, **(gates or {})}
        unknown = set(self.gates) - set(SELECT_GATES)
        if unknown:
            raise ValueError(f"Unknown gate(s): {sorted(unknown)}")
        self.active_gates = self._active_gates()
        self.candidates = dict(Z=Zc, V=Vc, X=Xc)
        # pools of each role: the X candidates join both
        self.pools = dict(Z=Zc + [x for x in Xc if x not in Zc],
                          V=Vc + [x for x in Xc if x not in Vc])
        self.target, self.criterion = target, criterion
        self.options = dict(options)
        self.names = dict(Y=Y, E=E, P=P)
        self.opts = dict(min_Z=min_Z, max_Z=max_Z, max_V=max_V,
                         include_no_V=include_no_V, boot=boot,
                         refit_boot=refit_boot, seed=seed)
        self.rng = np.random.default_rng(seed)

        if isinstance(data_exp, dict):
            data_pre = data_exp['pre']
            data_exp = data_exp['exp']
        if data_pre is None:
            raise ValueError("The pre-exposure sample `data_pre` is required")
        self._data = (data_exp, data_pre)

        self.combinations = self._combinations()
        if not self.combinations:
            raise ValueError("No admissible (Z, V) combination")
        self.fits = {}
        rows = []
        for i, (Zs, Vs) in enumerate(self.combinations):
            if verbose:
                print(f"[{i + 1}/{len(self.combinations)}] Z={list(Zs)} "
                      f"V={list(Vs) or 'none'}", flush=True)
            fit, err = self._screen(Zs, Vs)
            if keep_fits and fit is not None:
                self.fits[(Zs, Vs)] = fit
            rows.append(self._row(Zs, Vs, fit, err))
        self.table = self._rank(rows)
        top = self.table.to_polars().row(0, named=True)
        self.best = dict(Z=[z for z in top['Z'] if z],
                         V=[v for v in top['V'] if v])
        self.fit = None
        if refit and np.isfinite(top['width']):
            self.fit = ate(data_exp, data_pre, Y=Y, E=E, P=P,
                           Z=self.best['Z'], V=self.best['V'] or None,
                           boot=refit_boot,
                           seed=int(self.rng.integers(2 ** 31)),
                           **self.options)
        elif refit:
            warnings.warn("No combination produced finite intervals for "
                          "the targets; nothing to refit", stacklevel=2)

    # -----------------------------------------------------------------
    def _active_gates(self):
        g = self.gates
        on = dict(linearity=g['linearity_alpha'] is not None,
                  R_pool=g['R_pool'] is not None,
                  trimmed=g['max_trimmed'] is not None,
                  support=g['max_dropped'] is not None,
                  bounds=bool(g['bounds']),
                  sensitivity=bool(g['rv_positive']),
                  benchmark=g['min_k'] is not None)
        return [name for name, _ in _GATE_CODES if on[name]]

    def _combinations(self):
        o = self.opts
        Zc, Vc = self.pools['Z'], self.pools['V']
        Vsets = list(_subsets(Vc, 0 if o['include_no_V'] else 1,
                              o['max_V']))
        if not Vsets:
            Vsets = [()]
        combos = []
        for Zs in _subsets(Zc, max(o['min_Z'], 1), o['max_Z']):
            for Vs in Vsets:
                if set(Zs) & set(Vs):
                    continue
                combos.append((Zs, Vs))
        return combos

    @staticmethod
    def _lab(names):
        names = [n for n in names if n]
        return '+'.join(names) if names else 'none'

    def _screen(self, Zs, Vs):
        data_exp, data_pre = self._data
        nm = self.names
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fit = ate(data_exp, data_pre, Y=nm['Y'], E=nm['E'],
                          P=nm['P'], Z=list(Zs), V=list(Vs) or None,
                          boot=self.opts['boot'],
                          seed=int(self.rng.integers(2 ** 31)),
                          **self.options)
            return fit, None
        except Exception as e:      # a combination that cannot be fit
            return None, f"{type(e).__name__}: {e}"

    def _row(self, Zs, Vs, fit, err):
        g = self.gates
        row = dict(Z=list(Zs), V=list(Vs) or [''],
                   n_Z=len(Zs), n_V=len(Vs))
        metrics = ['K', 'M', 'nobs', 'nobs_pre', 'R_pool', 'p_linearity',
                   'trimmed', 'dropped', 'rows_outside_I',
                   'RV_tau_E0', 'RV_delta_1', 'RV_Delta_10',
                   'k_tau_E0', 'k_delta_1']
        params = SELECT_PARAMETERS
        gates = self.active_gates
        if fit is None:
            row.update({m: np.nan for m in metrics})
            for p in params:
                for sfx in ('', '_se', '_low', '_high', '_width'):
                    row[p + sfx] = np.nan
            row['width'] = np.nan
            row.update({f'ok_{k}': False for k in gates})
            row['error'] = err
            return row

        ci = fit.opts['ci']
        z = stats.norm.ppf(1 - (1 - ci) / 2)
        est = {r['parameter']: r for r in
               fit.estimates.to_polars().iter_rows(named=True)}
        for p in params:
            row[p] = est[p]['estimate']
            row[p + '_se'] = est[p]['se']
            row[p + '_low'] = est[p]['low']
            row[p + '_high'] = est[p]['high']
            row[p + '_width'] = 2 * z * est[p]['se']
        widths = np.array([row[t + '_width'] for t in self.target])
        row['width'] = (float(widths.sum()) if self.criterion == 'sum'
                        else float(widths.max()))
        if not all(np.isfinite(row[t]) for t in self.target):
            row['width'] = np.nan      # no estimate, whatever the replicates

        d, s = fit.diagnostics, fit.sensitivity.robustness.to_polars()
        rv = {(r['conclusion'], r['scope']): r['RV']
              for r in s.iter_rows(named=True)}
        # rows whose target interval is disjoint from the bootstrap
        # range of the bounds intersection (NaN comparisons are False)
        by_v = fit.by_v.to_polars()
        c = pl.col
        outside = by_v.filter(c('retained') & (
            (c('tau_E0_high') < c('I_tau_lo_low'))
            | (c('tau_E0_low') > c('I_tau_hi_high'))
            | (c('delta_1_high') < c('I_delta_lo_low'))
            | (c('delta_1_low') > c('I_delta_hi_high')))).height
        kk = fit.benchmark.get('k', {})
        row.update({
            'K': fit.K, 'M': fit.M, 'nobs': fit.nobs, 'nobs_pre': fit.nobs_pre,
            'R_pool': fit.info['R_pool'],
            'p_linearity': d['linearity']['p_global'],
            'trimmed': round(max(d['leverage']['trimmed_share_tau_E0'],
                                 d['leverage']['trimmed_share_delta_1'],
                                 0.0), 10),
            'dropped': d['support']['dropped_share'],
            'rows_outside_I': outside,
            'RV_tau_E0': rv[('tau_E0', 'agg')],
            'RV_delta_1': rv[('delta_1', 'agg')],
            'RV_Delta_10': rv[('Delta_10', 'agg')],
            'k_tau_E0': float(kk.get('tau_E0', np.nan)),
            'k_delta_1': float(kk.get('delta_1', np.nan)),
        })

        def ge(x, thr):          # nan (not computable) does not fail
            return bool(not np.isfinite(x) or x >= thr)

        def le(x, thr):
            return bool(not np.isfinite(x) or x <= thr)

        ktargets = [t for t in self.target if t != 'Delta_10']
        checks = dict(
            linearity=lambda: ge(row['p_linearity'], g['linearity_alpha']),
            R_pool=lambda: ge(row['R_pool'], g['R_pool']),
            trimmed=lambda: le(row['trimmed'], g['max_trimmed']),
            support=lambda: le(row['dropped'], g['max_dropped']),
            bounds=lambda: outside == 0,
            sensitivity=lambda: all(np.isfinite(row[f'RV_{t}'])
                                    and row[f'RV_{t}'] > 0
                                    for t in self.target),
            benchmark=lambda: all(ge(row[f'k_{t}'], g['min_k'])
                                  for t in ktargets))
        finite = np.isfinite(row['width'])
        for k in gates:      # no estimate: every gate fails
            row[f'ok_{k}'] = bool(finite and checks[k]())
        row['error'] = None
        return row

    def _rank(self, rows):
        gates = [f'ok_{name}' for name in self.active_gates]
        for r in rows:
            r['n_pass'] = int(sum(r[k] for k in gates))
            r['pass_all'] = bool(r['n_pass'] == len(gates))
        order = sorted(
            range(len(rows)),
            key=lambda i: (not rows[i]['pass_all'], -rows[i]['n_pass'],
                           rows[i]['width'] if np.isfinite(rows[i]['width'])
                           else np.inf))
        rows = [rows[i] for i in order]
        for rk, r in enumerate(rows, 1):
            r['rank'] = rk
        first = ['rank', 'Z', 'V', 'pass_all', 'n_pass', 'width']
        df = pl.DataFrame(rows, infer_schema_length=None)
        df = df.select(first + [c for c in df.columns if c not in first])
        return tp.tibble(df)

    # -----------------------------------------------------------------
    def tidy(self, long=False):
        '''
        Tidy tibble of the ranked combinations.

        long=False  one row per combination: rank, Z and V (lists of
                    column names; [''] for no V), pass_all,
                    n_pass (number of gates passed), width, and for
                    each of pi, ate, the strata parameters tau_E0,
                    delta_1, Delta_10 and the population parameters
                    tau_E, delta, Delta the
                    estimate, _se, _low, _high (the interval of the
                    screening fit, under ci_method) and _width (2 z se,
                    the ranking width), the gate metrics, one ok_<gate>
                    flag per active gate and error (the same as
                    `table`).
        long=True   one row per combination and parameter: rank, Z, V,
                    pass_all, n_pass, n_gates, width, parameter,
                    estimate, se, ci_low, ci_high, ci_width.
        '''
        if not long:
            return self.table
        df = self.table.to_polars()
        ids = ['rank', 'Z', 'V', 'pass_all', 'n_pass', 'width']
        params = SELECT_PARAMETERS
        parts = []
        for k in params:
            parts.append(df.select(
                ids + [pl.lit(k).alias('parameter'),
                       pl.col(k).alias('estimate'),
                       pl.col(k + '_se').alias('se'),
                       pl.col(k + '_low').alias('ci_low'),
                       pl.col(k + '_high').alias('ci_high'),
                       pl.col(k + '_width').alias('ci_width')]))
        out = (pl.concat(parts)
               .with_columns(n_gates=pl.lit(len(self.active_gates)))
               .select(ids[:5] + ['n_gates', 'width', 'parameter',
                                  'estimate', 'se', 'ci_low', 'ci_high',
                                  'ci_width'])
               .sort(['rank', pl.col('parameter')
                      .replace_strict({k: i for i, k in enumerate(params)},
                                      return_dtype=pl.Int64)]))
        return tp.tibble(out)

    def plot(self, n=20, parameters=None, ax=None, criterion=True):
        '''
        Compare the confidence interval widths across combinations.

        One row per combination, best at the top, labelled "Z | V".
        A bar shows the width criterion (sum or max of the target
        widths; filled when every gate is passed, hollow otherwise)
        and a marker shows the CI width of each parameter. The number
        of gates passed is printed at the right of each row.

        n           number of top-ranked combinations (None for all).
                    Combinations without a finite width are skipped.
        parameters  parameters whose widths are drawn (default: the
                    targets of the selection); any of pi, ate, tau_E0,
                    delta_1, Delta_10, tau_E, delta, Delta.
        ax          matplotlib Axes to draw on (default: a new figure
                    sized to the number of rows).
        criterion   draw the criterion bar.

        Returns the Axes.
        '''
        import matplotlib.pyplot as plt
        params = self.target if parameters is None else _as_list(parameters)
        df = self.table.to_polars().filter(pl.col('width').is_finite())
        if n is not None:
            df = df.head(n)
        if df.height == 0:
            raise ValueError("No combination with a finite width to plot")
        rows = list(df.iter_rows(named=True))
        y = np.arange(len(rows))[::-1]
        if ax is None:
            _, ax = plt.subplots(figsize=(8, .35 * len(rows) + 1.5))
        if criterion:
            for yi, r in zip(y, rows):
                ax.barh(yi, r['width'], height=.6,
                        color='0.85' if r['pass_all'] else 'none',
                        edgecolor='0.6', linewidth=.8, zorder=1)
        markers = ['o', 's', 'D', '^', 'v']
        for j, k in enumerate(params):
            ax.scatter([r[k + '_width'] for r in rows], y, zorder=3,
                       marker=markers[j % len(markers)], s=30, label=k)
        ng = len(self.active_gates)
        xmax = max(max(r['width'] for r in rows),
                   max(r[k + '_width'] for r in rows for k in params))
        for yi, r in zip(y, rows):
            ax.text(xmax * 1.03, yi, f"{r['n_pass']}/{ng}", va='center',
                    fontsize=8, color='0.3')
        ax.set_yticks(y)
        ax.set_yticklabels([f"{self._lab(r['Z'])} | {self._lab(r['V'])}"
                            for r in rows], fontsize=8)
        ax.set_xlim(0, xmax * 1.12)
        ci = int(self.options.get('ci', .95) * 100)
        ax.set_xlabel(f"{ci}% CI width")
        ax.set_title(f"Interval widths by (Z, V); bar: {self.criterion} of "
                     f"{', '.join(self.target)} (filled: all gates passed); "
                     "right: gates passed", fontsize=9)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(axis='x', linewidth=.3)
        _tight(ax.figure)
        return ax

    @staticmethod
    def _shown(shown, total):
        '''Title note when only the first `shown` of `total` are drawn.'''
        return f" (first {shown} of {total} shown)" if shown < total else ""

    def plot_estimates(self, min_pass=5, n=10, ate=True,
                       parameters=('tau_E0', 'delta_1'), population=False,
                       ci=True, panels=True, axes=None, annotate=True):
        '''
        Estimates and confidence intervals of the strata parameters
        across combinations.

        The (Z, V) combinations are the categories of the y axis
        (labelled "Z | V", best at the top). Each parameter is drawn
        with its estimate and interval from the screening fit (under
        ci_method), either in one panel per parameter (panels=True,
        default) or all in one plot (panels=False: one colour and
        marker per parameter, with a legend). Filled markers: every gate
        passed; hollow: some gate failed. The number of gates passed
        is printed at the right.

        min_pass    keep the combinations that pass at least this many
                    gates (default 5, capped at the number of active
                    gates, so the default keeps those passing all).
        n           at most this many top-ranked combinations (default
                    10; None for all that qualify). The title says
                    when only the first n of those qualifying are shown.
        ate         include the ATE, first (default True).
        parameters  parameters after the ATE (default the strata
                    parameters tau_E0 and delta_1); any of pi, ate,
                    tau_E0, delta_1, Delta_10, tau_E, delta, Delta.
        population  also draw, after them, the population counterpart
                    of each stratum parameter in `parameters` (tau_E
                    for tau_E0, delta for delta_1, Delta for Delta_10;
                    default False).
        ci          draw the confidence intervals (default True);
                    False shows the point estimates only.
        panels      True (default): one panel per parameter, side by
                    side, sharing the y axis; False: one plot with
                    the parameters overlaid.
        axes        matplotlib Axes to draw on: one Axes when
                    panels=False, a sequence with one Axes per
                    parameter when panels=True (default: a new figure).
        annotate    print the gates passed at the right (default True).

        Returns the array of Axes (panels=True) or the Axes.
        '''
        import matplotlib.pyplot as plt
        params = _as_list(parameters)
        if population:
            params += [POPULATION_OF[k] for k in params
                       if k in POPULATION_OF and POPULATION_OF[k] not in params]
        if ate:
            params = ['ate'] + [k for k in params if k != 'ate']
        bad = [k for k in params if k not in SELECT_PARAMETERS]
        if bad:
            raise ValueError(f"parameters must be among {SELECT_PARAMETERS}; "
                             f"got {bad}")
        min_pass = min(min_pass, len(self.active_gates))
        df = (self.table.to_polars()
              .filter((pl.col('n_pass') >= min_pass)
                      & pl.all_horizontal([pl.col(k).is_finite()
                                           for k in params])))
        total = df.height
        if n is not None:
            df = df.head(n)
        if df.height == 0:
            raise ValueError(f"No combination with finite estimates passes "
                             f"{min_pass} gates")
        rows = list(df.iter_rows(named=True))
        y = np.arange(len(rows))[::-1]
        ng = len(self.active_gates)
        level = int(self.options.get('ci', .95) * 100)
        xlabel = f"estimate and {level}% CI" if ci else "estimate"
        markers = ['o', 's', 'D', '^', 'v']
        labels = [f"{self._lab(r['Z'])} | {self._lab(r['V'])}" for r in rows]
        title = (f"Estimates by (Z, V); combinations passing >= {min_pass} "
                 f"gates{self._shown(len(rows), total)}; filled: all gates "
                 "passed; right: gates passed")

        def draw(ax, k, yk, color, marker, label=None):
            for yi, r in zip(yk, rows):
                lo, hi = r[k + '_low'], r[k + '_high']
                if ci and np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([lo, hi], [yi, yi], color=color, linewidth=1.2,
                            zorder=2)
                ax.plot(r[k], yi, marker=marker, markersize=5, zorder=3,
                        color=color, linestyle='none',
                        markerfacecolor=color if r['pass_all'] else 'white')
            if label is not None:        # legend proxy
                ax.plot([], [], marker=marker, color=color, linestyle='none',
                        label=label)

        def gates_passed(ax):
            if not annotate:
                return
            xmin, xmax = ax.get_xlim()
            for yi, r in zip(y, rows):
                ax.text(xmax + .02 * (xmax - xmin), yi, f"{r['n_pass']}/{ng}",
                        va='center', fontsize=8, color='0.3', clip_on=False)

        if not panels:
            if axes is None:
                _, ax = plt.subplots(
                    figsize=(8, (.2 + .15 * len(params)) * len(rows) + 1.5))
            else:
                ax = np.atleast_1d(axes)[0]
            # dodge the parameters within each row
            step = .7 / len(params)
            offsets = (np.arange(len(params)) - (len(params) - 1) / 2) * step
            for j, k in enumerate(params):
                draw(ax, k, y - offsets[j], f'C{j}', markers[j % len(markers)],
                     PARAMETER_TEX.get(k, k))
            ax.axvline(0, color='0.5', linewidth=.8, linestyle='--', zorder=1)
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_ylim(-1, len(rows))
            ax.set_xlabel(xlabel)
            ax.grid(axis='x', linewidth=.3)
            ax.legend(fontsize=9, loc='best')
            gates_passed(ax)
            ax.figure.suptitle(title, fontsize=9)
            _tight(ax.figure)
            return ax

        if axes is None:
            _, axes = plt.subplots(1, len(params), sharey=True,
                                   figsize=(4 * len(params) + 1,
                                            .35 * len(rows) + 1.5))
        axes = np.atleast_1d(axes)
        if len(axes) != len(params):
            raise ValueError("axes must have one Axes per parameter")
        for ax, k in zip(axes, params):
            draw(ax, k, y, 'C0', 'o')
            ax.axvline(0, color='0.5', linewidth=.8, linestyle='--', zorder=1)
            ax.set_title(PARAMETER_TEX.get(k, k), fontsize=11)
            ax.set_xlabel(xlabel)
            ax.grid(axis='x', linewidth=.3)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels, fontsize=8)
        axes[0].set_ylim(-1, len(rows))
        gates_passed(axes[-1])
        fig = axes[0].figure
        fig.suptitle(title, fontsize=9)
        _tight(fig)
        return axes

    def plot_distance(self, min_pass=5, n=None,
                      parameters=('tau_E0', 'delta_1'), population=False,
                      ci=False, ax=None, annotate=True):
        '''
        Absolute distance of the strata and the population parameters
        from the ATE across combinations, in one panel.

        The y axis is that of `plot_estimates` (the "Z | V"
        combinations, best at the top); the x axis is |estimate -
        ATE| of the same combination, with a line at zero. One colour
        and marker per parameter, with a legend. Filled markers:
        every gate passed; hollow: some gate failed. The number of
        gates passed is printed at the right.

        min_pass, n, parameters  as in `plot_estimates` (the ATE
                    itself is not drawn).
        population  also draw the population counterpart of each
                    stratum parameter (default False).
        ci          draw intervals of the absolute distances (default
                    False). The interval of the signed distance comes
                    from the joint bootstrap replicates of the
                    parameter and the ATE in the screening fit
                    (percentile, pivoted on the uncorrected line for
                    the corrected targets as in the estimates) and is
                    mapped through the absolute value: its lower end
                    is 0 when it covers 0. Needs keep_fits=True;
                    otherwise only the points are drawn, with a
                    warning.
        ax          matplotlib Axes to draw on (default: a new figure).
        annotate    print the gates passed at the right (default True).

        Returns the Axes.
        '''
        import matplotlib.pyplot as plt
        params = [k for k in _as_list(parameters) if k != 'ate']
        if population:
            params += [POPULATION_OF[k] for k in params
                       if k in POPULATION_OF and POPULATION_OF[k] not in params]
        bad = [k for k in params if k not in SELECT_PARAMETERS]
        if bad:
            raise ValueError(f"parameters must be among {SELECT_PARAMETERS}; "
                             f"got {bad}")
        min_pass = min(min_pass, len(self.active_gates))
        df = (self.table.to_polars()
              .filter((pl.col('n_pass') >= min_pass)
                      & pl.col('ate').is_finite()
                      & pl.all_horizontal([pl.col(k).is_finite()
                                           for k in params])))
        total = df.height
        if n is not None:
            df = df.head(n)
        if df.height == 0:
            raise ValueError(f"No combination with finite estimates passes "
                             f"{min_pass} gates")
        rows = list(df.iter_rows(named=True))
        if ci and not self.fits:
            warnings.warn("The screening fits were not kept (keep_fits="
                          "False): the distances are drawn without "
                          "intervals", stacklevel=2)
            ci = False
        y = np.arange(len(rows))[::-1]
        ng = len(self.active_gates)
        level = self.options.get('ci', .95)
        alpha = 1 - level
        markers = ['o', 's', 'D', '^', 'v']
        labels = [f"{self._lab(r['Z'])} | {self._lab(r['V'])}" for r in rows]
        if ax is None:
            _, ax = plt.subplots(
                figsize=(8, (.2 + .15 * len(params)) * len(rows) + 1.5))

        def interval(r, k):
            '''Bootstrap interval of |est_k - ate| for one combination:
            the interval of the signed distance mapped through abs.'''
            fit = self.fits.get((tuple(z for z in r['Z'] if z),
                                 tuple(v for v in r['V'] if v)))
            if fit is None or not fit.boot or k not in fit.boot:
                return np.nan, np.nan
            pt, bt = fit._point, fit.boot
            est = pt[k] - pt['ate']
            rep = bt[k] - bt['ate']
            plug = (pt[k + '_unc'] - pt['ate']
                    if fit.opts['correct'] and k + '_unc' in bt else est)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                d = rep - plug
                lo = est - np.nanpercentile(d, 100 * (1 - alpha / 2))
                hi = est - np.nanpercentile(d, 100 * alpha / 2)
            if lo <= 0 <= hi:
                return 0.0, max(abs(lo), abs(hi))
            return min(abs(lo), abs(hi)), max(abs(lo), abs(hi))

        step = .7 / len(params)
        offsets = (np.arange(len(params)) - (len(params) - 1) / 2) * step
        for j, k in enumerate(params):
            color, marker = f'C{j}', markers[j % len(markers)]
            for yi, r in zip(y - offsets[j], rows):
                dist = abs(r[k] - r['ate'])
                if ci:
                    lo, hi = interval(r, k)
                    if np.isfinite(lo) and np.isfinite(hi):
                        ax.plot([lo, hi], [yi, yi], color=color,
                                linewidth=1.2, zorder=2)
                ax.plot(dist, yi, marker=marker, markersize=5, zorder=3,
                        color=color, linestyle='none',
                        markerfacecolor=color if r['pass_all'] else 'white')
            ax.plot([], [], marker=marker, color=color, linestyle='none',
                    label='|' + PARAMETER_TEX.get(k, k) + r' $-$ ATE|')
        ax.axvline(0, color='0.5', linewidth=.8, linestyle='--', zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_ylim(-1, len(rows))
        ax.set_xlabel("absolute distance from the ATE"
                      + (f" and {int(level * 100)}% CI" if ci else ""))
        ax.grid(axis='x', linewidth=.3)
        ax.legend(fontsize=9, loc='best')
        if annotate:
            xmin, xmax = ax.get_xlim()
            for yi, r in zip(y, rows):
                ax.text(xmax + .02 * (xmax - xmin), yi, f"{r['n_pass']}/{ng}",
                        va='center', fontsize=8, color='0.3', clip_on=False)
        ax.figure.suptitle(
            f"Absolute distance from the ATE by (Z, V); combinations passing >= "
            f"{min_pass} gates{self._shown(len(rows), total)}; filled: all "
            "gates passed; right: gates passed", fontsize=9)
        _tight(ax.figure)
        return ax

    def plot_summary(self, min_pass=5, n=10, width=13):
        '''
        The default `plot_estimates` panels (ATE, tau_E0, delta_1 with
        intervals) followed by the default `plot_distance` panel
        (|tau_E0 - ATE| and |delta_1 - ATE|), sharing the y axis.

        min_pass, n  as in `plot_estimates`.
        width        figure width in inches (default 13, the width of
                     the three-panel `plot_estimates`).

        Returns the array of the four Axes.
        '''
        import matplotlib.pyplot as plt
        est = ['ate', 'tau_E0', 'delta_1']
        df = (self.table.to_polars()
              .filter((pl.col('n_pass') >= min(min_pass,
                                                len(self.active_gates)))
                      & pl.all_horizontal([pl.col(k).is_finite()
                                           for k in est])))
        total = df.height
        nrows = total if n is None else min(n, total)
        _, axes = plt.subplots(1, 4, sharey=True,
                               figsize=(width, .35 * max(nrows, 1) + 1.5))
        self.plot_estimates(min_pass=min_pass, n=n, axes=axes[:3],
                            annotate=False)
        self.plot_distance(min_pass=min_pass, n=n, ax=axes[3])
        axes[3].set_title('distance from ATE', fontsize=11)
        axes[3].set_xlabel('|estimate - ATE|')
        axes[3].legend(fontsize=8, loc='best')
        fig = axes[0].figure
        fig.suptitle(
            f"Estimates and distance from the ATE by (Z, V); combinations "
            f"passing >= {min(min_pass, len(self.active_gates))} gates"
            f"{self._shown(nrows, total)}; filled: all gates passed; right: "
            "gates passed", fontsize=9)
        _tight(fig)
        return axes

    def summary(self, n=10, verbose=False):
        '''
        Print the ranked combinations.

        n        number of rows to print (None for all). The `gates`
                 column lists the codes of the active gates passed: L
                 linearity, R pooled reliability, T trimmed share, S
                 support, B bounds, V robustness values > 0, K
                 benchmark ratio.
        verbose  also print, as a footnote, the meaning of every
                 column of the table and of the gates in use.
        '''
        df = self.table.to_polars()
        rows = df.iter_rows(named=True)
        tot = df.height
        shown = list(rows)[:tot if n is None else n]
        active = [(n, c) for n, c in _GATE_CODES if n in self.active_gates]
        codes = ''.join(c for _, c in active)
        legend = dict(L='linearity', R='pooled reliability',
                      T='trimmed share', S='support', B='bounds',
                      V='RV > 0', K='benchmark k')
        rule = '-' * 100
        s = ['=' * 100,
             f"Selection of Z and V: {tot} combinations "
             f"({len(self.combinations)} tried); criterion: {self.criterion} "
             f"of {int(self.options.get('ci', .95) * 100)}% CI widths of "
             f"{', '.join(self.target)}",
             f"candidates Z = {self.candidates['Z'] or 'none'}; "
             f"V = {self.candidates['V'] or 'none'}; "
             f"X (either) = {self.candidates['X'] or 'none'}; "
             f"screening bootstrap {self.opts['boot']}",
             f"best: Z = {self.best['Z']}, V = {self.best['V'] or 'none'}",
             '',
             f"{'rank':>4} {'Z':<24} {'V':<24} {'width':>7} "
             f"{'tau_E0 (se)':>17} {'delta_1 (se)':>17} "
             f"{'R_pool':>6} {'p_lin':>5} {'RV_t':>6} {'RV_d':>6} gates",
             rule]
        for r in shown:
            passed = ''.join(c for name, c in active if r[f'ok_{name}'])
            zl, vl = self._lab(r['Z'])[:24], self._lab(r['V'])[:24]
            if r['error']:
                s.append(f"{r['rank']:>4} {zl:<24} {vl:<24} "
                         f"error: {r['error'][:60]}")
                continue
            s.append(
                f"{r['rank']:>4} {zl:<24} {vl:<24} "
                f"{r['width']:7.4f} "
                f"{r['tau_E0']:8.4f} ({r['tau_E0_se']:.4f}) "
                f"{r['delta_1']:8.4f} ({r['delta_1_se']:.4f}) "
                f"{r['R_pool']:6.3f} {r['p_linearity']:5.3f} "
                f"{r['RV_tau_E0']:6.3f} {r['RV_delta_1']:6.3f} "
                f"{passed:<{len(codes)}}{'  *' if r['pass_all'] else ''}")
        if tot > len(shown):
            s.append(f"... {tot - len(shown)} more rows in .table")
        s.append("gates: " + ", ".join(f"{c} {legend[c]}" for _, c in active)
                 + "; * all passed")
        if verbose:
            s += ['', 'Columns', rule] + self._column_notes()
            s += ['', 'Gates (a metric that cannot be computed does not '
                  'fail; no finite estimate fails every gate)', rule]
            s += self._gate_notes(active)
        s.append('=' * 100)
        print('\n'.join(s))

    def _column_notes(self):
        ci = int(self.options.get('ci', .95) * 100)
        tg = ', '.join(self.target)
        notes = [
            ('rank', 'position in the ranking: all gates passed first, then '
                     'number of gates passed, then width'),
            ('Z', 'pre-exposure predictors of the combination (joined by '
                  '+ here; a list of names in the table)'),
            ('V', 'adjustment variables of the combination; none = '
                  'unconditional analysis ([""] in the table)'),
            ('width', f'{self.criterion} of the {ci}% CI widths of {tg}, '
                      'computed as 2 z se from the screening bootstrap SE '
                      '(the main criterion; smaller is better)'),
            ('tau_E0 (se)', 'first-exposure effect among the not pre-exposed, '
                            'with its bootstrap SE'),
            ('delta_1 (se)', 're-exposure premium among the pre-exposed, '
                             'with its bootstrap SE'),
            ('R_pool', 'pooled reliability of pi_hat: share of its spread '
                       'across Z levels that is not sampling noise'),
            ('p_lin', 'p-value of the global linearity (falsification) test '
                      'of the within-V line'),
            ('RV_t, RV_d', 'robustness values of tau_E0 and delta_1 (pooled '
                           'line): the smallest separability violation, in '
                           'outcome units, that brings the estimate to 0'),
            ('gates', 'codes of the active gates passed; * = all passed'),
        ]
        extra = [
            ('.table only', 'pi, ate, Delta_10, the population parameters '
                            'tau_E, delta, Delta and, for every parameter, '
                            '_se, _low, _high (interval of the screening '
                            'fit) and _width (2 z se); n_Z, '
                            'n_V; K, M (Z levels, V cells); nobs, nobs_pre '
                            '(units in used cells); trimmed (weight share '
                            'trimmed for lack of leverage); dropped (share '
                            'of experimental units in dropped cells); '
                            'rows_outside_I (V rows whose target interval is '
                            'disjoint from the bootstrap range of the bounds '
                            'intersection); RV_Delta_10; k_tau_E0, k_delta_1 '
                            '(RV / spread of the strongest V modifier); '
                            'ok_<gate>; n_pass; pass_all; error'),
        ]
        return [textwrap.fill(v, width=100, initial_indent=f"{k:<13} ",
                              subsequent_indent=' ' * 14)
                for k, v in notes + extra]

    def _gate_notes(self, active):
        g = self.gates
        text = dict(
            linearity=f"L: global linearity p-value >= {g['linearity_alpha']}",
            R_pool=f"R: pooled reliability of pi_hat >= {g['R_pool']} "
                   "(below it the intervals may undercover and widths are "
                   "not comparable)",
            trimmed=f"T: weight share trimmed for lack of leverage <= "
                    f"{g['max_trimmed']} (tau_E0 and delta_1)",
            support=f"S: share of experimental units in dropped cells <= "
                    f"{g['max_dropped']}",
            bounds="B: no retained V row whose tau_E0(v) or delta_1(v) "
                   "interval is disjoint from the bootstrap range of its "
                   "sharp-bounds intersection",
            sensitivity="V: the pooled robustness values of the targets "
                        "are > 0",
            benchmark=f"K: benchmark ratios k of the targets >= {g['min_k']}")
        return [textwrap.fill(text[name], width=100,
                              subsequent_indent='   ') for name, _ in active]
