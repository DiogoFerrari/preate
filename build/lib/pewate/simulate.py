'''
Synthetic data for the pre-exposure model
(.notes/01-notation-id-est-sensitivity.org).

Two samples are generated from one population:

- Experimental sample (exp): covariates X = (Z, V), random exposure E,
  outcome Y. Pre-exposure P is latent (not returned in `data['exp']`,
  but available in `oracle`).
- Pre-exposure sample (pre): covariates X = (Z, V) and pre-exposure P.
  No experiment, no outcome.

Data-generating process
-----------------------
Codes: every variable has ordered `levels`; internally each subject
holds the integer index k = 0, ..., K-1 of its level. A *linear
predictor spec* maps codes to a number:

    lp = intercept + sum_j coef_j[k_j]

where coef_j is either a list with one value per level of variable j
(saturated), or a scalar c meaning a linear trend in the centered,
scaled index: c * (k - (K-1)/2) / (K-1), which runs from -c/2 to c/2.

    pi(z, v)      = expit(lp_pi(z, v))          Pr(P = 1 | Z, V) (Transport)
    F(z, v)       = lp_baseline(z, v)           E[Y(0,0) | Z, V]
    tau_E0(v)     = lp_tau_E0(v)                E[Y(0,1) - Y(0,0) | P=0, v]
    tau_P(v)      = lp_tau_P(v)                 E[Y(1,0) - Y(0,0) | P=1, v]
    delta_1(v)    = lp_delta_1(v)               E[Y(1,1) - Y(1,0) | P=1, v]

    m(p, e; z, v) = F + (1-p) e tau_E0 + p tau_P + p e delta_1

    outcome='binary'     : Y(p,e) = 1{u_i < m(p,e)},  u_i ~ U(0,1)
                           (linear probability; m is clipped to [0,1])
    outcome='continuous' : Y(p,e) = m(p,e) + eps_i,   eps_i ~ N(0, sd)

Separability (conditional on V) holds by construction because the
effect specs only contain V variables. To violate it, add Z variables
to `tau_E0` and/or `delta_1` (see `separability_violation`).

Example
-------
>>> from pewate import simulate
>>> sim = simulate.data(n_exp=3000, n_pre=1500, seed=1)
>>> sim.data['exp']      # tidypolars4sci tibble: Y, E, Z..., V...
>>> sim.data['pre']      # tidypolars4sci tibble: P, Z..., V...
>>> sim.truth()          # population values of pi, tau_E0, delta_1, ...
>>> sim.cells            # cell-level (z, v) truths
>>> sim.oracle           # exp sample with P, pi and potential outcomes

Changing variables:

>>> Z = {'interest' : dict(levels=[1, 2, 3, 4, 5], format='int'),
...      'education': dict(levels=['no_hs', 'hs', 'college'], format='ordered'),
...      'news'     : dict(levels=['never', 'sometimes', 'daily'], format='factor')}
>>> V = {'partisanship': dict(levels=['democrat', 'independent', 'republican'])}
>>> sim = simulate.data(Z=Z, V=V,
...                     pi={'intercept': -.3, 'interest': 1.5, 'news': [0, .5, 1.2]},
...                     tau_E0={'intercept': .10, 'partisanship': [0, .05, -.05]},
...                     delta_1={'intercept': .02})
'''

import warnings
import itertools as it
from textwrap import dedent

import numpy as np
import polars as pl
from scipy.special import expit
import tidypolars4sci as tp


# ---------------------------------------------------------------------
# Default variable specifications
# ---------------------------------------------------------------------
FORMATS = ('int', 'float', 'str', 'factor', 'ordered')

DEFAULT_Z = {
    'interest' : dict(levels=[1, 2, 3, 4, 5], format='int',
                      label='Interest in politics (1-5)'),
    'education': dict(levels=['no_hs', 'hs', 'some_college',
                              'college', 'graduate'],
                      format='ordered', label='Education (5 levels)'),
}
DEFAULT_V = {
    'partisanship': dict(levels=['democrat', 'independent', 'republican'],
                         format='factor', label='Partisanship'),
    'ideology'    : dict(levels=['left', 'neutral', 'right'],
                         format='ordered', label='Ideology'),
}
DEFAULT_Y = dict(name='Y', levels=['disfavor', 'favor'], format='factor',
                 label='Policy opinion')
DEFAULT_E = dict(name='E', levels=['no', 'yes'], format='factor',
                 label='Exposure to party cue')
DEFAULT_P = dict(name='P', levels=['no', 'yes'], format='factor',
                 label='Knows party policy position (pre-exposure)')


class data():

    def __init__(self,
                 n_exp=2000, n_pre=1000,
                 Z=None, V=None, Y=None, E=None, P=None,
                 pi=None, baseline=None,
                 tau_E0=None, tau_P=None, delta_1=None,
                 outcome='binary', sd=1.0,
                 probs=None, probs_pre=None,
                 p_exposure=.5,
                 separability_violation=None,
                 seed=None):
        '''
        Simulate the experimental and pre-exposure samples.

        Input
        -----
        n_exp, n_pre  sample sizes of the experimental and the
                      pre-exposure samples.

        Z, V     dicts {name: spec} with the pre-exposure predictors (Z)
                 and adjustment variables (V). Each spec is a dict with
                 keys:
                   levels : list with the (ordered) levels
                   format : one of 'int', 'float', 'str', 'factor'
                            (unordered categorical), 'ordered'
                            (ordered categorical). Default 'factor'.
                            With 'int'/'float' and non-numeric levels,
                            the stored value is the level index.
                   label  : optional description
                 Defaults: DEFAULT_Z and DEFAULT_V.

        Y, E, P  specs (same keys as above plus optional 'name') for the
                 outcome, the exposure, and the pre-exposure indicator.
                 They are binary; levels[0] codes 0 and levels[1] codes 1.
                 Defaults: DEFAULT_Y, DEFAULT_E, DEFAULT_P.

        pi        linear predictor spec (logit scale) for
                  pi(z, v) = Pr(P = 1 | Z, V). Dict {'intercept': a,
                  var: coef, ...}; coef is a scalar (linear trend in the
                  centered level index) or a list with one value per
                  level. Variables not listed get 0. If None, random:
                  every Z gets a positive trend (relevance), every V a
                  trend in (-1, 1). May also be a callable f(codes) ->
                  probabilities, where codes is a dict {var: int array}.

        baseline  linear predictor spec for F(z, v) = E[Y(0,0) | z, v].
                  If None, random (probability scale for binary Y).

        tau_E0, tau_P, delta_1
                  linear predictor specs (over V variables) for the
                  exposure effect among the not pre-exposed, the
                  pre-exposure effect, and the re-exposure premium.
                  A scalar is a shortcut for {'intercept': scalar}.
                  If None, random.

        outcome   'binary' (linear probability model; Y(p,e) are
                  Bernoulli with mean m(p,e), coupled through a common
                  uniform) or 'continuous' (m(p,e) + N(0, sd)).

        probs     dict {var: list of level probabilities} for the
                  population distribution of X (variables are drawn
                  independently). Default: uniform over levels.
        probs_pre same, for the pre-exposure sample only, when its X
                  distribution should differ from the experiment's
                  (Transport still holds: pi(z, v) is common).

        p_exposure  Pr(E = 1) in the experiment. Default 1/2.

        separability_violation
                  dict {var_in_Z: coef} added to both tau_E0 and
                  delta_1 specs (or {'tau_E0': {...}, 'delta_1': {...}}
                  to target each). Makes the effects vary with Z within
                  V, violating Separability.

        seed      integer seed (numpy Generator).

        Output
        ------
        An object with:
          .data        {'pre': tibble, 'exp': tibble}
          .oracle      tibble with the exp sample plus P, pi, Y00, Y01,
                       Y10, Y11, tau_E, tau_P, tau_R, delta, tau
          .cells       tibble with cell-level (z, v) truths
          .parameters  dict with resolved specs and population truths
          .truth()     tidy tibble of the population/sample truths
        '''
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.outcome = outcome
        self.sd = sd
        self.n = {'exp': int(n_exp), 'pre': int(n_pre)}
        self.p_exposure = p_exposure

        # variables
        self.Z = self._resolve_vars(DEFAULT_Z if Z is None else Z)
        self.V = self._resolve_vars(DEFAULT_V if V is None else V)
        self.X = {**self.Z, **self.V}
        overlap = set(self.Z) & set(self.V)
        if overlap:
            raise ValueError(f"Variables in both Z and V: {overlap}")
        self.Y = self._resolve_binary(DEFAULT_Y, Y)
        self.E = self._resolve_binary(DEFAULT_E, E)
        self.P = self._resolve_binary(DEFAULT_P, P)

        # distributions of X
        self.probs = {'exp': self._resolve_probs(probs),
                      'pre': self._resolve_probs(probs_pre
                                                 if probs_pre is not None
                                                 else probs)}

        # linear predictor specs
        self.specs = self._resolve_specs(pi, baseline, tau_E0, tau_P,
                                         delta_1, separability_violation)
        self.pi_fun = pi if callable(pi) else None

        # data
        self.codes = {}
        self._generate()
        self.cells = self._cell_truth()
        self.parameters = self._population_truth()

    # -----------------------------------------------------------------
    # Specs
    # -----------------------------------------------------------------
    @staticmethod
    def _resolve_vars(spec):
        out = {}
        for name, s in spec.items():
            if isinstance(s, (list, tuple)):
                s = dict(levels=list(s))
            s = dict(s)
            if 'levels' not in s or len(s['levels']) < 2:
                raise ValueError(f"Variable {name!r} needs >= 2 levels")
            s.setdefault('format', 'factor')
            if s['format'] not in FORMATS:
                raise ValueError(f"{name!r}: format must be in {FORMATS}")
            s.setdefault('label', name)
            s['levels'] = list(s['levels'])
            s['K'] = len(s['levels'])
            out[name] = s
        return out

    @staticmethod
    def _resolve_binary(default, spec):
        s = dict(default)
        if spec is not None:
            s.update(spec)
        if len(s['levels']) != 2:
            raise ValueError(f"{s['name']} must have exactly 2 levels")
        s['K'] = 2
        return s

    def _resolve_probs(self, probs):
        out = {}
        probs = probs or {}
        for name, s in self.X.items():
            p = probs.get(name)
            if p is None:
                p = np.full(s['K'], 1 / s['K'])
            p = np.asarray(p, dtype=float)
            if len(p) != s['K']:
                raise ValueError(f"probs[{name!r}] must have {s['K']} values")
            out[name] = p / p.sum()
        return out

    @staticmethod
    def _trend(c, K):
        '''Per-level values of a linear trend with total range c.'''
        return c * (np.arange(K) - (K - 1) / 2) / (K - 1)

    def _resolve_lp(self, spec, allowed, random_fn):
        '''
        Resolve a linear predictor spec into
        {'intercept': float, var: np.array(K)} restricted to `allowed`.
        random_fn(name) -> scalar trend or list, used when spec is None.
        '''
        if spec is None:
            spec = {'intercept': random_fn('intercept')}
            for name in allowed:
                spec[name] = random_fn(name)
        elif np.isscalar(spec):
            spec = {'intercept': float(spec)}
        spec = dict(spec)
        out = {'intercept': float(spec.pop('intercept', 0.0))}
        for name, coef in spec.items():
            if name not in allowed:
                raise ValueError(f"{name!r} not among {list(allowed)}")
            K = self.X[name]['K']
            if np.isscalar(coef):
                out[name] = self._trend(float(coef), K)
            else:
                coef = np.asarray(coef, dtype=float)
                if len(coef) != K:
                    raise ValueError(f"{name!r}: need {K} values")
                out[name] = coef
        for name in allowed:
            out.setdefault(name, np.zeros(self.X[name]['K']))
        return out

    def _resolve_specs(self, pi, baseline, tau_E0, tau_P, delta_1,
                       violation):
        rng = self.rng
        binary = self.outcome == 'binary'
        allX = list(self.X)
        allV = list(self.V)

        # pi: Z must be relevant (positive trend), V free
        def rpi(name):
            if name == 'intercept':
                return rng.uniform(-.75, .75)
            if name in self.Z:
                return rng.uniform(1.0, 2.5)
            return rng.uniform(-1.0, 1.0)

        # baseline F(z, v)
        def rbase(name):
            if name == 'intercept':
                return rng.uniform(.40, .55) if binary else rng.uniform(-1, 1)
            return rng.uniform(-.10, .10) if binary else rng.uniform(-1, 1)

        # effects over V
        def reff(lo, hi, spread):
            def f(name):
                if name == 'intercept':
                    return rng.uniform(lo, hi)
                return rng.uniform(-spread, spread)
            return f

        scale = 1 if binary else 5
        specs = {
            'pi'      : None if callable(pi) else
                        self._resolve_lp(pi, allX, rpi),
            'baseline': self._resolve_lp(baseline, allX, rbase),
            'tau_E0'  : self._resolve_lp(tau_E0, allX,
                                         reff(.05*scale, .20*scale, .05*scale)),
            'tau_P'   : self._resolve_lp(tau_P, allX,
                                         reff(.00*scale, .15*scale, .05*scale)),
            'delta_1' : self._resolve_lp(delta_1, allX,
                                         reff(-.05*scale, .10*scale, .05*scale)),
        }
        # random effects only depend on V: zero any Z part unless the
        # user asked for Z terms explicitly
        for key, user in (('tau_E0', tau_E0), ('tau_P', tau_P),
                          ('delta_1', delta_1)):
            if user is None:
                for name in self.Z:
                    specs[key][name] = np.zeros(self.X[name]['K'])

        # separability violation: add Z terms to tau_E0 / delta_1
        if violation:
            if set(violation) <= {'tau_E0', 'delta_1'}:
                targets = violation
            else:
                targets = {'tau_E0': violation, 'delta_1': violation}
            for key, terms in targets.items():
                for name, coef in terms.items():
                    if name not in self.Z:
                        raise ValueError(
                            f"separability_violation: {name!r} not in Z")
                    K = self.X[name]['K']
                    add = (self._trend(float(coef), K) if np.isscalar(coef)
                           else np.asarray(coef, dtype=float))
                    specs[key][name] = specs[key][name] + add
        self.separable = not bool(violation) and all(
            np.allclose(specs[k][z], 0)
            for k in ('tau_E0', 'delta_1') for z in self.Z)
        return specs

    def _lp(self, key, codes):
        '''Evaluate linear predictor `key` at integer codes {var: array}.'''
        spec = self.specs[key]
        n = len(next(iter(codes.values())))
        lp = np.full(n, spec['intercept'], dtype=float)
        for name, coef in spec.items():
            if name == 'intercept':
                continue
            lp += coef[codes[name]]
        return lp

    def _pi(self, codes):
        if self.pi_fun is not None:
            return np.asarray(self.pi_fun(codes), dtype=float)
        return expit(self._lp('pi', codes))

    def _means(self, codes, warn=False):
        '''Cell means m(p, e) for the four potential outcomes.'''
        F = self._lp('baseline', codes)
        tE0 = self._lp('tau_E0', codes)
        tP = self._lp('tau_P', codes)
        d1 = self._lp('delta_1', codes)
        m = {'00': F, '01': F + tE0, '10': F + tP, '11': F + tP + d1}
        if self.outcome == 'binary':
            clipped = sum(int(((v < 0) | (v > 1)).sum()) for v in m.values())
            if clipped and warn:
                warnings.warn(f"{clipped} potential-outcome means outside "
                              "[0, 1] were clipped; reduce baseline/effects")
            m = {k: np.clip(v, 0, 1) for k, v in m.items()}
        return m

    # -----------------------------------------------------------------
    # Generation
    # -----------------------------------------------------------------
    def _draw_X(self, sample):
        n = self.n[sample]
        return {name: self.rng.choice(s['K'], size=n,
                                      p=self.probs[sample][name])
                for name, s in self.X.items()}

    def _generate(self):
        rng = self.rng
        # ---- pre-exposure sample
        codes = self._draw_X('pre')
        pi = self._pi(codes)
        P = (rng.uniform(size=self.n['pre']) < pi).astype(int)
        self.codes['pre'] = {**codes, 'P': P, 'pi': pi}

        # ---- experimental sample
        codes = self._draw_X('exp')
        n = self.n['exp']
        pi = self._pi(codes)
        P = (rng.uniform(size=n) < pi).astype(int)
        E = (rng.uniform(size=n) < self.p_exposure).astype(int)
        m = self._means(codes, warn=True)
        if self.outcome == 'binary':
            u = rng.uniform(size=n)
            po = {k: (u < v).astype(int) for k, v in m.items()}
        else:
            eps = rng.normal(0, self.sd, size=n)
            po = {k: v + eps for k, v in m.items()}
        Y = (po['00'] * (1 - P) * (1 - E) + po['10'] * P * (1 - E)
             + po['01'] * (1 - P) * E + po['11'] * P * E)
        self.codes['exp'] = {**codes, 'P': P, 'pi': pi, 'E': E, 'Y': Y,
                             **{f'Y{k}': v for k, v in po.items()}}

        # ---- tibbles
        self.data = {'pre': self._tibble_pre(), 'exp': self._tibble_exp()}
        self.oracle = self._tibble_oracle()

    # -----------------------------------------------------------------
    # Formatting
    # -----------------------------------------------------------------
    @staticmethod
    def _column(codes, spec):
        '''Polars Series for integer codes under the variable's format.'''
        levels = spec['levels']
        fmt = spec['format']
        codes = np.asarray(codes)
        if fmt in ('int', 'float'):
            numeric = all(isinstance(l, (int, float, np.number))
                          and not isinstance(l, bool) for l in levels)
            values = np.asarray(levels, dtype=float)[codes] if numeric \
                else codes.astype(float)
            dtype = pl.Int64 if fmt == 'int' else pl.Float64
            return pl.Series(values).cast(dtype)
        labels = [str(l) for l in levels]
        s = pl.Series([labels[k] for k in codes], dtype=pl.Utf8)
        if fmt == 'str':
            return s
        if fmt == 'factor':
            return s.cast(pl.Categorical)
        return s.cast(pl.Enum(labels))  # ordered

    def _X_columns(self, sample):
        return {name: self._column(self.codes[sample][name], s)
                for name, s in self.X.items()}

    def _tibble_pre(self):
        c = self.codes['pre']
        cols = {self.P['name']: self._column(c['P'], self.P)}
        cols.update(self._X_columns('pre'))
        return tp.tibble(pl.DataFrame(cols))

    def _tibble_exp(self):
        c = self.codes['exp']
        cols = {self.Y['name']: self._column(c['Y'], self.Y)
                if self.outcome == 'binary' else pl.Series(c['Y']),
                self.E['name']: self._column(c['E'], self.E)}
        cols.update(self._X_columns('exp'))
        return tp.tibble(pl.DataFrame(cols))

    def _tibble_oracle(self):
        c = self.codes['exp']
        cols = {'Y': pl.Series(c['Y']), 'E': pl.Series(c['E']),
                'P': pl.Series(c['P']), 'pi': pl.Series(c['pi'])}
        cols.update(self._X_columns('exp'))
        for k in ('00', '01', '10', '11'):
            cols[f'Y{k}'] = pl.Series(c[f'Y{k}'])
        cols['tau_E'] = pl.Series(c['Y01'] - c['Y00'])
        cols['tau_P'] = pl.Series(c['Y10'] - c['Y00'])
        cols['tau_R'] = pl.Series(c['Y11'] - c['Y00'])
        cols['delta'] = pl.Series(c['Y11'] - c['Y10'])
        cols['tau'] = pl.Series(np.where(c['P'] == 1, c['Y11'] - c['Y10'],
                                         c['Y01'] - c['Y00']))
        return tp.tibble(pl.DataFrame(cols))

    # -----------------------------------------------------------------
    # Truth
    # -----------------------------------------------------------------
    def _all_cells(self):
        names = list(self.X)
        grid = np.array(list(it.product(*[range(self.X[n]['K'])
                                          for n in names])))
        codes = {n: grid[:, j] for j, n in enumerate(names)}
        p = np.ones(len(grid))
        for n in names:
            p *= self.probs['exp'][n][codes[n]]
        return codes, p

    def _cell_truth(self):
        codes, p = self._all_cells()
        pi = self._pi(codes)
        m = self._means(codes)
        tE0 = m['01'] - m['00']
        tP = m['10'] - m['00']
        d1 = m['11'] - m['10']
        tau = (1 - pi) * tE0 + pi * d1
        cols = self._X_columns_from(codes)
        cols.update({'p': pl.Series(p), 'pi': pl.Series(pi),
                     'tau_E0': pl.Series(tE0), 'tau_P': pl.Series(tP),
                     'delta_1': pl.Series(d1), 'tau': pl.Series(tau),
                     'm00': pl.Series(m['00']), 'm01': pl.Series(m['01']),
                     'm10': pl.Series(m['10']), 'm11': pl.Series(m['11'])})
        return tp.tibble(pl.DataFrame(cols))

    def _X_columns_from(self, codes):
        return {name: self._column(codes[name], s)
                for name, s in self.X.items()}

    def _population_truth(self):
        '''
        Population parameters using the experimental X distribution:
        pi, tau_E0, delta_1, tau_P, ATE, and the per-v versions.
        '''
        codes, p = self._all_cells()
        pi = self._pi(codes)
        m = self._means(codes)
        tE0 = m['01'] - m['00']
        tP = m['10'] - m['00']
        d1 = m['11'] - m['10']

        # per v cell
        vnames = list(self.V)
        vkey = np.zeros(len(p), dtype=int)
        for n in vnames:
            vkey = vkey * self.X[n]['K'] + codes[n]
        per_v = {}
        for key in np.unique(vkey):
            idx = vkey == key
            pv = p[idx].sum()
            w = p[idx] / pv
            pibar = (w * pi[idx]).sum()
            tE0v = (w * (1 - pi[idx]) * tE0[idx]).sum() / (1 - pibar)
            d1v = (w * pi[idx] * d1[idx]).sum() / pibar
            tPv = (w * pi[idx] * tP[idx]).sum() / pibar
            lab = {n: self.X[n]['levels'][codes[n][idx][0]] for n in vnames}
            per_v[key] = dict(v=lab, p=pv, pi=pibar, tau_E0=tE0v,
                              delta_1=d1v, tau_P=tPv,
                              tau=(1 - pibar) * tE0v + pibar * d1v)

        pi_pop = (p * pi).sum()
        tau_E0 = sum(d['p'] * (1 - d['pi']) * d['tau_E0']
                     for d in per_v.values()) / (1 - pi_pop)
        delta_1 = sum(d['p'] * d['pi'] * d['delta_1']
                      for d in per_v.values()) / pi_pop
        tau_P = sum(d['p'] * d['pi'] * d['tau_P']
                    for d in per_v.values()) / pi_pop
        ate = (1 - pi_pop) * tau_E0 + pi_pop * delta_1
        # population parameters: the cell effects do not depend on P,
        # so tau_E = E[tau_E0(X)] and delta = E[delta_1(X)] under p(x)
        tau_E = (p * tE0).sum()
        delta = (p * d1).sum()
        return {
            'pi': pi_pop, 'tau_E0': tau_E0, 'delta_1': delta_1,
            'tau_P': tau_P, 'tau_R': tau_P + delta_1, 'ate': ate,
            'Delta_10': delta_1 - tau_E0,
            'tau_E': tau_E, 'delta': delta, 'Delta': delta - tau_E,
            'by_v': list(per_v.values()),
            'specs': self.specs, 'separable': self.separable,
            'outcome': self.outcome, 'sd': self.sd, 'n': self.n,
            'p_exposure': self.p_exposure, 'seed': self.seed,
        }

    def truth(self, level='population'):
        '''
        Tidy tibble with the true parameters.

        level  'population': implied by the DGP (experimental X
               distribution); 'sample': realized in the experimental
               sample (oracle averages).
        '''
        if level == 'population':
            t = self.parameters
            rows = {'pi': t['pi'], 'tau_E0': t['tau_E0'],
                    'delta_1': t['delta_1'], 'tau_P': t['tau_P'],
                    'tau_R': t['tau_R'], 'Delta_10': t['Delta_10'],
                    'ate': t['ate'], 'tau_E': t['tau_E'],
                    'delta': t['delta'], 'Delta': t['Delta']}
        elif level == 'sample':
            c = self.codes['exp']
            P = c['P'] == 1
            tE0 = (c['Y01'] - c['Y00'])[~P].mean()
            d1 = (c['Y11'] - c['Y10'])[P].mean()
            tP = (c['Y10'] - c['Y00'])[P].mean()
            tR = (c['Y11'] - c['Y00'])[P].mean()
            pi = P.mean()
            tau = np.where(P, c['Y11'] - c['Y10'], c['Y01'] - c['Y00'])
            tE = (c['Y01'] - c['Y00']).mean()
            d = (c['Y11'] - c['Y10']).mean()
            rows = {'pi': pi, 'tau_E0': tE0, 'delta_1': d1, 'tau_P': tP,
                    'tau_R': tR, 'Delta_10': d1 - tE0, 'ate': tau.mean(),
                    'tau_E': tE, 'delta': d, 'Delta': d - tE}
        else:
            raise ValueError("level must be 'population' or 'sample'")
        return tp.tibble(pl.DataFrame({'parameter': list(rows),
                                       'true': [float(v) for v in
                                                rows.values()]}))

    # -----------------------------------------------------------------
    # Basic methods
    # -----------------------------------------------------------------
    def __repr__(self):
        t = self.parameters
        fmt = lambda d: "; ".join(
            f"{k}={np.round(v, 3).tolist()}" for k, v in d.items())
        specs = "\n".join(f"        {k:9s}: {fmt(v)}" for k, v in
                          self.specs.items() if v is not None)
        s = f'''\
        ==============================================================
        Experimental sample (n = {self.n['exp']})
          Variables: {self.data['exp'].names}
        Pre-exposure sample (n = {self.n['pre']})
          Variables: {self.data['pre'].names}
        Z: {list(self.Z)}    V: {list(self.V)}
        Outcome: {self.outcome}    Separability holds: {self.separable}

        Linear predictor specs (per-level coefficients)
        -----------------------------------------------
{specs}

        Population truth
        ----------------
        pi      = {t['pi']:.4f}
        tau_E0  = {t['tau_E0']:.4f}
        delta_1 = {t['delta_1']:.4f}
        tau_P   = {t['tau_P']:.4f}
        ATE     = {t['ate']:.4f}
        =============================================================='''
        return dedent(s)
