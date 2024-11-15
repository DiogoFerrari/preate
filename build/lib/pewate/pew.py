import statsmodels.api as sm
from sklearn.model_selection import RepeatedKFold
from scipy.stats import percentileofscore
import numpy as np
import pandas as pd
from textwrap import dedent
import re
# 
from multiprocessing import Pool
from multiprocessing import cpu_count
import concurrent.futures
import itertools as it

def itt(outcome, exposure, preexposure, covars,
                 estimator = 'two-step',
                 out_model = 'gaussian',
                 pew_model = 'logit', 
                 # 
                 data = None,
                 data_pew = None,
                 ## 
                 peps_model = 'logit',
                 peps_status_cutoff = [.5, .5],
                 ## 
                 alpha = None,
                 alpha_model = 'CV',
                 alpha_rep = 100, alpha_kfold = 3,
                 alpha_seed = 1,
                 ## 
                 boot = 600,
                 # boot_ci = 'Percentile',
                 boot_ci_level = .95,
                 # 
                 ncores=None, NAs='omit', *args, **kws
                 ):
    '''
    Input
    -----
    outcome : str
    Name of the outcome variable

    exposure : str
        Name of the variable capturing exposure. 

    preexposure : str
        Name of the variable capturing pre0exposure. 

    covars : list of str
        List with the names of the covariates

    estimator : str. Default "two-step".
        This indicates the estimator to use. Available options:
        "two-step" or "four-step". 

    out_model : str
        Name of the family of the distribution to model for the
        outcome variable. Options:
        - gaussian: continuous outcome
        - logit: binary outcome
        Note: For the PEPS estimator, only the gaussian model is
        available as outcome model

    pew_model : str
        Name of the family of the distribution to estimate the
        pre-exposure probabilities (or pre-exposure "weights")
        using data_pew
        Options:
        - gaussian: continuous outcome
        - logit: binary outcome
        This is used only when estimator is 'two-step'

    data : data frame
        Data with the outcome and exposure infromation. It must
        contains all variables used in 'covars'

    data_pew : data frame
        Data with the pre-exposure information. It must contains
        all variables used in 'covars'. If 'None', the
        function uses 'data' and the variables 'preexposure'
        should be in the data.

    ncores : int
        Number of cores to use

    NAs : str
        How to handle NA values. Currently, only 'omit' is
        available


    Parameters used only for the PEPS (four-step) estimator:
    --------------------------------------------------------
    peps_model : str
        Name of the family of the distribution to estimate the
        pre-exposure probabilities (or pre-exposure "weights")
        using data_pew
        This is used only when estimator is 'four-step'
        Options:
        - logit: binary outcome

    peps_status_cutoff : list
        The list should have two numbers from 0 to 1 each. They
        represent the cutoffs to classify people as pre-exposure
        or not. The first number is the upper bound cutoff to
        classify subjects as not pre-exposed. The second number
        is the lower bound cutoff to classify subjects as
        pre-exposed. For instance, if
           peps_status_cutoff = [.3, .6]
        All subjects with pre-exposure predicted probability
        less or equal to 0.3 will be classified as not
        pre-exposed, and all subjects with pre-exposure predicted
        probability higher than .7 will be classified as
        pre-exposed.


    alpha : dict. Default None
        This is the parameter capturing the misclassification
        probabilities:
        - alpha0: False positive probability
        - alpha1: False negative probability
        If none, these probabilities are estimated based on
        alpha_model.
        If a dictionary is provided, it must be:
        {"alpha0": <float>, 'alpha1': <float>}
        The values must be between 0 (inclusive) and 1 (exclusive).

    alphs_model: str
        Model to estimate misclassification rates.
        Currently, only cross-validation ('CV') is available.

    alpha_rep : int
        Number of replications for the cross-validation
        estimation of alpha0 and alpha1

    self.alpha_kfold: int
        Size of the k-fold selection for the training and
        testing set for the cross-validation to estimate
        alpha0 and alpha1. It is equivalent to the parameter 
        n_splits of the KFold method of the module
        sklearn.model_selection  

    alpha_seed : int or None
        Set the seed for the cross-validation estimation of
        alpha0 and alpha1. If None, uses a random seed.

    boot : int
        number of iteractions for bootstrap to compute the
        confidence intervals for the PEPS parameters.
        See details.

    boot_ci_level : float
        A number between 0 and 1 to use for the CI bootstrap
        confidence interval

    Output
    ------
    A pewate object.


    Details 
    -------
    The "two-step" estimator uses the pre-exposure predicted 
    probability (PP) directly into the second stage estimation,
    which is the outcome variable model.
    For ITT, standard errors are adjusted for the prediction step.
    For CATE (ITT among compliers), standard errors are further
    adjusted to account for compliance estimation. See Ferrari (2024)
    and Murphy and Topel (1985) for details

    The "four-step" estimator uses the pre-exposure predicted
    status (PEPS). PEPS uses pre-exposure predicted 
    probability (stage one) to first classify (stage two) subjects
    into pre-exposed or not pre-exposed (pre-exposed=1;
    not pre-exposed=0) based on their predicted probability of
    pre-exposure. The cutoff for classification uses the parameter
    peps_status_cutoff.
    The PEPS is used in the outcome variable model (stage-three). 
    Then, the estimators are corrected for misclassification bias.
    See Ferrair (2024) for details.
    Standard erros are obtained using Bootstrap methods. It uses
    percentile or Bias-corrected and accelarated
    (BCa) confidence intervals (Davison, 1997; Efron, 1987).
    Bootstrap p-values are based on the methods proposed in
    Efron and Tibshirani (1993).

    References

    - Davison, A. C.; Hinkley, D. V. (1997). Bootstrap methods and
         their application. Cambridge Series in Statistical and
         Probabilistic Mathematics. Cambridge University Press.
         ISBN 0-521-57391-2. software.
    - Efron, B. (1987). Better Bootstrap Confidence Intervals.
         Journal of the American Statistical Association, 82(397),
         171–185.
    - Efron, B.; Tibshirani, R. (1993). An Introduction to the
          Bootstrap. Boca Raton, FL: Chapman & Hall/CRC.
          ISBN 0-412-04231-2. software Archived 2012-07-12
    - Ferrari, D. (2024) Estimating Causal Effects Under
          Uncontrolled Treatment Pre-exposure.
    - Murphy, K. M., & Topel, R. H. (2002). Estimation and Inference
          in Two-Step Econometric Models. Journal of Business &
          Economic Statistics, 20(1), 88–97. Http://Dx.Doi.Org/10.119

    '''
    parameters = locals().copy()
    if estimator=='two-step':
        res = ts(**parameters)
    if estimator=='four-step':
        res = peps(**parameters)
    return res
        
class peps():
    
    def __init__(self,
                 outcome, exposure, preexposure, covars,
                 estimator = 'two-step',
                 out_model = 'gaussian',
                 pew_model = 'logit', 
                 # 
                 data = None,
                 data_pew = None,
                 ## 
                 peps_model = 'logit',
                 peps_status_cutoff = [.5, .5],
                 ## 
                 alpha = None,
                 alpha_model = 'CV',
                 alpha_rep = 100, alpha_kfold = 3,
                 alpha_seed = 1,
                 ## 
                 boot = 600,
                 # boot_ci = 'Percentile',
                 boot_ci_level = .95,
                 # 
                 ncores=None, NAs='omit', *args, **kws):
        '''
        See documentation for itt().
        '''
        family=out_model 
        # objects
        self.outcome = outcome
        self.exposure = exposure
        self.preexposure = preexposure
        self.reexposure = f"{exposure}:{preexposure}"
        self.__term_labels__ = {self.outcome    : 'outcome',
                                self.exposure   : 'AIE',
                                self.preexposure: 'AIPE',
                                self.reexposure : 'gamma'
                                # AIRE = gamma + AIE + AIPE
                                }
        self.covars = covars.copy()
        self.data = data.copy()
        if isinstance(data_pew, pd.DataFrame):
            self.data_pew = data_pew.copy()
        else:
            self.data_pew = None
        self.family = family
        # 
        self.boot = boot
        # self.boot_ci = boot_ci
        self.boot_ci_level = boot_ci_level
        # 
        self.peps_model = peps_model
        self.pew_model = pew_model
        self.peps_status_cutoff = peps_status_cutoff
        # 
        self.ncores = self.__get_cores__(ncores)
        self.boot_ci_level=boot_ci_level
        self.estimator = estimator
        # 
        self.__preexposure_info__()
        self.__input_check__(alpha, alpha_model, alpha_rep,
                             alpha_kfold, alpha_seed)
        self.__create_formulas__()
        # estimator labels
        self.__label_estimator_ate__     = 'ATE'
        self.__label_estimator_peps__    = 'PEPS-ATE'
        self.__label_estimator_peps_bc__ = 'PEPS-ATE (BC)'
        self.__label_estimator_pew__     = 'PEW-ATE'
        self.__label_estimator_pew_bc__  = 'PEW-ATE (BC)'
        self.__label_estimator_aie__     = 'AIE'
        self.__label_estimator_aire__    = 'AIRE'
        self.__label_estimator_aipe__    = 'AIPE'
        # 
        self.alpha_model = alpha_model
        self.alpha_rep   = alpha_rep
        self.alpha_kfold = alpha_kfold
        self.alpha_seed  = alpha_seed
        self.alpha       = self.__alpha__(alpha) 
        # estimate
        # --------
        self.__est_ate__ = self.__ate__(self.data)
        self.__est_peps__ = self.__peps_ate__(self.data)
        alpha = {'alpha0' : self.alpha['alpha0'].mean(),
                 "alpha1" : self.alpha['alpha1'].mean()}
        self.__est_peps_bc__ = self.__peps_ate_bc__(data = data,
                                                    peps = self.__est_peps__,
                                                    alpha = alpha)
        if estimator in ['PEW', 'both'] and\
           not self.__preexposure_provided__:
            self.__est_pew__ = self.__pew_ate__(
                data = self.data,
                pDX  = self.__est_peps__['pDX'],
                pe_status = self.__est_peps__['pe_status'])
            self.__est_pew_bc__ = self.__pew_ate_bc__(
                data = self.data,
                pDX  = self.__est_peps__['pDX'],
                pe_status = self.__est_peps__['pe_status'],
                alpha = alpha)
        # CI 
        # --
        self.__bootstrap__()
        # collect
        # -------
        self.__tidy__()

    # ATE
    # ---
    def __ate__(self, data):

        if self.family == 'gaussian':
            ols = sm.OLS.from_formula
            fit= ols(self.formula_naive, data=data).fit()

        res = {
            "fit"       : fit,
            'parameter' : {self.exposure   :"AIE"},
            'estimator' : self.__label_estimator_ate__,
            "estimate"  : fit.params,
            "se"        : fit.bse,
            'low'       : fit.conf_int(alpha=0.05)[0],
            "high"      : fit.conf_int(alpha=0.05)[1],
            'pvalue'    : fit.pvalues,
        }
            
        return res

    # PEPS 
    # ----
    def __peps_ate__(self, data):
        pDX = self.__peps__(data)
        pe_status = self.__peps_status__(pDX)
        fit = self.__peps_output__(data, pe_status)

        res = {
            "fit"       : fit,
            'parameter' : {self.exposure   :"AIE",
                           self.preexposure:"AIPE",
                           self.reexposure :"gamma"},
            'estimator' : self.__label_estimator_peps__,
            "estimate"  : fit.params,
            "se"        : fit.bse,
            'low'       : fit.conf_int(alpha=0.05)[0],
            "high"      : fit.conf_int(alpha=0.05)[1],
            'pvalue'    : fit.pvalues,
            # 
            'pDX'       : np.array(pDX),
            'pe_status' : np.array(pe_status),
        }

        return res

    def __peps__(self, data):
        if self.__preexposure_provided__:
            pDX = data[self.preexposure]

        elif callable(self.peps_model):
            pDX = self.__peps_user__(data)

        elif self.peps_model=='logit':
            pDX = self.__peps_logit__(data)

        else:
            print(f"\nNote: Function {self.pew_model} "+
                  "not found.! Using logit to compute PEPS.\n")
            pDX = self.__peps_logit__(data)

        return pDX

    def __peps_user__(self, data):
        return self.peps_model(self.preexposure, self.covars,
                               data, self.data_pew)

    def __peps_logit__(self, data):
        glm = sm.Logit.from_formula
        self.peps_model_fit = glm(self.formula_peps,
                                  data=self.data_pew).fit(
                                  disp=0, method='bfgs')
        pDX = self.peps_model_fit.predict(data)
        return pDX

    def __peps_status__(self, pDX):
        # pre-exposure status indicator (1=pre-treated, 0=not)
        low  = self.peps_status_cutoff[0] 
        high = self.peps_status_cutoff[1] 
        pe_status = np.array([np.nan]*len(pDX))
        pe_status[pDX <= low] = 0
        pe_status[pDX > high] = 1
        return pe_status

    def __peps_output__(self, data, pe_status):
        data[self.preexposure] = pe_status

        if self.family=='gaussian':
            ols = sm.OLS.from_formula
            fit = ols(self.formula_peps_ate, data=data).fit()

        return fit
        
    # PEPS bias corrected 
    # -------------------
    def __peps_ate_bc__(self, data, peps, alpha):
        # tau and alpha dict
        tauEm = float(peps["estimate"][self.exposure])
        tauPm = float(peps["estimate"][self.preexposure])
        tauRm = float(peps["estimate"][self.reexposure])

        # pi1m = peps["pe_status"].mean()
        pi1m = peps["pDX"].mean()
        pi2  = data[self.exposure].mean()

        alpha0 = alpha['alpha0']
        alpha1 = alpha['alpha1']

        res = self.__peps_ate_bc_compute__(
            tauEm  = tauEm,
            tauPm  = tauPm,
            tauRm  = tauRm,
            pi2    = pi2,
            pi1m   = pi1m,
            alpha0 = alpha0,
            alpha1 = alpha1)
        return res

    def __peps_ate_bc_compute__(self, tauEm, tauPm, tauRm, pi2, pi1m, alpha0, alpha1):
        sigma2P = self.data[self.preexposure].values.var()
        sigma2E = self.data[self.exposure].values.var()

        W     = self.__W__()

        eta   = self.__eta__(pi1m=pi1m, alpha0=alpha0, alpha1=alpha1)
        nu    = self.__nu__(pi1m=pi1m, alpha0=alpha0, alpha1=alpha1)
        rhoPX = self.__rhoPX__()
        Phi   = self.__Phi__(alpha0=alpha0, alpha1=alpha1)
        Psi   = self.__Psi__(nu=nu, eta=eta, pi1m=pi1m)
        phi   = self.__phi__(pi2=pi2, pi1m=pi1m, nu=nu, Psi=Psi)
        rhoP  = self.__rhoP__(pi2=pi2, sigma2P=sigma2P, eta=eta, nu=nu,
                              Phi=Phi, rhoPX=rhoPX)
        rhoR  = self.__rhoR__(pi2=pi2, sigma2P=sigma2P, sigma2E=sigma2E,
                              eta=eta, nu=nu, Phi=Phi, rhoPX=rhoPX,
                              phi=phi, Psi=Psi)

        a = float(np.dot(W[0], rhoP))
        b = float(np.dot(W[0], rhoR))

        c = float(np.dot(W[1], rhoP))
        d = float(np.dot(W[1], rhoR))

        e = float(np.dot(W[2], rhoP))
        f = float(np.dot(W[2], rhoR))

        # bias corrected estimates
        # ------------------------
        tauRc = ( 1/((1 - f) * (1 - c) - e * d) ) * ((1 - c) * tauRm + e * tauPm )
        tauPc = (1/(1-c)) * tauPm + (d/(1-c)) * tauRc
        tauEc = tauEm + a*tauPc + b*tauRc

        tauc = {
            'fit'       : None,
            'parameter' : {'tauEc' :"AIE",
                           'tauPc' :"AIPE",
                           'tauRc' :"gamma"},
            'estimator' : self.__label_estimator_peps_bc__,
            'estimate' : {
                "tauEm"  : tauEm,
                "tauPm"  : tauPm,
                "tauRm"  : tauRm,
                "tauEc"  : tauEc,
                "tauPc"  : tauPc,
                "tauRc"  : tauRc,
            },
            'se'     : np.nan,
            'low'    : np.nan,
            'high'   : np.nan,
            'pvalue' : np.nan,
            "pi2"    : pi2,
            "pi1m"   : pi1m,
            "alpha0" : alpha0,
            "alpha1" : alpha1,
        }
        return tauc

    def __rhoP__(self, pi2, sigma2P, eta, nu, Phi, rhoPX):
        rho1 = 0
        rho2 = float( (eta + nu) * sigma2P )
        rho3 = float( pi2 * (eta + nu) * sigma2P )
        rho4 = float(Phi) * rhoPX

        rho4 = rho4.tolist()
        
        rhoP = np.array([rho1, rho2, rho3] + rho4)

        return rhoP

    def __rhoR__(self, pi2, sigma2P, sigma2E, eta, nu, Phi, rhoPX, phi, Psi):
        rho1 = float( Psi * sigma2E )
        rho2 = float( pi2 * (eta + nu) * sigma2P )
        rho3 = float( phi )
        rho4 = float(pi2 * Phi) * rhoPX

        rho4 = rho4.tolist()
        
        rhoR = np.array([rho1, rho2, rho3] + rho4)

        return rhoR

    def __W__(self):
        Omega = (
            self
            .data
            .assign(reexposure = lambda col:
                    col[self.exposure]*col[self.preexposure])
            .filter([self.exposure, self.preexposure, 'reexposure']+
                    self.covars)
            .cov()
            .reset_index(drop=True)
        )
        W = np.linalg.inv(Omega)
        return W

    def __eta__(self, alpha0, alpha1, pi1m):
        eta = (alpha1 * (pi1m - alpha0)) / \
            ((1 - pi1m) * (1 - alpha0 - alpha1))
        return eta

    def __nu__(self, alpha0, alpha1, pi1m):
        nu = (alpha0 * (1 - alpha1 - pi1m)) / \
            (pi1m * (1 - alpha0 - alpha1))
        return nu

    def __rhoPX__(self):
        rhoPX = (
            self
            .data
            .filter([self.preexposure]+ self.covars)
            .cov()
        )
        return np.array(rhoPX[self.preexposure])[1:]

    def __Phi__(self, alpha0, alpha1):
        Phi = - ((alpha0 + alpha1) / (1 - alpha0 - alpha1))
        return Phi

    def __Psi__(self, nu, eta, pi1m):
        Psi = nu * pi1m - eta * (1 - pi1m)
        return Psi

    def __phi__(self, pi2, pi1m, nu, Psi):
        phi = pi2 * pi1m * (nu - pi2 * Psi)
        return phi

    # PEW 
    # ---
    def __pew_ate__(self, data, pDX, pe_status):
        treated = (data[self.exposure]==1).astype(int)
        control = (data[self.exposure]==0).astype(int)

        pDyX1 = self.__pew_phat_dispatcher__(data, treated=True, pe_status=pe_status)
        pDyX0 = self.__pew_phat_dispatcher__(data, treated=False, pe_status=pe_status)
        pDX   = np.array(pDX)

        # weights
        wi_aire = \
            treated * ((1-pDyX1)/(1-pDX)) +\
            control * ((1-pDyX0)/(1-pDX))
        wi_aie  = \
            treated *   (pDyX1  / pDX) +\
            control * ((1-pDyX0)/(1-pDX))
        wi_aipe = wi_aire

        fit = self.__pew_ate_dispatcher__(data, pe_status,
                                          wi_aie, wi_aipe, wi_aire)
        res = self.__pew_ate_collect__(aie=fit['aie'],
                                       aipe=fit['aipe'],
                                       aire=fit['aire'],
                                       wi_aie=wi_aie,
                                       wi_aipe=wi_aipe,
                                       wi_aire=wi_aire,
                                       pDyX1=pDyX1, pDyX0=pDyX0,
                                       pDX=pDX,
                                       estimator=self.__label_estimator_pew__,
                                       alpha0=np.nan,
                                       alpha1=np.nan
                                       )
        return res

    def __pew_ate_bc__(self, data, pDX, pe_status, alpha):
        treated = (data[self.exposure]==1).astype(int)
        control = (data[self.exposure]==0).astype(int)

        alpha0 = alpha['alpha0']
        alpha1 = alpha['alpha1']

        phat = self.__pew_phat_dispatcher__(data, pe_status=pe_status)

        pDyX1 = self.__pew_pD1yXD2__(data, phat, d1=1, pe_status=pe_status,
                                     alpha0=alpha0, alpha1=alpha1)
        pDyX0 = self.__pew_pD1yXD2__(data, phat, d1=0, pe_status=pe_status,
                                     alpha0=alpha0, alpha1=alpha1)
        pDX   = np.array(pDX)

        w0 = np.array(pDyX0/(1 - pDX))
        w1 = np.array(pDyX1/(pDX))

        # weights
        wi_aie  = w0
        wi_aire = treated * w1 + control * w0
        wi_aipe = treated * 0  + control * (w1 - w0)

        fit = self.__pew_ate_dispatcher__(data, pe_status,
                                          wi_aie, wi_aipe, wi_aire)

        res = self.__pew_ate_collect__(aie=fit['aie'],
                                       aipe=fit['aipe'],
                                       aire=fit['aire'],
                                       wi_aie=wi_aie,
                                       wi_aipe=wi_aipe,
                                       wi_aire=wi_aire,
                                       pDyX1=pDyX1,
                                       pDyX0=pDyX0,
                                       pDX=pDX,
                                       estimator=self.__label_estimator_pew_bc__,
                                       alpha0=alpha0,
                                       alpha1=alpha1
                                       )
        return res

    def __pew_pD1yXD2__(self, data, phat, d1, pe_status, alpha0, alpha1):
        pi1m = pe_status.mean()
        
        eta = self.__eta__(alpha0=alpha0, alpha1=alpha1, pi1m=pi1m)
        nu  = self.__nu__(alpha0=alpha0, alpha1=alpha1, pi1m=pi1m)

        a_star = (1 - nu)*pi1m + (1 - eta)*(1 - pi1m)

        if d1==1:
            p = (1-phat) * eta * (1 - pi1m) + phat * a_star
        else:
            p = (1-phat) * a_star + (phat * nu * pi1m)
        return np.array(p)

    def __pew_phat_dispatcher__(self, data, treated=None, pe_status=None):
        # user provided predictive model
        if callable(self.pew_model):
            pDXy = self.__pew_phat_user__(data, treated, pe_status)

        # package provided models
        elif self.pew_model=='logit':
            pDXy = self.__pew_phat_logit__(data, treated, pe_status)

        # neither
        else:
            print(f"\nNote: Function {self.pew_model} not found.! Using default.\n")
            pDXy = self.__pew_phat_logit__(data, treated, pe_status)

        return np.array(pDXy)

    def __pew_phat_user__(self, data, treated, pe_status):
        return self.pew_model(self.outcome, self.preexposure, self.covars,
                              data, treated, pe_status)

    def __pew_phat_logit__(self, data, treated, pe_status):
        glm = sm.Logit.from_formula
        data[self.preexposure] = pe_status

        covars = " + ".join(self.covars)
        formula = (f"{self.preexposure} ~ {covars} + " +
                   f"{self.outcome} + {self.exposure}")
        fit = glm(formula, data=data).fit(disp=0, method='bfgs')
        phat = np.array(fit.predict().tolist())
        return phat

    def __pew_ate_dispatcher__(self, data, pe_status,
                               wi_aie, wi_aipe, wi_aire):
        if self.family == 'gaussian':
            res = self.__pew_ate_gaussian__(data, pe_status,
                                            wi_aie, wi_aipe, wi_aire)
        return res

    def __pew_ate_gaussian__(self, data, pe_status,
                             wi_aie, wi_aipe, wi_aire):
        wls = sm.WLS.from_formula
        ols = sm.OLS.from_formula
        
        data[self.preexposure] = pe_status

        # estimate
        # --------
        data['yw_aie']  = np.array(data[self.outcome].values * wi_aie)
        data['yw_aipe'] = np.array(data[self.outcome].values * wi_aipe)
        data['yw_aire'] = np.array(data[self.outcome].values * wi_aire)

        fit_aie  = ols(self.formula_pew_aie , data=data).fit()
        fit_aipe = ols(self.formula_pew_aipe, data=data).fit()
        fit_aire = ols(self.formula_pew_aire, data=data).fit()

        return {'aie':fit_aie, 'aire':fit_aire, 'aipe':fit_aipe}

    def __pew_ate_collect__(self, aie, aipe, aire,
                            wi_aie, wi_aipe, wi_aire,
                            pDyX1, pDyX0, pDX, estimator,
                            alpha0, alpha1):
        # collect
        params = pd.Series([
            aie. params[self.exposure],
            aipe.params['Intercept'],
            aire.params[self.exposure]],
                           index=[self.__label_estimator_aie__,
                                  self.__label_estimator_aipe__,
                                  self.__label_estimator_aire__])
        se = pd.Series([
            aie. bse[self.exposure],
            aipe.bse['Intercept'],
            aire.bse[self.exposure]],
                       index=[self.__label_estimator_aie__,
                              self.__label_estimator_aipe__,
                              self.__label_estimator_aire__])
        pvalue = pd.Series([
            aie. pvalues[self.exposure],
            aipe.pvalues['Intercept'],
            aire.pvalues[self.exposure]],
                       index=[self.__label_estimator_aie__,
                              self.__label_estimator_aipe__,
                              self.__label_estimator_aire__])
        low = pd.Series([
            aie. conf_int(alpha=0.05).loc[self.exposure, 0],
            aipe.conf_int(alpha=0.05).loc['Intercept', 0],
            aire.conf_int(alpha=0.05).loc[self.exposure, 0]],
                        index=[self.__label_estimator_aie__,
                               self.__label_estimator_aipe__,
                               self.__label_estimator_aire__])
        high = pd.Series([
            aie. conf_int(alpha=0.05).loc[self.exposure, 1],
            aipe.conf_int(alpha=0.05).loc['Intercept', 1],
            aire.conf_int(alpha=0.05).loc[self.exposure, 1]],
                         index=[self.__label_estimator_aie__,
                                self.__label_estimator_aipe__,
                                self.__label_estimator_aire__])

        res = {
            'fit'    : {'aie': aie,
                        'aipe':aipe,
                        'aire':aire},
            'parameter' : {self.__label_estimator_aie__  : self.__label_estimator_aie__,
                           self.__label_estimator_aipe__ : self.__label_estimator_aipe__,
                           self.__label_estimator_aire__ : self.__label_estimator_aire__},
            'estimator' : estimator,
            "estimate" : params,
            "se"     : se,
            'low'    : low,
            "high"   : high,
            'pvalue' : pvalue,
            #
            'wi_aie'  : wi_aie,
            'wi_aipe' : wi_aipe,
            'wi_aire' : wi_aire,
            "pDyX1"   : pDyX1, 
            "pDyX0"   : pDyX0,
            "pDX"     : pDX,
            'alpha0'  : alpha0,
            'alpha1'  : alpha1,
        }
        return res
        
    # alpha
    # -----
    def __alpha__(self, alpha=None):
        if not alpha:
            alpha = self.__alpha_estimate__()
        else:
            # alpha0 and alpha1, if provided, must contain float values.
            # Change it to array to match format of estimated alpha
            # to make all function computation standard
            alpha = {'alpha0' : np.array([alpha['alpha0']]),
                     'alpha1' : np.array([alpha['alpha1']])}
        return alpha

    def __alpha_estimate__(self):
        if self.alpha_model=='CV':
            alpha = self.__alpha_cv__()

        if self.alpha_model=='likekihood':
            print("Likelihood estimation of alpha not implemented."+
                  'Using cross-validation.')
            alpha = self.__alpha_cv__()

        return alpha
        
    def __alpha_cv__(self):
        kf = RepeatedKFold(n_splits=self.alpha_kfold,
                           n_repeats=self.alpha_rep,
                           random_state=self.alpha_seed)
        with Pool(self.ncores) as pool:
            alpha_est = pool.map(self.__alpha_cv_estimate_wrapper__,
                                 kf.split(self.data_pew))
        
        alpha = {'alpha0': np.array([a['alpha0'] for a in alpha_est]),
                 'alpha1': np.array([a['alpha1'] for a in alpha_est])}

        return alpha

    def __alpha_cv_estimate_wrapper__(self, data_idx):
        return self.__alpha_cv_estimate__(*data_idx)

    def __alpha_cv_estimate__(self, train_idx, test_idx):
        glm = sm.Logit.from_formula
        covars = " + ".join(self.covars)
        formula = f"{self.preexposure} ~ {covars}"

        est = glm(formula, data=self.data_pew.iloc[train_idx]) \
            .fit(disp=0, method='bfgs')
        pred = est.predict(self.data_pew.iloc[test_idx])

        d1    = self.data_pew.iloc[test_idx][self.preexposure].values
        d1hat = (pred > 0.5).astype(int).values

        # cross-validation estimate the joint distribution
        alpha0 = np.mean(d1hat[d1==0] == 1)
        alpha1 = np.mean(d1hat[d1==1] == 0)

        return {"alpha0":alpha0, "alpha1":alpha1 }

    # bootstrap 
    # ---------
    def __bootstrap__(self):
        idx = self.data.index
        resamples = [np.random.choice(a=idx, size=len(idx), replace=True)
                     for _ in range(self.boot)]
        with Pool(self.ncores) as pool:
            stat_boot = pool.map(self.__bootstrap_run__, resamples)
        
        #
        self.__bootstrap_ci__(stat_boot)
    
    def __bootstrap_run__(self, idx):
        df = self.data.iloc[idx].copy()
        alpha = {'alpha0' : self.alpha['alpha0'].mean(),
                 "alpha1" : self.alpha['alpha1'].mean()}
        est_peps = self.__peps_ate__(df)
        est_peps_bc = self.__peps_ate_bc__(data=df, peps=est_peps,
                                           alpha=alpha)
        res = {'peps'   : est_peps['estimate'],
               'peps_bc': est_peps_bc['estimate']}

        return res

    def __bootstrap_ci__(self, stat_boot):
        ci = np.percentile
        alpha = 1-self.boot_ci_level

        peps, peps_bc = [],[]
        for est in stat_boot :
            peps += [est['peps']]
            peps_bc += [est['peps_bc']]

        self.__est_peps__['boot'] = peps
        self.__est_peps__['boot_se'] = (pd.DataFrame(peps).apply(lambda col: col.std(axis=0)))
        mu = self.__est_peps__['estimate']
        se = self.__est_peps__['boot_se']
        self.__est_peps__['boot_low']  = mu - 1.96*se
        self.__est_peps__['boot_high'] = mu + 1.96*se
        # first version
        # -------------
        # self.__est_peps__['boot_low'] = (pd.DataFrame(peps).apply(
        #     lambda col: ci(col, q=100*(alpha/2), axis=0)))
        # self.__est_peps__['boot_high'] = (pd.DataFrame(peps).apply(
        #     lambda col: ci(col, q=100*(1-alpha/2), axis=0)))

        self.__est_peps_bc__['boot'] = peps_bc
        self.__est_peps_bc__['boot_se'] = (pd.DataFrame(peps_bc).apply(lambda col: col.std(axis=0)))
        # ci
        mu = pd.Series(self.__est_peps_bc__['estimate'])
        se = pd.Series(self.__est_peps_bc__['boot_se'])
        self.__est_peps_bc__['boot_low']  = mu - 1.96*se
        self.__est_peps_bc__['boot_high'] = mu + 1.96*se
        # first version
        # -------------
        # self.__est_peps_bc__['boot_low'] = (pd.DataFrame(peps_bc).apply(
        #     lambda col: ci(col, q=100*(alpha/2), axis=0)))
        # self.__est_peps_bc__['boot_high'] = (pd.DataFrame(peps_bc).apply(
        #     lambda col: ci(col, q=100*(1-alpha/2), axis=0)))

    # Ancillary functions 
    # -------------------
    def __create_formulas__(self):
        '''
        Create regression formulas

        Output
	------
           A string with the regression formula
        ''' 

        covars = " + ".join(self.covars)

        covars = " + ".join(self.covars) 
        self.formula_naive = f"{self.outcome} ~ {self.exposure} + {covars}"
        self.formula_peps  = f"{self.preexposure} ~ {covars}"
        self.formula_peps_ate  = f"{self.outcome} ~ " + \
            f"{self.exposure}*{self.preexposure} + {covars}"
        # self.formula_pew_aie  = f"{self.outcome} ~ {self.exposure}    + {covars}"
        # self.formula_pew_aipe = f"{self.outcome} ~ {self.preexposure} + {covars}"
        # self.formula_pew_aire = f"{self.outcome} ~ AIRE + {covars}"
        self.formula_pew_aie  = f"yw_aie ~ {self.exposure} + {covars}"
        self.formula_pew_aipe = f"yw_aipe ~ {covars}"
        self.formula_pew_aire = f"yw_aire ~ {self.exposure} + {covars}"
    
        return None

    def __preexposure_info__(self):
        if self.preexposure in self.data.columns:
            self.__preexposure_provided__ = True
        else:
            self.__preexposure_provided__ = False

    def __get_data__(self, bootstrapping):
        if bootstrapping:
            idx = np.random.choice(self.data.shape[0],
                                   self.data.shape[0])
            data = self.data.iloc[idx].copy()
        else:
            data = self.data.copy()
        return data

    # Hidden methods
    # ------------
    def __input_check__(self, alpha, alpha_model, alpha_rep,
                        alpha_kfold, alpha_seed):

        # alpha 
        # -----
        self.__input_check_alpha__(alpha, alpha_model, alpha_rep,
                                   alpha_kfold, alpha_seed)
        # 
        # pre-exposure 
        # ------------
        if self.__preexposure_provided__:
            assert self.estimator=='PEPS',\
                '''Pre-exposure was provided in the data. Parameter 'estimator'
                must be PEPS.'''
               
            assert alpha is not None,\
                '''The pre-exposure variable is in the data ('data').
                You must provide the misclassification probabilities ('alpha').'''
            
            assert self.data_pew is None,\
            '''The pre-exposure sample was provided  (argument 'data_pew'),
            but the pre-exposure variable is already in the data
            (argument 'data').'''

    def __input_check_alpha__(self, alpha, alpha_model, alpha_rep,
                              alpha_kfold, alpha_seed):
        if alpha is not None:
            self.__alpha_provided__ = True

            assert isinstance(alpha, dict),\
            '''argument alpha must be either 'None' or a dictionary.'''

            assert 'alpha0' in alpha.keys() and \
                'alpha1' in alpha.keys(),\
                '''alpha must either be 'None' or you must provide
                both alpha0 and alpha1 as keys for of dictionary
                for the argument alpha.'''

            assert isinstance(alpha['alpha0'], float) and \
                isinstance(alpha['alpha1'], float),\
                '''The values of alpha must be float'''

            assert 0 <= alpha['alpha0'] < 1 and \
                0 <= alpha['alpha1'] < 1,\
                '''The values of alpha must be between 0 (inclusive)
                and 1 (exclusive)'''

        else:
            self.__alpha_provided__ = False

    def __repr__(self):
        print(self)
        return ''

    def __str__(self):
        tab = (
            self
            .tidy()
            .round(2)
            .assign(estimate = lambda col:
                    [f"{est} ({low}, {high})" for est, low, high in
                     zip(col['estimate'], col['low'], col['high'])])
            .filter(['parameter', 'estimator', 'estimate'])
        )
        ate = str(tab.query(f"estimator=='ATE'").estimate.values[0])
        peps =  (
            tab
            .query(f"estimator!='ATE'")
            .pivot(index='parameter', columns='estimator',
                   values='estimate')
            .reset_index(drop=False)
            .rename({'parameter':''}, axis=1)
            .to_string(index=False)
        )


        alpha_type = "Estimated" if not self.__alpha_provided__ \
            else "User provided"
        alpha0 = self.alpha['alpha0'].mean()
        alpha1 = self.alpha['alpha1'].mean()

        pi1m = self.__est_peps__['pe_status'].mean()
        pi1  = (pi1m - alpha0) / (1 - alpha0 - alpha1)

        peps_model = {self.formula_peps_ate}
        boot       = self.boot

        s = dedent(f'''
        ===================================================================
        Pre-exposure Predicted Status Average Treatment Effect (PEPS-ATE)

        Pre-exposure misclassification rate (alpha): {alpha_type}
        False positive (alpha0): {alpha0:.4f}
        False negative (alpha1): {alpha1:.4f}

        Corrected pre-exposure proportion (pi1) : {pi1:.2f}
        Predicted pre-exposure proportion (pi1m): {pi1m:.2f}

        Average Treatment Effect (ATE): {ate}
        ''')
        print(s)
        print(peps)
        print("===================================================================")
        print(f"Bootstrap: {boot}")
        return ''

    def __str_output_table__(self, estimator):
        na_string='---'
        s = (
            self.__tidy_wide__()
            .filter(['Estimates', "AIE", 'AIPE', 'AIRE', 'gamma', self.exposure])
        )
        if not self.__alpha_provided__:
            s = (
                s 
                .assign(alpha0 = lambda col: col['alpha0'].round(2).astype(str))
                .assign(alpha1 = lambda col: col['alpha1'].round(2).astype(str))
                .replace({'alpha0':{'nan':na_string},
                          'alpha1':{'nan':na_string}})
            )

        if estimator==self.__label_estimator_ate__:
            s = (
                s 
                .query(f"Estimates=='{self.__label_estimator_ate__}'")
                .filter(['Estimates', self.exposure]) 
                .replace({"Estimates": {'ATE':'Averate Treatment Effect (ATE) : '}} ,
                         regex=False, inplace=False)
                 )
            s = s.to_string(index=False, col_space=1, na_rep=na_string,
                            header=False,
                            formatters=[lambda x: f' {x.strip()}']*s.shape[1])
        else:
            s = (
                s
                .query(f"Estimates != '{self.__label_estimator_ate__}'")
                .rename(columns={'Estimates':''})
                .drop([self.exposure], axis=1)
            )
            s = s.to_string(index=False, col_space=1, na_rep=na_string,
                            formatters=[lambda x: f' {x.strip()}']*s.shape[1])
        return s

    def __get_cores__(self, ncores):
        if not ncores:
            ncores = int(cpu_count()/2)
        return ncores

    # tidy 
    # ----
    def __tidy__(self, ci='boot', *args, **kws):
        '''
        Input
        -----
        ci  : str
            If "boot", returns only bootstrap confidence intervals
              for the PE-ATE
            If "both", returns the bootstrap  confidence intervals and
              the "naive" invervals from OLS estimates
        '''
        select = ['parameter',
                  'estimator',
                  'estimate',
                  'se',
                  'low',
                  'high',
                  'pvalue',
                  'labels',
                  'alpha0',
                  'alpha1']
        
        # collect relevant info (listed in select)
        ate  = {k:v for k, v in self.__est_ate__.items() if k in select}
        peps    = {k:v for k, v in self.__est_peps__.items() if k in select}
        peps_bc = {k:v for k, v in self.__est_peps_bc__.items() if k in select}

        if self.estimator in ['PEW', 'both']:
            pew    = {k:v for k, v in self.__est_pew__.items() if k in select}
            pew_bc = {k:v for k, v in self.__est_pew_bc__.items() if k in select}

        # Select the CI to use
        if ci=='boot':
            peps['se'] = self.__est_peps__['boot_se']
            peps['low'] = self.__est_peps__['boot_low']
            peps['high'] = self.__est_peps__['boot_high']

            peps_bc['se'] = self.__est_peps_bc__['boot_se']
            peps_bc['low'] = self.__est_peps_bc__['boot_low']
            peps_bc['high'] = self.__est_peps_bc__['boot_high']

            if self.estimator in ['PEW', 'both']:
                pew['se'] = self.__est_pew__['boot_se']
                pew['low'] = self.__est_pew__['boot_low']
                pew['high'] = self.__est_pew__['boot_high']

                pew_bc['se'] = self.__est_pew_bc__['boot_se']
                pew_bc['low'] = self.__est_pew_bc__['boot_low']
                pew_bc['high'] = self.__est_pew_bc__['boot_high']

        # tidy
        res = pd.concat([pd.DataFrame(ate),
                         pd.DataFrame(peps),
                         pd.DataFrame(peps_bc)])
        if self.estimator in ['PEW', 'both']:
            res = pd.concat([res, pd.DataFrame(pew), pd.DataFrame(pew_bc)])

        self.__est_tidy__ = res.dropna(subset=['parameter'])

        return None

    def __tidy_alpha__(self):
        alpha0 = self.alpha_est[:,0].mean()
        alpha1 = self.alpha_est[:,1].mean()

        self.__est_tidy__['alpha0']=alpha0
        self.__est_tidy__['alpha1']=alpha1

    def __tidy_wide__(self):
        theta = self.__est_tidy__.copy()
        theta['estimate'] = theta.apply(lambda col: f'''\
        {col['estimate']:.2f} ({col['low']:.2f}, {col['high']:.2f})''', axis=1)
        l = list(self.__term_labels__.values()) +\
            list(self.__term_labels__.keys()) + ['AIRE']
        tab=(
            theta
            .filter([ 'term', 'estimator', 'estimate', 'alpha0', 'alpha1'])
            .query(f"term in {l}")
            .pivot(index=['estimator'],
                   values='estimate', columns=['term'])
            .reset_index(drop=False)
            .rename({"estimator":"Estimates"}, axis=1)
        )
        tab
        return tab

    # User methods 
    # ------------
    def prop_preexposed(self, corrected=False):
        # Estimated pre-exposure
        pi1m = self.__est_peps__["pe_status"].mean()
        if corrected:
            alpha0 = self.alpha['alpha0'].mean()
            alpha1 = self.alpha['alpha1'].mean()
            pi1 = (pi1m - alpha0) / (1 - alpha0 - alpha1)
        return pi1 if corrected else pi1m

    def summary(self):
        print(self)

    def tidy(self, wide=False):
        tab = self.__est_tidy__ if not wide else self.__tidy_wide__()
        return tab
    
    def collect_coefficients(self):
        coefs = {}
        for estimator in theta['estimator'].values:
            coefs[estimator] = {term:estimate for term, estimate in
                                zip(theta['term'].values,
                                    theta['estimate'].values)}
        return coefs
    
class ts():

    def __init__(self, *args, **kws):
        return None
    


