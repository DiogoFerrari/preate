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
import itertools as it

class ate():
    
    def __init__(self,
                 outcome, exposure, preexposure, covars,
                 data, data_pew=None, family='gaussian', 
                 estimator='PEPS',
                 ## 
                 peps_model='logit', peps_status_rule=[.5, .5],
                 pew_model='logit', 
                 ## 
                 alpha=None, alpha_model='CV',
                 alpha_rep=100, alpha_kfold=3,
                 alpha_seed=1,
                 ## 
                 boot=600, boot_ci='Percentile', boot_ci_level=.95,
                 # 
                 ncores=None, NAs='omit', *args, **kws):
        '''


        Input
	-----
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

        Output
	------
        A pewate object.


        Details 
        -------

        Bootstrap uses percentile or Bias- corrected and accelarated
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

        '''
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
        self.boot_ci = boot_ci
        self.boot_ci_level = boot_ci_level
        # 
        self.peps_model = peps_model
        self.pew_model = pew_model
        self.peps_status_rule = peps_status_rule
        # 
        # 
        self.ncores = ncores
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
        # estimate
        # --------
        self.__alpha__() if not self.__alpha_provided__ else None
        alpha = {'alpha0' : self.alpha['alpha0'].mean(),
                 "alpha1" : self.alpha['alpha1'].mean()}
        self.__est_ate__ = self.__ate__(self.data)
        self.__est_peps__ = self.__peps_ate__(self.data)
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
            'parameter' : {self.exposure   :"ATE"},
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
        covars = " + ".join(self.covars)
        formula = f"{self.preexposure} ~ {covars}"
        self.peps_model_fit = glm(formula, data=self.data_pew).fit(
            disp=0, method='bfgs')
        pDX = self.peps_model_fit.predict(data)
        return pDX


    def __peps_status__(self, pDX):
        # pre-exposure status indicator (1=pre-treated, 0=not)
        low  = self.peps_status_rule[0] 
        high = self.peps_status_rule[1] 
        pe_status = np.array([np.nan]*len(pDX))
        pe_status[pDX <= low] = 0
        pe_status[pDX > high] = 1
        return pe_status


    def __peps_output__(self, data, pe_status):
        data[self.preexposure] = pe_status

        if self.family=='gaussian':
            ols = sm.OLS.from_formula
            fit = ols(self.formula_peps, data=data).fit()

        return fit
        

    # PEPS bias corrected 
    # -------------------
    def __peps_ate_bc__(self, data, peps, alpha):
        # tau and alpha dict
        tauEm = peps["estimate"][self.exposure]
        tauPm = peps["estimate"][self.preexposure]
        tauRm = peps["estimate"][self.reexposure]

        pi1m = peps["pe_status"].mean()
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
        eta   = self.__eta__(alpha0=alpha0, alpha1=alpha1, pi1m=pi1m)
        nu    = self.__nu__(pi1m=pi1m, alpha0=alpha0, alpha1=alpha1)
        rhoPX = self.__rhoPX__()
        Phi   = self.__Phi__(alpha0=alpha0, alpha1=alpha1)
        Psi   = self.__Psi__(nu=nu, eta=eta, pi1m=pi1m)
        phi   = self.__phi__(pi2=pi2, pi1m=pi1m, nu=nu, Psi=Psi)
        rhoP  = self.__rhoP__(pi2=pi2, sigma2P=sigma2P, eta=eta, nu=nu,
                              Phi=Phi, rhoPX=rhoPX)
        rhoR  = self.__rhoR__(pi2=pi2, sigma2P=sigma2P, sigma2E=sigma2E,
                              eta=eta, nu=nu, Phi=Phi, rhoPX=rhoPX, phi=phi, Psi=Psi)

        a = np.dot(W[0], rhoP)
        b = np.dot(W[0], rhoR)

        c = np.dot(W[1], rhoP)
        d = np.dot(W[1], rhoR)

        e = np.dot(W[2], rhoP)
        f = np.dot(W[2], rhoR)

        # bias corrected estimates
        # ------------------------
        tauRc = ( 1/((1 - f) * (1 - c) - e * d) ) * ((1 - c) * tauRm + e * tauPm )
        tauPc = (1/(1-c)) * tauPm + (d/(1-c)) * tauRc
        tauEc = tauEm + a*tauPc + b*tauRc

        tauc = {
            'fit'       : None,
            'parameter' : {'tauEc' :"AIE",
                           'tauPc' :"AIPE",
                           'tauRc' :"AIRE"},
            'estimator' : self.__label_estimator_peps_bc__,
            'estimate' : {
                "tauEm"  : float(tauEm),
                "tauPm"  : float(tauPm),
                "tauRm"  : float(tauRm),
                "tauEc"  : float(tauEc),
                "tauPc"  : float(tauPc),
                "tauRc"  : float(tauRc),
            },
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
        rho4 = Phi * rhoPX

        rho4 = rho4.tolist()
        
        rhoP = np.array([rho1, rho2, rho3] + rho4)

        return rhoP
    

    def __rhoR__(self, pi2, sigma2P, sigma2E, eta, nu, Phi, rhoPX, phi, Psi):
        rho1 = float( Psi * sigma2E )
        rho2 = float( pi2 * (eta + nu) * sigma2P )
        rho3 = float( phi )
        rho4 = pi2 * Phi * rhoPX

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


    def __nu__(self, alpha0, alpha1, pi1m):
        nu = (alpha0 * (1 - alpha1 - pi1m)) / \
            (pi1m * (1 - alpha0 - alpha1))
        return nu


    def __eta__(self, alpha0, alpha1, pi1m):
        eta = (alpha1 * (pi1m - alpha0)) / \
            ((1 - pi1m) * (1 - alpha0 - alpha1))
        return eta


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
    def __alpha__(self):
        if self.alpha_model=='CV':
            self.__alpha_cv__()

        if self.alpha_model=='likekihood':
            print("Likelihood estimation of alpha not implemented."+
                  'Using cross-validation.')
            self.__alpha_cv__()
                
        
    def __alpha_cv__(self):
        kf = RepeatedKFold(n_splits=self.alpha_kfold,
                           n_repeats=self.alpha_rep,
                           random_state=self.alpha_seed)

        ncores = int(cpu_count()*(2/3)) if not self.ncores else self.ncores
        with Pool(self.ncores) as pool:
            alpha_est = pool.map(self.__alpha_cv_estimate_wrapper__,
                                 kf.split(self.data_pew))
        
        self.alpha = {'alpha0': np.array([a['alpha0'] for a in alpha_est]),
                      'alpha1': np.array([a['alpha1'] for a in alpha_est])}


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
    def __bootstrap_serial__(self):
        self.theta_pew_boot = []
        self.theta_pew_se_boot = []
        self.theta_peps_boot = []
        self.theta_peps_se_boot = []
        # bootstrap
        for i in range(self.boot):

            data = self.__get_data__(bootstrapping=True)
            self.__ate_pew_estimate__(data)

            self.theta_peps_boot.append(self.__est_peps_params__)
            self.theta_peps_se_boot.append(self.__est_peps_params_se__)
            if self.estimator in ['PEW', 'both']:
                self.theta_pew_boot.append(self.theta_pew_params)
                self.theta_pew_se_boot.append(self.theta_pew_params_se)

        # converting to array
        self.theta_peps_boot    = np.array(self.theta_peps_boot)
        self.theta_peps_se_boot = np.array(self.theta_peps_se_boot)
        if self.estimator in ['PEW', 'both']:
            self.theta_pew_boot    = np.array(self.theta_pew_boot)
            self.theta_pew_se_boot = np.array(self.theta_pew_se_boot)

        # compute statistics
        self.__bootstrap_ci__()
        self.__bootstrap_std_err__()
        self.__bootsrap_pvalue__()

    
    def __bootstrap_ci__(self):
        ci = np.percentile
        alpha = 1-self.boot_ci_level
        method = self.boot_ci

        # TB implemented
        if method=='BCa':
            print("BCa interval not implemented yet. Using percentile.")
            method='Percentile'

        if method=='Percentile':
            if self.estimator in ['PEPS', 'both']:
                t = self.theta_peps_boot
                self.theta_peps_boot_ci_high = pd.Series(
                    ci(t, q=100*(1-alpha/2), axis=0),
                    index = self.__est_peps_params_labels__ )
                self.theta_peps_boot_ci_low  =pd.Series(
                    ci(t, q=100*(alpha/2), axis=0),
                    index = self.__est_peps_params_labels__ )

            if self.estimator in ['PEW', 'both']:
                t = self.theta_pew_boot
                self.theta_pew_boot_ci_high =pd.Series(
                    ci(t, q=100*(1-alpha/2), axis=0),
                    index = self.theta_pew_params_labels)
                self.theta_pew_boot_ci_low  =pd.Series(
                    ci(t, q=100*(alpha/2), axis=0),
                    index = self.theta_pew_params_labels)


    def __bootstrap_std_err__(self):

        if self.estimator in ['PEPS', 'both']:
            t = self.theta_peps_boot
            self.theta_peps_boot_stderr = np.std(t, axis=0)

        if self.estimator in ['PEW', 'both']:
            t = self.theta_pew_boot
            self.theta_pew_boot_stderr = np.std(t, axis=0)

    
    def __bootsrap_pvalue__(self):
        B = self.boot
        if self.estimator in ['PEPS', 'both']:
            self.theta_peps_boot_pvalue = np.nan 

        if self.estimator in ['PEW', 'both']:
            self.theta_pew_boot_pvalue = np.nan
        
    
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
        self.formula_naive = f"{self.outcome} ~ {self.exposure} + {covars}"
        self.formula_peps  = f"{self.outcome} ~ " + \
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
               
            assert self.alpha is not None,\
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

            # if passed all tests, change float to array 
            self.alpha = {'alpha0' : np.array([alpha['alpha0']]),
                          'alpha1' : np.array([alpha['alpha1']])}

        else:
            self.__alpha_provided__ = False
        
        self.alpha_model = alpha_model
        self.alpha_rep   = alpha_rep
        self.alpha_kfold = alpha_kfold
        self.alpha_seed  = alpha_seed
    

    def __repr__(self):
        print(self)
        return ''


    def __str__(self):
        print('TBD')
        # if self.__alpha_provided__:
        #     # Formula PEPS: {self.formula_peps}
        #     # Formula PEW : {self.formula_pew_aie}
        #     # Bootstrap   : {self.boot}
        #     s = dedent(f'''
        #     ===================================================================
        #     Pre-exposure Weighted Average Treatment Effect (PEW-ATE) estimation
        #     ''')
        #     if self.__alpha_provided__:
        #         s += dedent(f'''
        #         alpha  : Estimated
        #         alpha0 : {self.alpha_est.mean(axis=0)[0]:.2f}
        #         alpha1 : {self.alpha_est.mean(axis=0)[1]:.2f}
        #         ''')
        #     else:
        #         s += dedent(f"alpha       : User provided")
        #     print(s)
        #     print(self.__str_output_table__(estimator=self.__label_estimator_ate__))
        #     print("\n Effect decomposition:")
        #     print(self.__str_output_table__(estimator=self.__label_estimator_peps__))
        #     print("===================================================================")
        # else:
        #     print('User provided alpha')
        #     print(dedent(self.__est_tidy__.to_string()))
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
        

    # tidy 
    # ----
    def __tidy__(self, *args, **kws):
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
        
        ate  = {k:v for k, v in self.__est_ate__.items() if k in select}
        res  = pd.DataFrame(ate)

        if self.estimator in ['PEPS', 'both']:
            peps    = {k:v for k, v in self.__est_peps__.items() if k in select}
            peps_bc = {k:v for k, v in self.__est_peps_bc__.items() if k in select}
            res     = pd.concat([res, pd.DataFrame(peps), pd.DataFrame(peps_bc)])

        if self.estimator in ['PEW', 'both']:
            pew    = {k:v for k, v in self.__est_pew__.items() if k in select}
            pew_bc = {k:v for k, v in self.__est_pew_bc__.items() if k in select}
            res    = pd.concat([res, pd.DataFrame(pew), pd.DataFrame(pew_bc)])

        self.__est_tidy__ = res.dropna(subset=['parameter'])

        return None
        

    def __tidy_ate__(self, columns):
        aie_aipe_gamma = list(self.__term_labels__.keys())
        tab = (
            self.__est_ate_fit__
            .summary2()
            .tables[1]
            .reset_index(drop=False)
            .rename(columns={'index':'term'})
            .query(f"term in {aie_aipe_gamma}")
            .assign(estimator=self.__label_estimator_ate__)
            .rename(columns=columns)
        )
        return tab


    def __tidy_peps__(self, columns):
        aie_aipe_gamma = list(self.__term_labels__.keys())
        estimator = self.__label_estimator_peps__
        to_replace = ['Std.Err.', 'low', 'high', 'pvalue']

        # point estimates
        tab = (
            self.__est_peps_fit__
            .summary2()
            .tables[1]
            .reset_index(drop=False)
            .rename(columns={'index':'term'})
            .query(f"term in {aie_aipe_gamma}")
            .assign(estimator=estimator)
            .rename(columns=columns)
            .replace(self.__term_labels__)
        )
        # confidence interval
        # ci = (
        #     pd.DataFrame({
        #         columns['index'    ] : self.__est_peps_params_labels__ ,
        #         columns['Std.Err.' ] : self.theta_peps_boot_stderr,
        #         columns['[0.025'   ] : self.theta_peps_boot_ci_low,
        #         columns['0.975]'   ] : self.theta_peps_boot_ci_high,
        #         columns['P>|t|'    ] : self.theta_peps_boot_pvalue,
        #         columns['estimator'] : estimator
        #     })  
        #     .replace(self.__term_labels__)
        # )
        # # merge
        # tab = (
        #     tab
        #     .drop(to_replace, axis=1)
        #     .merge(ci, how='left', on=['term', 'estimator'])
        # )

        return tab


    def __tidy_peps_bc__(self, columns):
        aie_aipe_gamma = list(self.__term_labels__.keys())
        estimator = self.__label_estimator_peps_bc__
        to_replace = ['Std.Err.', 'low', 'high', 'pvalue']

        # point estimates
        tab = (
            pd.DataFrame(self.__est_peps_bc__)
            .filter(regex='tau.c|alpha')
            .melt(['alpha0','alpha1'], value_name='estimate',  var_name='term')
            .replace({
                'tauEc': self.__term_labels__[self.exposure],
                'tauPc': self.__term_labels__[self.preexposure],
                'tauRc': self.__term_labels__[self.reexposure]
            })
            .assign(estimator=estimator)
        )

        # confidence interval
        ci = self.__tidy_peps_bc_ci__()

        # merge
        if self.__alpha_provided__:
            on=['term', 'estimator']
        else:
            on=['term', 'estimator', 'alpha0', 'alpha1']
        tab = tab.merge(ci, how='left', on=on)

        return tab


    def __tidy_peps_bc_ci__(self):
        estimator = self.__label_estimator_peps_bc__
        ci = np.percentile
        tab = pd.DataFrame(self.__est_peps_bc_boot__)
        alpha = 1 - self.boot_ci_level

        stats='Std.Err.'
        tabse = (
            tab
            .filter(regex='tau.c|alpha')
            .groupby(['alpha0', 'alpha1'])
            .agg(lambda col: np.std(col, axis=0))
            .reset_index(drop=False)
            .melt(['alpha0','alpha1'], value_name=stats,  var_name='term')
        )

        stats='high'
        tabh = (
            tab
            .filter(regex='tau.c|alpha')
            .groupby(['alpha0', 'alpha1'])
            .agg(lambda col: ci(col, q=100*(1-alpha/2), axis=0))
            .reset_index(drop=False)
            .melt(['alpha0','alpha1'], value_name=stats,  var_name='term')
        )

        stats='low'
        tabl = (
            tab
            .filter(regex='tau.c|alpha')
            .groupby(['alpha0', 'alpha1'])
            .agg(lambda col: ci(col, q=100*(alpha/2), axis=0))
            .reset_index(drop=False)
            .melt(['alpha0','alpha1'], value_name=stats,  var_name='term')
        )

        res = (
            tabl
            .merge(tabse)
            .merge(tabh)
            .assign(estimator=estimator)
            .replace({
                'tauEc': self.__term_labels__[self.exposure],
                'tauPc': self.__term_labels__[self.preexposure],
                'tauRc': self.__term_labels__[self.reexposure]
            })
        )

        return res


    def __tidy_pew__(self, columns):
        aie = self.__tidy_pew_parameters__(
            columns,
            parameter='AIE',
            term=self.exposure,
            tab=self.__est_pew_aie_fit__,
            estimator=self.__label_estimator_pew__)
        aipe = self.__tidy_pew_parameters__(
            columns,
            parameter='AIPE',
            term='Intercept',
            tab=self.__est_pew_aipe_fit__,
            estimator=self.__label_estimator_pew__)
        aire = self.__tidy_pew_parameters__(
            columns,
            parameter='AIRE',
            term='d2',
            tab=self.__est_pew_aire_fit__,
            estimator=self.__label_estimator_pew__)

        res = pd.concat([aie, aipe, aire])
        return res

    
    def __tidy_pew_bc__(self, columns):
        aie = self.__tidy_pew_parameters__(
            columns,
            parameter='AIE',
            term=self.exposure,
            tab=self.__est_pew_aie_bc_fit__,
            estimator=self.__label_estimator_pew_bc__,
            bootstrap=True)
        aipe = self.__tidy_pew_parameters__(
            columns,
            parameter='AIPE',
            term='Intercept',
            tab=self.__est_pew_aipe_bc_fit__,
            estimator=self.__label_estimator_pew_bc__,
            bootstrap=True)
        aire = self.__tidy_pew_parameters__(
            columns,
            parameter='AIRE',
            term='d2',
            tab=self.__est_pew_aire_bc_fit__,
            estimator=self.__label_estimator_pew_bc__,
            bootstrap=True)

        res = pd.concat([aie, aipe, aire])
        return res


    def __tidy_pew_parameters__(self, columns, parameter, term, tab,
                                estimator, bootstrap=False):
        estimator = estimator
        to_replace = ['Std.Err.', 'low', 'high', 'pvalue']
        idx=[i for i, par in enumerate(self.theta_pew_params_labels)
             if par == parameter ]
        tab = (
            tab
            .summary2()
            .tables[1]
            .reset_index(drop=False)
            .rename(columns=columns)
            .query(f"term =='{term}'")
            .replace({term:parameter})
            .assign(estimator=estimator)
        )
        # bootstrap confidence interval
        if bootstrap:
            tab = (
                tab
                .drop(to_replace, axis=1)
                .assign(**{"low"     : self.theta_pew_boot_ci_high[parameter],
                           "high"    : self.theta_pew_boot_ci_low[parameter],
                           "Std.Err.": float(self.theta_pew_boot_stderr[idx])
                           })
            )
            
        
        return tab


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
    def prop_preexposed(self):
        # Estimated pre-exposure
        pi1m = peps["pe_status"].mean()
        alpha0 = self.alpha['alpha0'].mean()
        alpha1 = self.alpha['alpha1'].mean()

        pi1 = (pi1m - alpha0) / (1 - alpha0 - alpha1)
        return 
        

    def summary(self):
        pass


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
        


