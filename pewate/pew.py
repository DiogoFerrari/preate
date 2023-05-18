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
            {"alpha0":[...], 'alpha1':[...]}
            Users can provide a list with the known probability of
            alpha0 and alpha1.
            If more than one value is provided in each list, the
            parameters are estimated using all combinations of elements
            in the lists for alpha0 and alpha1.
            All values must be between 0 (inclusive) and 1 (exclusive).
            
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
        self.labels = {'outcome':self.outcome,
                       'tau_aie':self.exposure,
                       'tau_aipe':self.preexposure,
                       'tau_aire':self.reexposure}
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
        self.alpha = alpha.copy() if alpha is not None else None
        self.alpha_model = alpha_model
        self.alpha_rep = alpha_rep
        self.alpha_kfold = alpha_kfold
        self.alpha_seed = alpha_seed
        # 
        self.ncores = ncores
        self.boot_ci_level=boot_ci_level
        self.estimator = estimator
        # 
        self.__preexposure_info__()
        self.__input_check__()
        if not self.__check_input_msg__:
            self.__create_formulas__()
            # estimate
            self.__ate_naive__()
            self.__alpha__()
            self.__ate_pew__()
            self.__peps_bc__()
            # collect
            self.__tidy__()
        

    # Estimation 
    # ----------
    def __ate_naive__(self):
        if self.family == 'gaussian':
            self.theta_naive = sm.formula.ols(self.formula_naive,
                                              data=self.data).fit()

        return None


    def __ate_pew__(self):
        # need to run the bootstrap first
        # print('Computing bootstrap CI. It may take a while...')
        self.__bootstrap_serial__()

        # estimate (need to pass data)
        # print('Estimating the model...')
        self.__ate_pew_estimate__(self.data)


    def __ate_pew_estimate__(self, data):
        # compute weights
        self.__peps__(data)
        self.__pew__(data)
        # estimate PEW-ATE
        self.__ate_pew_dispatcher__(data)

   
    def __ate_pew_dispatcher__(self, data):
        if self.estimator in ['PEPS', "both"]:
            if self.family == 'gaussian':
                self.__ate_peps_gaussian__( data)

        if self.estimator in ['PEW', "both"] and not self.user_provided_preexposure:
            if self.family == 'gaussian':
                self.__ate_pew_gaussian__(data)


    def __ate_peps_gaussian__(self, data):
        ols = sm.OLS.from_formula
        data[self.preexposure] = self.pe_status
        self.theta_peps = ols(self.formula_peps, data=data).fit()
        self.theta_peps_params = self.theta_peps.params
        self.theta_peps_params_se = self.theta_peps.bse
        self.theta_peps_params_labels=self.theta_peps.params.index.tolist()
        

    def __ate_pew_gaussian__(self, data):
        wls = sm.WLS.from_formula
        
        data[self.preexposure] = self.pe_status

        self.theta_pew_aie = wls(self.formula_pew_aie,
                                 data=data,
                                 weights=self.wi_aie) .fit()
        idx = data.query(f"{self.exposure}==0").index
        self.theta_pew_aipe = wls(self.formula_pew_aipe,
                                  data=data.iloc[idx],
                                  weights=self.wi_aipe[idx]).fit()
        self.theta_pew_aire = wls(self.formula_pew_aire,
                                  data=data,
                                  weights=self.wi_aire).fit()
        self.theta_pew_params = np.array(
            [self.theta_pew_aie.params[self.exposure],
             self.theta_pew_aipe.params['Intercept'],
             self.theta_pew_aire.params[self.exposure]])
        self.theta_pew_params_se = np.array(
            [self.theta_pew_aie.bse[self.exposure],
             self.theta_pew_aipe.bse['Intercept'],
             self.theta_pew_aire.bse[self.exposure]])
        # self.theta_pew_params_labels=['AIE', 'AIPE', 'AIRE']
        self.theta_pew_params_labels=[self.exposure, self.preexposure, self.exposure]

    # PEPS 
    # ----
    def __peps__(self, data):
        self.pDX = self.__peps_dispatcher__(data)

        # pre-exposure status indicator (1=pre-treated, 0=not)
        low  = self.peps_status_rule[0] 
        high = self.peps_status_rule[1] 
        pe_status = np.array([np.nan]*len(self.pDX))
        pe_status[self.pDX <= low] = 0
        pe_status[self.pDX > high] = 1
        self.pe_status = pe_status

    
    def __peps_dispatcher__(self, data):
        if self.user_provided_preexposure:
            pDX = self.data[self.preexposure]

        elif callable(self.peps_model):
            pDX = self.__peps_user__(data)

        elif self.peps_model=='logit':
            pDX = self.__peps_logit__(data)

        else:
            print(f"\nNote: Function {self.pew_model} not found.! Using default.\n")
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


    # PEPS bias corrected 
    # -------------------
    def __peps_bc__(self):
        # tau and alpha dict
        par_list = self.__peps_bc_collect_par_list__(bootstrap=False)

        ncores=int(cpu_count()*(2/3)) if not self.ncores else self.ncores
        with Pool(processes=ncores) as pool:
            res = pool.map(self.__peps_bc_compute_wrapper__, par_list)
        self.theta_peps_bc = res
            
        # confidence intervals
        par_list = self.__peps_bc_collect_par_list__(bootstrap=True)
        with Pool(processes=ncores) as pool:
            res = pool.map(self.__peps_bc_compute_wrapper__, par_list)
        self.theta_peps_bc_boot = res


    def __peps_bc_compute_wrapper__(self, args):
        return self.__peps_bc_compute__(**args)


    def __peps_bc_compute__(self, tauEm, tauPm, tauRm, pi2, pi1m, alpha0, alpha1):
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
            "pi2": pi2,
            "pi1m": pi1m,
            "alpha0": alpha0,
            "alpha1": alpha1,
            "tauEm": float(tauEm),
            "tauPm": float(tauPm),
            "tauRm": float(tauRm),
            "tauEc": float(tauEc),
            "tauPc": float(tauPc),
            "tauRc": float(tauRc)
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


    def __peps_bc_collect_par_list__(self, bootstrap=False):
        pi1m = self.data[self.preexposure].mean()
        pi2  = self.data[self.exposure].mean()
        pi   = {"pi2"  : pi2, "pi1m" : pi1m}

        tau_m = self.__peps_bc_collect_tau_m__(bootstrap=bootstrap)
        alpha = self.__peps_bc_collect_alpha__()
        
        par_list = [pi | alpha | tau for alpha, tau in it.product(alpha, tau_m)]
        return par_list


    def __peps_bc_collect_tau_m__(self, bootstrap=False):
        tau_m = []
        if not bootstrap:
            tauEm = self.theta_peps_params[self.exposure]
            tauPm = self.theta_peps_params[self.preexposure]
            tauRm = self.theta_peps_params[self.reexposure]
            tau_m += [{"tauEm": tauEm,
                       "tauPm": tauPm,
                       "tauRm": tauRm}]
        else:
            for tau in self.theta_peps_boot:
                terms = self.theta_peps_params_labels
                Em = [i for i, term in enumerate(terms) if term == self.exposure]
                Pm = [i for i, term in enumerate(terms) if term == self.preexposure]
                Rm = [i for i, term in enumerate(terms) if term == self.reexposure]
                tau_m += [{"tauEm": tau[Em][0],
                           "tauPm": tau[Pm][0],
                           "tauRm": tau[Rm][0]}]
        return tau_m
 
       
    def __peps_bc_collect_alpha__(self):
        if self.__alpha_estimated__:
            alpha = [{'alpha0': self.alpha_est[:,0].mean(),
                      'alpha1': self.alpha_est[:,1].mean()}]
        else:
            alpha = [{'alpha0':a0, 'alpha1':a1} for a0, a1 in self.alpha_userlist]
        return alpha


    # PEW 
    # ---
    def __pew__(self, data):
        if self.estimator in ['PEPS', 'both'] or self.user_provided_preexposure:
            self.wi_peps = [1]*len(self.pe_status)

        if self.estimator in ['PEW', 'both'] and not self.user_provided_preexposure:
            phat1 = self.__pew_phat_dispatcher__(data, treated=True)
            phat0 = self.__pew_phat_dispatcher__(data, treated=False)

            pDXy1 = np.array(self.pDXy1)
            pDXy0 = np.array(self.pDXy0)
            pDX   = np.array(self.pDX)
            
            phat = self.__pew_phat_dispatcher__(data)
            p1   = self.__pew_p__(phat, D1=1, data=data)
            p0   = self.__pew_p__(phat, D1=0, data=data)
            pDX  = np.array(self.pDX)

            treated = (self.data[self.exposure]==1).astype(int)
            control = (self.data[self.exposure]==0).astype(int)

            # Pre-exposure weights (PEW)
            self.wi_aie  = p0 / (1 - pDX)

            self.wi_aire = \
                treated * (p1 / pDX) +\
                control * (p0 / (1 - pDX))

            self.wi_aipe = (p1 / pDX) -  (p0 / (1 - pDX))
        

    def __pew_phat_dispatcher__(self, data, treated=None):
        # user provided predictive model
        if callable(self.pew_model):
            pDXy = self.__pew_phat_user__(data, treated)

        # package provided models
        elif self.pew_model=='logit':
            pDXy = self.__pew_phat_logit__(data, treated)

        # neither
        else:
            print(f"\nNote: Function {self.pew_model} not found.! Using default.\n")
            pDXy = self.__pew_phat_logit__(data, treated)

        return pDXy


    def __pew_phat_user__(self, data, treated):
        return self.pew_model(self.outcome, self.preexposure, self.covars,
                              data, treated)
        

    def __pew_phat_logit__(self, data, treated):
        glm = sm.Logit.from_formula
        # if not treated:
        #     data[self.exposure] = 1 - data[self.exposure]
        data[self.preexposure] = self.pe_status

        # covars = " + ".join(self.covars)
        # if treated:
        #     formula = (f"{self.preexposure} ~ {covars} + " +
        #                f"{self.outcome} + {self.exposure}")
        # else:
        #     formula = (f"{self.preexposure} ~ {covars} + " +
        #                f"{self.outcome} + I(1-{self.exposure})")
        covars = " + ".join(self.covars)
        formula = (f"{self.preexposure} ~ {covars} + " +
                   f"{self.outcome} + {self.exposure}")
        
        self.pew_model_fit = glm(formula, data=data).fit(disp=0,
                                                         method='bfgs')
        phat = np.array(self.pew_model_fit.predict(data).tolist())
        return phat


    # PEW bias corrected 
    # ------------------
    def __pew_p__(self, phat, D1, data):
        pi1m   = data[self.preexposure].mean()
        alpha0 = self.alpha_est[:,0].mean()
        alpha1 = self.alpha_est[:,1].mean()
        
        nu  = self.__nu__( alpha0=alpha0, alpha1=alpha1, pi1m=pi1m)
        eta = self.__eta__(alpha0=alpha0, alpha1=alpha1, pi1m=pi1m)

        a_star = (1 - nu) * pi1m + (1 - eta) * (1 - pi1m)

        if D1==1:
            p = (1 - phat) * eta * (1 - pi1m) + phat * a_star
        else:
            p = (1 - phat) * a_star + (phat * nu * pi1m)
        return p
    

    # alpha 
    # -----
    def __alpha__(self):
        if self.user_provided_preexposure or self.alpha is not None:
            self.__alpha_user_provided__()
            self.__alpha_estimated__ = False
        else:
            self.__alpha_estimated__ = True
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
            self.alpha_est = pool.map(self.__alpha_cv_estimate_wrapper__,
                                      kf.split(self.data_pew))
        self.alpha_est = np.array(self.alpha_est)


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

        return [alpha0, alpha1]


    def __alpha_user_provided__(self):
        comb = list(it.product(self.alpha['alpha0'],
                               self.alpha['alpha1']))
        self.alpha_userlist = np.reshape(comb, (len(comb), 2))
        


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

            self.theta_peps_boot.append(self.theta_peps_params)
            self.theta_peps_se_boot.append(self.theta_peps_params_se)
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
                    index = self.theta_peps_params_labels)
                self.theta_peps_boot_ci_low  =pd.Series(
                    ci(t, q=100*(alpha/2), axis=0),
                    index = self.theta_peps_params_labels)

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
        self.formula_pew_aie  = f"{self.outcome} ~ {self.exposure} + {covars}"
        self.formula_pew_aipe = f"{self.outcome} ~ {covars}"
        self.formula_pew_aire = f"{self.outcome} ~ {self.exposure} + {covars}"
    
        return None


    def __preexposure_info__(self):
        if self.preexposure in self.data.columns:
            self.user_provided_preexposure = True
        else:
            self.user_provided_preexposure = False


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
    def __input_check__(self):
        if self.alpha is not None and not isinstance(self.alpha, dict):
            self.__check_input_msg__ = '''\

            Error: alpha must either be 'None' or a dict.
            
            '''
            
        if self.alpha is not None and \
           ('alpha0' not in self.alpha.keys()) and \
           ('alpha1' not in self.alpha.keys()) :
            self.__check_input_msg__ = '''\

            Error: alpha must either be 'None' or you must provide
            both alpha0 and alpha1 in the parameter alpha. See
            function docstring.
            
            '''
        if self.alpha is not None and \
           (isinstance(self.alpha['alpha0'], float) or
            self.alpha['alpha0']==0):
            self.alpha['alpha0'] = [self.alpha['alpha0']]

        if self.alpha is not None and \
           (isinstance(self.alpha['alpha1'], float) or
            self.alpha['alpha1']==0):
            self.alpha['alpha1'] = [self.alpha['alpha1']]

        if self.alpha is not None and \
           (not isinstance(self.alpha['alpha0'], list)) and \
           (not isinstance(self.alpha['alpha1'], list)):
            self.__check_input_msg__ = '''\

            Error: alpha must either be 'None' or you must provide
            both alpha0 and alpha1 in the parameter alpha. The
            values must be in a list. See function docstring.
            
            '''
        if self.user_provided_preexposure and self.estimator=='both':
            s = '''\
            Pre-exposure was provided in the data. Parameter 'estimator="both"'
            will be ignored. Only PEPS will be estimated
            '''
            self.estimator='PEPS'
               
        if self.user_provided_preexposure and self.alpha is None:
            self.__check_input_msg__ = '''\

            Error: The pre-exposure variable is in the data ('data').
            You must provide the misclassification probabilities ('alpha').
            
            '''
            
        elif self.user_provided_preexposure and self.data_pew is not None:
            self.__check_input_msg__ = '''\

            Error: The pre-exposure sample ('data_pew') was provided,
            but the pre-exposure variable is already in the data ('data').
            The pre-exposure sample will be ignored and the estimation
            will use the pre-exposure variable in the data.
            
            '''

        else:
            self.__check_input_msg__=None

        if self.__check_input_msg__:
            print(dedent(self.__check_input_msg__))

        return None

    
    def __repr__(self):
        print(self)
        return ''


    def __str__(self):
        if not self.__check_input_msg__:
            s = dedent(f'''
            ===================================================================
            Pre-exposure Weighted Average Treatment Effect (PEW-ATE) estimation

            Formula PEPS: {self.formula_peps}
            Formula PEW : {self.formula_pew_aie}
            Bootstrap   : {self.boot}
            ''')
            if self.__alpha_estimated__:
                s += dedent(f'''
                alpha       : Estimated
                alpha0      : {self.alpha_est.mean(axis=0)[0]:.2f}
                alpha1      : {self.alpha_est.mean(axis=0)[1]:.2f}
                ''')
            else:
                s += dedent(f"alpha       : User provided")
            print(s)
            print(self.__str_output_table__())
            print("===================================================================")
        else:
            print("No estimation performed.")
            print(dedent(self.__check_input_msg__))
        return ''


    def __str_output_table__(self):
        na_string='---'
        s = self.__tidy_wide__()
        if self.__alpha_estimated__:
            s = s.drop(['alpha0', 'alpha1'], axis=1)
        else:
            s = (s 
                 .assign(alpha0 = lambda col: col['alpha0'].round(2).astype(str))
                 .assign(alpha1 = lambda col: col['alpha1'].round(2).astype(str))
                 .replace({'alpha0':{'nan':na_string},
                           'alpha1':{'nan':na_string}})
                 )
            s = s.filter(['Estimates', "AIE", 'AIPE', 'AIRE (peps)',
                          'AIRE (pew)', 'alpha0', "alpha1"])
        s = s.to_string(index=False, col_space=1, na_rep=na_string,
                        formatters=[lambda x: f' {x.strip()}']*s.shape[1])
        return s
        

    def __tidy__(self, *args, **kws):
        naive = self.__tidy_collect__(self.theta_naive, estimator="Naive")
        peps  = self.__tidy_collect__(self.theta_peps, estimator="PEPS")
        theta = pd.concat([naive, peps])

        if not self.user_provided_preexposure and self.estimator in ['PEW', 'both']:
            pew_aie  = self.__tidy_collect__(self.theta_pew_aie, estimator="PEW")
            pew_aipe = self.__tidy_collect__(self.theta_pew_aipe, estimator="PEW")
            pew_aire = self.__tidy_collect__(self.theta_pew_aire, estimator="PEW")
            pew      = pd.concat([pew_aie, pew_aipe, pew_aire])
            theta    = pd.concat([theta, pew])
            
        self.theta = (
            theta
            .rename({'index' :'term',
                     'Coef.' :'estimate',
                     'P>|t|':'pvalue',
                     '[0.025':'low',
                     '0.975]':'high'},axis=1)
        )
        self.__tidy_collect_bootstrap_ci__()

        # collect BC
        self.__tidy_collect_bc__()

        # select columns
        self.theta = self.theta.filter(['term', 'estimator', 'estimate',
                                        'Std.Err.', 'low', 'high',
                                        'pvalue', 'alpha0', 'alpha1'])
       
        return None
        

    def __tidy_collect__(self, theta, estimator="", *args, **kws):
        collect = [self.exposure, self.preexposure,
                   self.reexposure, 'AIRE']
        tab = (
            theta
            .summary2()
            .tables[1]
            .reset_index(drop=False)
            .query(f"index in {collect}")
            .assign(estimator=estimator)
        )

        return tab


    def __tidy_collect_bootstrap_ci__(self):
        # PEPS
        ci_peps = pd.DataFrame({"term"      : self.theta_peps_params_labels,
                                "Std.Err."  : self.theta_peps_boot_stderr,
                                "low"       : self.theta_peps_boot_ci_low,
                                "high"      : self.theta_peps_boot_ci_high,
                                "pvalue"   : self.theta_peps_boot_pvalue,
                                'estimator' :'PEPS'
                                })
        ci = ci_peps

        # PEW
        if not self.user_provided_preexposure and self.estimator in ['PEW', 'both']:
            ci_pew = pd.DataFrame({"term"     : self.theta_pew_params_labels,
                                   "Std.Err." : self.theta_pew_boot_stderr,
                                   "low"      : self.theta_pew_boot_ci_low,
                                   "high"     : self.theta_pew_boot_ci_high,
                                   "pvalue"   : self.theta_pew_boot_pvalue,
                                   'estimator':'PEW'
                                   })
            ci = pd.concat([ci_peps, ci_pew])

        # Naive
        ci_naive = (
            self
            .theta
            .query(f"estimator=='Naive'")
            .filter(['term', 'estimator', "Std.Err.", 'low', 'high',
                     'pvalue'])
        )
        ci = pd.concat([ci, ci_naive])

        # merging
        self.theta = pd.merge(self.theta.drop(['low', 'high', 'Std.Err.',
                                               'pvalue'], axis=1),
                              ci, on=['term', 'estimator'], how='left')   

        
    def __tidy_wide__(self):
        theta = self.theta.copy()
        theta['estimate'] = theta.apply(lambda col: f'''\
        {col['estimate']:.2f} ({col['low']:.2f}, {col['high']:.2f})''', axis=1)
        l = [self.exposure, self.preexposure, self.reexposure, 'AIRE']
        tab=(
            theta
            .filter([ 'term', 'estimator', 'estimate', 'alpha0', 'alpha1'])
            .query(f"term in {l}")
            .replace({self.exposure:"AIE",
                      self.preexposure:"AIPE",
                      self.reexposure:"AIRE (peps)",
                      "AIRE":"AIRE (pew)",
                      })
            .pivot(index=['estimator', 'alpha0', 'alpha1'],
                   values='estimate', columns=['term'])
            .reset_index(drop=False)
            .rename({"estimator":"Estimates"}, axis=1)
        )
        return tab


    def __tidy_collect_bc__(self):
        # estimate
        tabe = (
            pd.DataFrame(self.theta_peps_bc)
            .filter(regex='tau.c|alpha')
            .melt(['alpha0','alpha1'], value_name='estimate',  var_name='term')
        )
        # confidence intervals
        ci = np.percentile
        tab = pd.DataFrame(self.theta_peps_bc_boot)
        alpha = 1 - self.boot_ci_level
        tabse = (
            tab
            .filter(regex='tau.c|alpha')
            .groupby(['alpha0', 'alpha1'])
            .agg(lambda col: np.std(col, axis=0))
            .reset_index(drop=False)
            .melt(['alpha0','alpha1'], value_name='Std.Err.',  var_name='term')
        )
        tabh = (
            tab
            .filter(regex='tau.c|alpha')
            .groupby(['alpha0', 'alpha1'])
            .agg(lambda col: ci(col, q=100*(1-alpha/2), axis=0))
            .reset_index(drop=False)
            .melt(['alpha0','alpha1'], value_name='high',  var_name='term')
        )
        tabl = (
            tab
            .filter(regex='tau.c|alpha')
            .groupby(['alpha0', 'alpha1'])
            .agg(lambda col: ci(col, q=100*(alpha/2), axis=0))
            .reset_index(drop=False)
            .melt(['alpha0','alpha1'], value_name='low',  var_name='term')
        )
        self.theta_peps_bc_ci = tabl.merge(tabh)

        res = (
            tabe
            .merge(tabse)
            .merge(tabl)
            .merge(tabh)
            .replace({'term':{'tauEc':self.exposure,
                              'tauPc':self.preexposure,
                              'tauRc':self.reexposure,
                              }} , regex=False, inplace=False)
            .assign(estimator='BC')
        )

        self.theta = pd.concat([self.theta, res])


    # User methods 
    # ------------
    def summary(self):
        pass


    def get_tidy_results(self, wide=False):
        tab = self.theta if not wide else self.__tidy_wide__()
        return tab

    
    def collect_coefficients(self):
        coefs = {}
        for estimator in theta['estimator'].values:
            coefs[estimator] = {term:estimate for term, estimate in
                                zip(theta['term'].values,
                                    theta['estimate'].values)}
        return coefs
        



# Parallel bootstrap won't work under current design because
#  estimates (peps, pew) are saved in the self. object.
#  Need o redesign the entire functions to make it work
#  by passing argument instead of recording them i self.

# def __ate_pew_bootstrap_parallel_run__(self, idx):
#     data = self.data.iloc[idx].copy()
#     self.__ate_pew_estimate__(data)
#     # 
#     return [self.theta_peps_params, self.theta_pew_params)


# def __ate_pew_bootstrap_parallel__(self):
#     self.theta_pew_boot = []
#     self.theta_peps_boot = []

#     ncores = int(cpu_count()/2) if not ncores else ncores
#     with Pool(ncores) as pool:

#         resamples = [np.random.choice(a=self.data.index,
#                                       size=len(self.data.index),
#                                       replace=True)
#                      for i in range(rep)]

#         # bootstrap
#         boot_stat_dist = pool.map(
#             self.__ate_pew_bootstrap_parallel_run__, resamples)


