import statsmodels.api as sm
import numpy as np
import pandas as pd
from textwrap import dedent
import re


class ate():
    
    def __init__(self,
                 outcome, exposure, preexposure, covars,
                 data, data_pew=None, family='gaussian', boot=600,
                 estimator='PEPS',
                 ## 
                 peps_model='logit', peps_status_rule=[.5, .5],
                 pew_model='logit', 
                 ## 
                 alpha=None, alpha_model='CV',
                 tau_R=None, tau_P=None,
                 ## 
                 NAs='omit', *args, **kws):
        '''


        Input
	-----

        Output
	------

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
        self.covars = covars
        self.data = data.copy()
        if isinstance(data_pew, pd.DataFrame):
            self.data_pew = data_pew.copy()
        else:
            self.data_pew = None
        self.family = family
        self.boot = boot
        self.peps_model = peps_model
        self.pew_model = pew_model
        self.peps_status_rule = peps_status_rule
        self.alpha = alpha
        self.alpha_model = alpha_model
        self.tau_R = tau_R
        self.tau_P = tau_P
        self.estimator = estimator
        # 
        self.__preexposure_info__()
        self.__input_check__()
        if not self.__check_input_msg__:
            self.__create_formulas__()
            self.__ate_naive__()
            self.__ate_pew__()
            self.__tidy__()
        


    # Estimation 
    # ----------
    def __ate_naive__(self):
        if self.family == 'gaussian':
            self.theta_naive = sm.formula.ols(self.formula_naive,
                                              data=self.data).fit()

        return None


    def __ate_pew__(self):
        # bootstrapping
        self.__ate_boot_stderr__()

        # Run estimation with full data (must be after bootstrap
        # because it saves the results
        data = self.__get_data__(bootstrapping=False)
        self.__peps__(data)
        self.__pew__(data)
        self.__ate_pew_estimate__(data)

   
    def __ate_pew_estimate__(self, data):
        ols = sm.OLS.from_formula
        wls = sm.WLS.from_formula
        data[self.preexposure] = self.pe_status

        self.theta_peps_params = []
        self.theta_peps_params_labels = []

        self.theta_pew_params = []
        self.theta_pew_params_labels = []

        if self.family == 'gaussian':
            if self.estimator in ['PEPS', "both"]:
                self.theta_peps = ols(self.formula_peps, data=data).fit()
                self.theta_peps_params = self.theta_peps.params
                self.theta_peps_params_labels=self.theta_peps.params.index.tolist()

            if self.estimator in ['PEW', "both"] and not self.user_provided_preexposure:
                data['AIRE'] = data[self.exposure]*data[self.preexposure]

                self.theta_pew_aie = wls(self.formula_pew_aie,
                                         data=data,
                                         weights=self.wi_aie) .fit()
                self.theta_pew_aipe = wls(self.formula_pew_aipe,
                                          data=data,
                                          weights=self.wi_aipe).fit()
                self.theta_pew_aire = wls(self.formula_pew_aire,
                                          data=data,
                                          weights=self.wi_aire).fit()
                self.theta_pew_params = np.array([self.theta_pew_aie.params[self.exposure],
                                                  self.theta_pew_aipe.params[self.preexposure],
                                                  self.theta_pew_aire.params['AIRE']])
                # self.theta_pew_params_labels=['AIE', 'AIPE', 'AIRE']
                self.theta_pew_params_labels=[self.exposure, self.preexposure, 'AIRE']


    def __ate_boot_stderr__(self):
        self.theta_pew_boot = []
        self.theta_peps_boot = []
        for i in range(self.boot):
            data = self.__get_data__(bootstrapping=True)
            self.__peps__(data)
            self.__pew__(data)
            self.__ate_pew_estimate__(data)
            # 
            self.theta_peps_boot.append(self.theta_peps_params)
            self.theta_pew_boot.append(self.theta_pew_params)

        if self.estimator in ['PEPS', 'both']:
            self.theta_peps_boot        = np.array(self.theta_peps_boot)
            self.theta_peps_boot_stderr = np.std(  self.theta_peps_boot, axis=0)
        if self.estimator in ['PEW', 'both']:
            self.theta_pew_boot        = np.array(self.theta_pew_boot)
            self.theta_pew_boot_stderr = np.std(  self.theta_pew_boot, axis=0)


    # Peps 
    # ----
    def __peps__(self, data):
        if self.user_provided_preexposure:
            self.pDX = self.data[self.preexposure]

        elif callable(self.peps_model):
            self.pDX = self.__peps_user__(data)

        elif self.peps_model=='logit':
            self.pDX = self.__peps_logit__(data)

        else:
            print(f"\nNote: Function {self.pew_model} not found.! Using default.\n")
            self.pDX = self.__peps_logit__(data)

        # pre-exposure status indicator (1=pre-treated, 0=not)
        low  = self.peps_status_rule[0] 
        high = self.peps_status_rule[1] 
        pe_status = np.array([np.nan]*len(self.pDX))
        pe_status[self.pDX <= low] = 0
        pe_status[self.pDX > high] = 1
        self.pe_status = pe_status

    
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


    # PEW 
    # ---
    def __pew__(self, data):
        if self.estimator in ['PEPS', 'both'] or self.user_provided_preexposure:
            self.wi_peps = [1]*len(self.pe_status)

        if self.estimator in ['PEW', 'both'] and not self.user_provided_preexposure:
            self.pDXy1 = self.__pew_pDXy_dispatcher__(data, treated=True)
            self.pDXy0 = self.__pew_pDXy_dispatcher__(data, treated=False)

            pDXy1 = np.array(self.pDXy1)
            pDXy0 = np.array(self.pDXy0)
            pDX   = np.array(self.pDX)

            treated = (self.data[self.exposure]==1).astype(int)
            control = (self.data[self.exposure]==0).astype(int)

            # Pre-exposure weights (PEW)
            self.wi_aire = \
                treated * ((1-pDXy1)/(1-pDX)) +\
                control * ((1-pDXy0)/(1-pDX))

            self.wi_aie  = \
                treated *   (pDXy1  / pDX) +\
                control * ((1-pDXy0)/(1-pDX))

            self.wi_aipe = self.wi_aire
        

    def __pew_pDXy_dispatcher__(self, data, treated):
        # user provided predictive model
        if callable(self.peps_model):
            pDXy = self.__pew_pDXy_user__(data, treated)

        # package provided models
        elif self.peps_model=='logit':
            pDXy = self.__pew_pDXy_logit__(data, treated)

        # neither
        else:
            print(f"\nNote: Function {self.pew_model} not found.! Using default.\n")
            pDXy = self.__pew_pDXy_logit__(data, treated)

        return pDXy


    def __pew_pDXy_user__(self, data, treated):
        return self.pew_model(self.outcome, self.preexposure, self.covars,
                              data, treated)
        

    def __pew_pDXy_logit__(self, data, treated):
        glm = sm.Logit.from_formula
        # if not treated:
        #     data[self.exposure] = 1 - data[self.exposure]
        data[self.preexposure] = self.pe_status

        covars = " + ".join(self.covars)
        if treated:
            formula = (f"{self.preexposure} ~ {covars} + " +
                       f"{self.outcome} + {self.exposure}")
        else:
            formula = (f"{self.preexposure} ~ {covars} + " +
                       f"{self.outcome} + I(1-{self.exposure})")
        
        self.pew_model_fit = glm(formula, data=data).fit(disp=0,
                                                         method='bfgs')
        pDXy = self.pew_model_fit.predict(data).tolist()
        return pDXy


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
        self.formula_pew_aie  = f"{self.outcome} ~ {self.exposure}    + {covars}"
        self.formula_pew_aipe = f"{self.outcome} ~ {self.preexposure} + {covars}"
        self.formula_pew_aire = f"{self.outcome} ~ AIRE + {covars}"
    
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
    def __repr__(self):
        print(self)
        return ''


    def __str__(self):
        if not self.__check_input_msg__:
            s = f'''
            ===================================================================
            Pre-exposure Weighted Average Treatment Effect (PEW-ATE) estimation

            Formula PEPS: {self.formula_peps}
            Formula PEW : {self.formula_pew_aie}
            Bootstrap   : {self.boot}
            '''
            print(dedent(s))
            s = self.__tidy_wide__()
            s = s.to_string(index=False, col_space=1, na_rep= '---',
                            formatters=[lambda x: f' {x.strip()}']*s.shape[1]
                            )
            print(s)
            print("===================================================================")
        else:
            print("No estimation performed.")
            print(dedent(self.__check_input_msg__))
        return ''


    def __tidy__(self, *args, **kws):
        naive = self.__tidy_collect__(self.theta_naive, estimator="Naive")
        peps  = self.__tidy_collect__(self.theta_peps, estimator="PEPS")
        theta = pd.concat([naive, peps])

        if not self.user_provided_preexposure:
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

        
    def __tidy_wide__(self):
        theta = self.theta.copy()
        theta['estimate'] = theta.apply(lambda col: f'''\
        {col['estimate']:.2f} ({col['low']:.2f}, {col['high']:.2f})''', axis=1)
        l = [self.exposure, self.preexposure, self.reexposure, 'AIRE']
        tab=(
            theta
            .filter([ 'term', 'estimator', 'estimate'])
            .query(f"term in {l}")
            .replace({self.exposure:"AIE",
                      self.preexposure:"AIPE",
                      self.reexposure:"AIRE (peps)",
                      "AIRE":"AIRE (pew)",
                      })
            .pivot(index='estimator', values='estimate', columns=['term'])
            .reset_index(drop=False)
            .rename({"estimator":"Estimates"}, axis=1)
        )
        return tab


    def __input_check__(self):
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

    
    # User methods 
    # ------------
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
        

