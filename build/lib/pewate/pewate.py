import statsmodels.api as sm
import numpy as np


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
        self.covars = covars
        self.data = data.copy()
        self.data_pew = data_pew.copy()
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
        self.__create_formulas__()
        self.__check_preexposure_info__()
        # 
        self.__ate_naive__()
        self.__ate_pew__()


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
        ols = sm.formula.ols
        data[self.preexposure ] = self.pe_status

        self.theta_peps_params = []
        self.theta_peps_params_labels = []

        self.theta_pew_params = []
        self.theta_pew_params_labels = []

        if self.family == 'gaussian':
            if self.estimator in ['PEPS', "both"]:
                self.theta_peps = ols(self.formula_peps, data=data,
                                      weights=self.wi_peps).fit()
                self.theta_peps_params = self.theta_peps.params
                self.theta_peps_params_labels=self.theta_peps.params.index.tolist()

            if self.estimator in ['PEW', "both"]:
                data['AIRE'] = data[self.exposure]*data[self.preexposure]
                
                self.theta_pew_aie = ols(self.formula_pew_aie,
                                         data=data,
                                         weights=self.wi_aie) .fit()
                self.theta_pew_aipe = ols(self.formula_pew_aipe,
                                          data=data,
                                          weights=self.wi_aipe).fit()
                self.theta_pew_aire = ols(self.formula_pew_aire,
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
            pDX = None
        else:
            # user provided predictive model
            if callable(self.peps_model):
                pDX = self.peps_model(self.preexposure, self.covars,
                                      data, self.data_pew)
            # package provided models
            elif self.peps_model=='logit':
                pDX = self.__peps_logit__(data)

            # neither
            else:
                print(f"Function {self.peps_model} not found!")
                sys.exit()

        self.__peps_predicted_pe_status__(pDX)


    def __peps_logit__(self, data):
        glm = sm.Logit.from_formula
        covars = " + ".join(self.covars)
        formula = f"{self.preexposure} ~ {covars}"
        self.peps_model_fit = glm(formula, data=self.data_pew).fit(
            disp=0, method='bfgs')
        pDX = self.peps_model_fit.predict(data)
        return pDX


    def __peps_predicted_pe_status__(self, pDX):
        low  = self.peps_status_rule[0] 
        high = self.peps_status_rule[1] 
        pe_status = np.array([np.nan]*len(pDX))
        pe_status[pDX <= low] = 0
        pe_status[pDX > high] = 1

        self.pDX = pDX.tolist()
        self.pe_status = pe_status
            

    # PEW 
    # ---
    def __pew__(self, data):
        if self.estimator in ['PEPS', 'both']:
            self.wi_peps = [1]*len(self.pe_status)

        if self.estimator in ['PEW', 'both']:
            self.pDXy1 = self.__pew_compute__(data, treated=True)
            self.pDXy0 = self.__pew_compute__(data, treated=False)

            pDXy1 = np.array(self.pDXy1)
            pDXy0 = np.array(self.pDXy0)
            pDX   = np.array(self.pDX)

            treated = (self.data[self.exposure]==1).astype(int)
            control = (self.data[self.exposure]==0).astype(int)

            self.wi_aire = \
                treated * (1-pDXy1)/(1-pDX) +\
                control * (1-pDXy0)/(1-pDX)

            self.wi_aie  = \
                treated *   pDXy1  / pDX +\
                control * (1-pDXy0)/(1-pDX)

            self.wi_aipe = self.wi_aire
        

    def __pew_compute__(self, data, treated):
        # user provided predictive model
        if callable(self.peps_model):
            pDXy = self.pew_model(self.outcome, self.preexposure, self.covars,
                                  data, treated)

        # package provided models
        elif self.peps_model=='logit':
            pDXy = self.__pew_logit__(data, treated)

        # neither
        else:
            print(f"Function {self.pew_model} not found!")
            sys.exit()

        return pDXy


    def __pew_logit__(self, data, treated):
        glm = sm.Logit.from_formula
        if not treated:
            data[self.exposure] = 1 - data[self.exposure]
        data[self.preexposure] = self.pe_status

        covars = " + ".join(self.covars)
        formula = (f"{self.preexposure} ~ {covars} + " +
                   f"{self.outcome} + {self.exposure}")
        
        self.pew_model_fit = glm(formula, data=data,).fit(disp=0,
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
        self.formula_pew_aie  = f"{self.outcome} ~{self.exposure}   +{covars}"
        self.formula_pew_aipe = f"{self.outcome} ~{self.preexposure}+{covars}"
        self.formula_pew_aire = f"{self.outcome} ~AIRE+{covars}"
    
        return None


    def __check_preexposure_info__(self):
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



    # Main methods
    # ------------
    def __repr__(self):
        print(self)
        return ""


    def __str__(self):
        s = f'''
        Pre-exposure Weighted Average Treatment Effect estimation
        
        Naive estimator: {self.formula_naive}
        '''
        return s



    def collect_coefficients(self):
        pass
        
