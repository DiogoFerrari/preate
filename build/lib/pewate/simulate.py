import numpy as np
import pandas as pd
from numpy.random import uniform as runif
from numpy.random import normal as rnorm
from numpy.random import choice as rsample
from scipy.special import expit as invlogit
from numpy.random import multivariate_normal as rmvnorm
from textwrap import dedent
import statsmodels.api as sm


class data():
    
    def __init__(self, *args, **kws):
        '''
        Simulate pre-exposure data with misclassified pre-exposure
        variable

        Input
	-----
        n     an integer with sample size. Default 1500.

        k     an integer with the number of adjustment variables.
              Default 3.

        tau   a dict with the values of exposure, pre-exposure and
              re-exposure effects to use in the data generating
              process. Dict keys must be tau.aie (exposure effect),
              tau.aipe (pre-exposure effect), and gamma (re-expo-
              sure-exosure interaction effect). Values must be numbers.
              If None, it is randomly generated.
             

        alpha a dict with the misclassification probabilities for
              false negative (alpha1) and false positive (alpha0).
              Keys must be alpha0 and alpha1 and values must be
              numbers
              If None, it is randomly generated.

	beta, zeta lists with four numbers representing the coeffi-
                   cients of the adjustment variables for exposure
                   (beta) and predicted pre-exposure (zeta).
                   If None, they are randomly generated.

        Output
	------
        An a 'simulate' object containing two pandas DataFrames, one
        for experimental data (dfexp) and one with the PEW data (dfpew).
        The parameters are recorded in a property 'parameters' of the
        returning object.

        Details
        -------
        Exposure is assumed random, so pi2 (probability of exposure)
        is set to 1/2.
        
        '''
        self.parameters = self.__generate_parameters__(*args, **kws)
        self.data       = self.__generate_data__(*args, **kws)
        self.__generate_misclassification__()
    
    
    def __generate_parameters__(self, *args, **kws):
        '''
        Collect parameters

        '''
        n = kws.get("n", 1500) # sample size
        npeps = kws.get("npeps", None)
        k = kws.get("k", 3)    # adjustment variables
        sd = kws.get("sd", 1)

        tau = kws.get("tau", False) 
        if not tau:
            tau = {'aie'  : runif(-2, 2, 1)[0],
                   'aipe' : runif(-2, 2, 1)[0],
                   'gamma': runif(-2, 2, 1)[0]}
        tau['aire'] = tau['gamma'] + tau['aie'] + tau['aipe']

        alpha = kws.get("alpha", False) 
        if not alpha:
            # we need to ensure alpha0 + alpha1 < 1; .6 is arbitrary
            alpha0=float(runif(0, .6, 1))
            alpha = {"alpha0" : alpha0,
                     "alpha1" : runif(0, 1-alpha0, 1)[0]}

        beta = kws.get("beta", False)
        if not beta:
            beta = kws.get("beta", runif(-1, 1, k+1))
            beta =  {f"{k}":v for k, v in enumerate(beta)}

        zeta = kws.get("zeta", False)
        if not zeta:
            zeta = kws.get("zeta", runif(-1, 1, k+1))
            zeta =  {f"{k}":v for k, v in enumerate(zeta)}

        return {"tau":tau, 'alpha':alpha, 'beta': beta, 'zeta':zeta,
                "n":n, "k":k, 'sd':sd, 'npeps':npeps}

            
    def __generate_data__(self, *args, **kws):
        # parameters
        n = self.parameters['n']
        npeps = self.parameters['npeps']
        k = self.parameters['k']
        beta = np.array([*self.parameters['beta'].values()]).reshape(k+1, 1)
        zeta = np.array([*self.parameters['zeta'].values()]).reshape(k+1, 1)
        tau = self.parameters['tau']
        sd = self.parameters['sd']
        
        x0 = np.ones(n)
        mu = [0]*k
        Sigma = np.identity(k)
        X = rmvnorm(size=n, mean=mu, cov=Sigma)
        X = np.column_stack([x0, X])

        pi2 = 1/2
        d2  = rsample(a=[0, 1], p=[1-pi2, pi2], size=n)
        d2  = np.array(d2).reshape(n, 1)

        eta = np.dot(X, zeta)
        pi1 = invlogit(eta)
        pi1 = pi1.flatten().tolist()
        d1  = [int(rsample(a=[0, 1], size=1, p=[1-pi, pi])) for pi in pi1]
        d1  = np.array(d1).reshape(n, 1)

        # outcome
        e = rnorm(size=n, loc=0, scale=sd).reshape(n, 1)
        y = d2*tau['aie'] + d1*tau['aipe'] + d1*d2*tau['gamma'] +\
            np.dot(X, beta) + e

        # experiment data
        X = pd.DataFrame(X[:,1:], columns=[f'x{k}' for k in range(1, k+1)])
        D = pd.DataFrame({'y'    :  y.flatten().tolist(),
                          'd2'   : d2.flatten().tolist(),
                          'd1true':d1.flatten().tolist()})
        dfexp = pd.concat([X, D], axis=1)

        # PEW data
        if npeps is not None:
            replace = True if n<npeps else False
            idx = X.sample(npeps, replace=replace).index
        else:
            idx = X.sample(frac=.8, replace=False).index
        dfpew = X.iloc[idx]
        dfpew = dfpew.assign(d1 = d1.flatten()[idx])

        return {'exp': dfexp, 'pew': dfpew}


    def __generate_misclassification__(self, *args, **kws):
        # misclassification
        def pu(d1):
            alpha0 = self.parameters['alpha']['alpha0']
            alpha1 = self.parameters['alpha']['alpha1']
            # 
            pu_minus_one = alpha1*d1
            pu_zero      = (1 - alpha0) * (1 - d1) + (1 - alpha1) * d1
            pu_one       = alpha0 * (1 - d1)
            # 
            return [pu_minus_one, pu_zero, pu_one]

        d1 = self.data["exp"]["d1true"]
        u = np.array([rsample([-1, 0, 1], p=pu(d1), size=1) for d1 in d1])

        d1 = d1.array.reshape(self.parameters['n'], 1) 
        u  = u.reshape(self.parameters['n'], 1)

        d1hat = np.add(d1, u)

        self.data['exp']['d1hat'] = d1hat


    # Describe
    # --------
    def __describe__(self):
        # each func returns a list of dict with par, true, data
        info = []
        info += self.__check_alpha__()
        info += self.__check_pi1__()
        info += self.__check_pi1m_vs_pi1__()

        s = f"{'Param.':5s}    {'True':5s}   {'Data':4s}\n"
        for parameter in info:
            for i, (k, v) in enumerate(parameter.items()):
                if i==0:
                    s += f"{v:8s}  "
                else:
                    s += f"{v:.4f}  "
            s += '\n'
        return s


    def __check_pi1__(self):
        pi1 = self.get_pi1().mean()
        pi1hat = self.data['exp']['d1true'].mean()

        info = [{'par':"pi1", 'true':pi1, "data":pi1hat}]
        return info


    def __check_pi1m_vs_pi1__(self):
        pi1m_data = self.data['exp']['d1hat'].mean()

        alpha0 = self.parameters['alpha']['alpha0']
        alpha1 = self.parameters['alpha']['alpha1']
        pi1_true = self.get_pi1().mean()

        pi1m_formula = pi1_true*(1-alpha0-alpha1) + alpha0

        info = [{'par':"pi1m", 'true':pi1m_formula, "data":pi1m_data}]
        return info


    def __check_alpha__(self):
        alpha0_true = self.parameters['alpha']['alpha0']
        alpha1_true = self.parameters['alpha']['alpha1']

        p = pd.crosstab(self.data['exp'].d1true, self.data['exp'].d1hat,
                        normalize='index')
        alpha0_data = p[1][0]
        alpha1_data = p[0][1]

        info = [
            {"par":'alpha0', 'true':alpha0_true, "data":alpha0_data},
            {"par":'alpha1', 'true':alpha1_true, "data":alpha1_data},
        ]
        return info

    
    # basic methods 
    # -------------
    def __repr__(self):
        #
        s = f'''\
        ==============================================================
        Experimental data
        -----------------
        - Variables: {self.data['exp'].columns.values.tolist()}
        - Observations: {self.data['exp'].shape[0]}

        PEW data
        --------
        - Variables: {self.data['pew'].columns.values.tolist()}
        - Observations: {self.data['pew'].shape[0]}

        Parameters
        ----------
        tau:
        {self.__repr_parameters__('tau')}
        beta:
        {self.__repr_parameters__('beta')}
        zeta:
        {self.__repr_parameters__('zeta')}

        Data vs True
        ------------'''
        print(dedent(s))
        print(self.__describe__())
        print("==============================================================")
        return ""


    def __repr_parameters__(self, parameter):
        s=""
        for p, v in self.parameters[parameter].items():
            s = s + f"{p} = {round(v, 2)}; "
        return s


    # User methods 
    # ------------
    def get_pi1(self):
        n = self.parameters['n']
        k = self.parameters['k']
        X = np.matrix(self.data['exp'].filter(regex="^x"))
        X = np.column_stack([np.ones(n), X])
        zeta = [*self.parameters['zeta'].values()]
        zeta = np.matrix(zeta).transpose()

        eta = np.dot(X, zeta)
        pi1 = invlogit(eta)

        return pi1
        

    def tidy(self, wide=True):
        res={}
        for parameter, values  in self.parameters.items():

            if parameter in ['alpha', 'tau']:
                for par, value in values.items():
                    res[par] = [value]

            elif parameter in ['beta', 'zeta']:
                for i, value in values.items():
                    res[f"{parameter}{i}"] = value

        res=pd.DataFrame(res)
        if wide:
            res=res.melt(value_vars=res.columns,
                         value_name="true", var_name='parameter')
        return res


    def compute_error(self, estimates, estimates_external=None,
                      wide=False):
        '''
        Compute difference between the estimation and true value

        Input
        -----
        estimates  a pewate object returned bu the function ate()

        estimates_esternal a pandas DataFrame whose column names
                           are the same as in the one returned by
                           the method tidy() of the
                           object returned by the method ate()


        '''
        # ate_aie = (
        #     self.tidy()  
        #     .query(f"parameter=='tau_aie'")
        #     .replace({"tau_aie":estimates.exposure})
        # )
        res = estimates.tidy().drop(['alpha0', 'alpha1'], axis=1)


        # merge true
        true = self.tidy().replace({'aie'  :"AIE",
                                    'aipe' :"AIPE",
                                    'aire' :"AIRE",
                                    'gamma':"gamma"})
        res = res.merge(true, how='left', on=['parameter'] )

        # merge external estimate if provided
        if isinstance(estimates_external, pd.DataFrame):
            ext = estimates_external.merge(true, how='left', on=['parameter'])
            res = pd.concat([res, ext])

        # compute error
        res = res.assign(error = lambda col:  col['estimate'] - col['true'])

        # alpha 
        # -----
        if not estimates.__preexposure_provided__ and \
           isinstance(estimates.data_pew, pd.DataFrame):
            glm = sm.Logit.from_formula
            # Manual check (alpha truly produced during the estimation)
            covars = " + ".join(estimates.covars)
            formula = f"{estimates.preexposure} ~ {covars}"
            peps = glm(formula, data=estimates.data_pew)\
                .fit(disp=0, method='bfgs')
            pred = peps.predict(estimates.data)
            d1hat= (pred > .5).astype(int).values
            d1   = estimates.data['d1true'].values
            #
            alpha0_true = (d1hat[d1==0]==1).mean()
            alpha1_true = (d1hat[d1==1]==0).mean()
            alpha_true  = pd.DataFrame({"alpha0":alpha0_true,
                                        "alpha1":alpha1_true},
                                       index=[0]).melt(value_name='true',
                                                       var_name='parameter')

            alpha  = (
                pd.DataFrame({
                    'parameter' : {'alpha0':'alpha0', "alpha1":'alpha1'},
                    'estimate'  : {k:np.mean(x) for k, x  in estimates.alpha.items()},
                    'se'        : {k:np.std(x) for k, x  in estimates.alpha.items()},
                    'low'       : {k:np.percentile(x, q=2.5, axis=0)
                                   for k, x  in estimates.alpha.items()},
                    'high'      : {k:np.percentile(x, q=97.5, axis=0)
                                   for k, x  in estimates.alpha.items()},
                })
                .merge(alpha_true)
                .assign(error = lambda col: col['estimate'] - col['true'])
            )
            res = pd.concat([res, alpha]).reset_index(drop=True)

        # coverage
        # --------
        res = res.assign(coverage = lambda col:
                         [int(low < true < high)
                          for low, true, high
                          in zip(col['low'], col['true'], col['high'])])

        if wide:
            n = res.shape[0] 
            true_wide = self.tidy(False)
            true_wide  = true_wide.iloc[[0]*n].reset_index(drop=True)
            res = res.reset_index(drop=True)
            res = pd.concat([res, true_wide], axis=1)

        return res
    
