"""Independent recurrence, scale, no-lookahead and synthetic checks for E3a."""
import json
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy import stats

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tailrisk.garch import variance_path,fit_garch,evaluate_garch,innovation_fit


class GarchChecks(unittest.TestCase):
    def test_scalar_reference_and_one_observation(self):
        x=np.array([.01,-.02,.015,-.03]);mu=.001;omega=.000002;alpha=.1;beta=.8;h0=.0001
        h=[h0]
        for previous in x[:-1]:h.append(omega+alpha*(previous-mu)**2+beta*h[-1])
        np.testing.assert_allclose(variance_path(x,mu,omega,alpha,beta,h0),h,rtol=1e-14)
        np.testing.assert_array_equal(variance_path(x[:1],mu,omega,alpha,beta,h0),[h0])

    def test_constant_variance_limit(self):
        x=np.linspace(-.04,.04,101);sigma=.02
        fit={'family':'Gaussian','parameters':{'mu':.001,'omega':sigma*sigma*.1,'alpha':0.,'beta':.9},'initial_variance':sigma*sigma}
        e=evaluate_garch(x,fit)
        np.testing.assert_allclose(e['variance'],sigma*sigma,atol=1e-16)
        np.testing.assert_allclose(e['logpdf'],stats.norm.logpdf(x,loc=.001,scale=sigma),atol=1e-12)

    def test_unit_variance_student_innovation(self):
        for df in [2.05,4.,8.,50.]:
            p=innovation_fit('StudentT',df)['parameters']
            self.assertAlmostEqual(stats.t.var(df,scale=p['scale']),1.,places=12)
        with self.assertRaises(ValueError):innovation_fit('StudentT',2.)

    def test_no_current_or_future_return_in_current_variance(self):
        x=np.linspace(-.03,.04,20);y=x.copy();y[10:]=.5
        args=(.001,1e-6,.07,.91,.0001)
        h=variance_path(x,*args);other=variance_path(y,*args)
        np.testing.assert_array_equal(h[:11],other[:11])
        self.assertNotEqual(h[11],other[11])

    def test_percent_decimal_scaling(self):
        x=np.array([.01,-.02,.003,.008]);mu=.001;w=1e-6;h0=.0001
        h=variance_path(x,mu,w,.1,.8,h0)
        hp=variance_path(x*100,mu*100,w*10000,.1,.8,h0*10000)
        np.testing.assert_allclose(hp,h*10000,rtol=1e-14)

    def test_student_density_with_jacobian(self):
        fit={'family':'StudentT','parameters':{'mu':.0005,'omega':1e-6,'alpha':.08,'beta':.9,'df':7.},'initial_variance':.0001}
        x=np.array([.01,-.03,.002,.015]);e=evaluate_garch(x,fit)
        p=fit['parameters'];expected=stats.t.logpdf(x,7.,loc=p['mu'],scale=np.sqrt(e['variance']*5/7))
        np.testing.assert_allclose(e['logpdf'],expected,atol=1e-12)

    def test_synthetic_gaussian_parameter_recovery(self):
        c=json.loads((ROOT/'configs/experiment3a.json').read_text())
        rng=np.random.default_rng(np.random.SeedSequence(c['master_seed'],spawn_key=(c['validation_stream'],0)))
        n=16000;mu=.0002;omega=2e-6;alpha=.07;beta=.90;h=omega/(1-alpha-beta)
        x=[]
        for z in rng.standard_normal(n):
            value=mu+np.sqrt(h)*z;x.append(value);h=omega+alpha*(value-mu)**2+beta*h
        fit=fit_garch(np.array(x[1000:]),'Gaussian',c);p=fit['parameters']
        self.assertLess(abs(p['mu']-mu),.0003)
        self.assertLess(abs(p['alpha']-alpha),.035)
        self.assertLess(abs(p['beta']-beta),.05)
        self.assertLess(abs(p['omega']/(1-p['alpha']-p['beta'])/(omega/(1-alpha-beta))-1),.25)


if __name__=='__main__':unittest.main()
