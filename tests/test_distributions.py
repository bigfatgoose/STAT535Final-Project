"""Analytic limits and independent numerical references for E2."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special, stats
from statsmodels.distributions.copula.api import GaussianCopula, StudentTCopula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from tailrisk.distributions import (ad_statistic, copula_logpdf, evaluate_margin,
    fit_copula, fit_margin, margin_ppf, tgh_inverse, tgh_log_derivative, tgh_transform)
from tailrisk.experiment2 import finite_tail_probability


class DistributionChecks(unittest.TestCase):
    def test_normal_limit(self):
        x = np.linspace(-8, 8, 51)
        fit = {'family': 'TukeyGH', 'parameters': {'loc': .4, 'scale': 1.2, 'g': 0., 'h': 0.}}
        e = evaluate_margin(x, fit)
        np.testing.assert_allclose(e['logpdf'], stats.norm.logpdf(x, loc=.4, scale=1.2), atol=1e-13)
        np.testing.assert_array_equal(tgh_inverse(x, 0., 0.), x)

    def test_h_zero_support_and_inverse(self):
        for g in [-.5, .5]:
            z = np.linspace(-4, 4, 29)
            np.testing.assert_allclose(tgh_inverse(tgh_transform(z, g, 0.), g, 0.), z, atol=1e-13)
        with self.assertRaises(ValueError):
            tgh_inverse(np.array([-3.]), .5, 0.)

    def test_inverse_against_independent_brent(self):
        for g, h in [(0., .2), (-.25, .1), (.3, .4), (-1., .0001)]:
            for y in [-40., -2., -.001, 0., 1., 20.]:
                # Scalar function uses ordinary exp, independent of production expm1.
                def transform(z):
                    base = z if g == 0 else (np.exp(g*z)-1)/g
                    return base*np.exp(h*z*z/2)
                radius = 8.
                while transform(-radius) > y or transform(radius) < y:
                    radius *= 2
                reference = optimize.brentq(lambda z: transform(z)-y, -radius, radius, xtol=1e-12)
                self.assertAlmostEqual(float(tgh_inverse(np.array([y]), g, h)[0]), reference, places=9)

    def test_derivative_and_monotonicity(self):
        z = np.linspace(-4, 4, 101); g, h = -.2, .18; step = 1e-5
        finite = (tgh_transform(z+step, g, h)-tgh_transform(z-step, g, h))/(2*step)
        derivative = np.exp(tgh_log_derivative(z, g, h))
        self.assertTrue(np.all(derivative > 0))
        np.testing.assert_allclose(derivative, finite, rtol=1e-8)

    def test_density_normalization_in_observation_space(self):
        fit = {'family': 'TukeyGH', 'parameters': {'loc': 0., 'scale': 1., 'g': -.2, 'h': .23}}
        f = lambda x: float(np.exp(evaluate_margin(np.array([x]), fit)['logpdf'][0]))
        total, error = integrate.quad(f, -np.inf, np.inf, epsabs=1e-8, limit=150)
        self.assertAlmostEqual(total, 1., places=7)
        self.assertLess(error, 1e-7)

    def test_quantile_cdf_roundtrip(self):
        q = np.array([1e-10, .001, .05, .5, .95, .999, 1-1e-10])
        fits = [{'family': 'Gaussian', 'parameters': {'loc': -.01, 'scale': .02}},
                {'family': 'StudentT', 'parameters': {'loc': -.01, 'scale': .02, 'df': 3.}},
                {'family': 'TukeyGH', 'parameters': {'loc': -.01, 'scale': .02, 'g': -.1, 'h': .2}}]
        for fit in fits:
            e = evaluate_margin(margin_ppf(q, fit), fit)
            np.testing.assert_allclose(e['logcdf'], np.log(q), atol=2e-8)
            np.testing.assert_allclose(e['logsf'], np.log1p(-q), atol=2e-8)

    def test_extreme_probabilities_not_clipped(self):
        x = np.array([-20., 10.]); fit = {'family': 'Gaussian', 'parameters': {'loc': 0., 'scale': 1.}}
        e = evaluate_margin(x, fit)
        self.assertTrue(np.all(np.isfinite(e['logsf'])))
        self.assertLess(e['logcdf'][0], -200)
        self.assertLess(e['logsf'][1], -50)
        np.testing.assert_array_equal(e['normal_score'], x)
        self.assertTrue(np.isfinite(copula_logpdf([e, e], 'StudentT', {'rho': .5, 'df': 5.})).all())

    def test_copula_reference_densities(self):
        u = np.array([[.01, .02], [.2, .8], [.5, .5], [.999, .98]])
        ev = [{'logcdf': np.log(u[:, j]), 'logsf': np.log1p(-u[:, j]),
               'normal_score': special.ndtri(u[:, j])} for j in range(2)]
        for family, reference, p in [('Gaussian', GaussianCopula(corr=.6), {'rho': .6}),
                                     ('StudentT', StudentTCopula(corr=.6, df=5.), {'rho': .6, 'df': 5.})]:
            np.testing.assert_allclose(copula_logpdf(ev, family, p), reference.logpdf(u), atol=1e-10)

    def test_independence_and_t_dependence_at_zero_rho(self):
        u = np.array([.01, .2, .8]); e = {'logcdf': np.log(u), 'logsf': np.log1p(-u), 'normal_score': special.ndtri(u)}
        np.testing.assert_array_equal(copula_logpdf([e, e], 'Gaussian', {'rho': 0.}), np.zeros(3))
        self.assertGreater(abs(copula_logpdf([e, e], 'StudentT', {'rho': 0., 'df': 4.})[0]), .1)
        finite, _ = finite_tail_probability(.05, {'family': 'Gaussian', 'parameters': {'rho': 0.}})
        self.assertAlmostEqual(finite, .05, places=10)

    def test_ad_manual_formula(self):
        u = np.array([.1, .4, .7, .9]); n = len(u)
        expected = -n-sum((2*i-1)*(np.log(u[i-1])+np.log(1-u[n-i])) for i in range(1, n+1))/n
        self.assertAlmostEqual(ad_statistic(np.log(u), np.log1p(-u)), expected, places=12)

    def test_synthetic_parameter_recovery(self):
        c = json.loads((ROOT/'configs/experiment2.json').read_text())
        seed = np.random.SeedSequence(c['master_seed'], spawn_key=(c['validation_stream'],))
        streams = [np.random.default_rng(s) for s in seed.spawn(3)]
        true = {'family': 'TukeyGH', 'parameters': {'loc': .2, 'scale': 1.1, 'g': -.15, 'h': .15}}
        x = .2+1.1*tgh_transform(streams[0].standard_normal(5000), -.15, .15)
        p = fit_margin(x, 'TukeyGH', c)['parameters']
        np.testing.assert_allclose([p['loc'], p['scale'], p['g'], p['h']], [.2, 1.1, -.15, .15], atol=.12)
        sample = .2+1.1*streams[1].standard_t(6., 7000)
        p = fit_margin(sample, 'StudentT', c)['parameters']
        self.assertLess(abs(p['df']-6.), 2.)
        np.testing.assert_allclose([p['loc'], p['scale']], [.2, 1.1], atol=.12)
        rng = streams[2]; z = rng.standard_normal((6000, 2)); z[:, 1] = .6*z[:, 0]+.8*z[:, 1]
        latent = z/np.sqrt(rng.chisquare(5., 6000)[:, None]/5.)
        ev = [{'logcdf': stats.t.logcdf(latent[:, j], 5.), 'logsf': stats.t.logsf(latent[:, j], 5.),
               'normal_score': special.ndtri(stats.t.cdf(latent[:, j], 5.))} for j in range(2)]
        p = fit_copula(ev, 'StudentT', c)['parameters']
        self.assertLess(abs(p['rho']-.6), .05)
        self.assertLess(abs(p['df']-5.), 1.5)


if __name__ == '__main__':
    unittest.main()
