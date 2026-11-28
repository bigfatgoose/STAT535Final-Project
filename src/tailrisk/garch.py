"""Transparent GARCH(1,1), conditional Gaussian or unit-variance t errors.

Returns are decimals in the public interface. Optimization uses percent units
for conditioning. Initial variance is fixed using training data only.
"""
from __future__ import annotations
import numpy as np
from scipy import optimize, signal, stats
from .distributions import evaluate_margin


def variance_path(y, mu, omega, alpha, beta, initial_variance):
    """h[0]=h0; h[t]=omega+alpha*(y[t-1]-mu)^2+beta*h[t-1].

    scipy.signal.lfilter implements the linear recurrence in C. The initial
    state beta*h0 contributes to the first filtered observation h[1].
    h[t] does not use y[t], essential for honest one-step evaluation.
    """
    y = np.asarray(y, float)
    if initial_variance <= 0 or omega <= 0 or min(alpha, beta) < 0:
        raise ValueError('Invalid GARCH variance parameters')
    if len(y) == 0:
        raise ValueError('Empty series')
    if len(y) == 1:
        return np.array([float(initial_variance)])
    forcing = omega+alpha*(y[:-1]-mu)**2
    rest, _ = signal.lfilter([1.0], [1.0, -beta], forcing, zi=[beta*initial_variance])
    h = np.r_[initial_variance, rest]
    if not np.isfinite(h).all() or np.any(h <= 0):
        raise ArithmeticError('Invalid conditional variances')
    return h


def innovation_fit(family, df=None):
    """Standardize Student-t to variance one; its usual scale is NOT one."""
    p = {'loc': 0.0, 'scale': 1.0}
    if family == 'StudentT':
        if df <= 2:
            raise ValueError('Unit-variance t requires df>2')
        p.update(scale=float(np.sqrt((df-2)/df)), df=float(df))
    return {'family': family, 'parameters': p}


def evaluate_garch(x, fit):
    p = fit['parameters']; x = np.asarray(x, float)
    h = variance_path(x, p['mu'], p['omega'], p['alpha'], p['beta'], fit['initial_variance'])
    z = (x-p['mu'])/np.sqrt(h)
    e = evaluate_margin(z, innovation_fit(fit['family'], p.get('df')))
    # Change of variables from innovation density to decimal-return density.
    e['logpdf'] = e['logpdf']-0.5*np.log(h)
    return {'variance': h, 'residual': z, **e}


def fit_garch(x_train, family, config):
    x_train = np.asarray(x_train, float)
    scale = config['return_scale_for_optimization']; y = scale*x_train
    h0 = float(y.var(ddof=0)); b = config['bounds']; persistence_limit = config['max_persistence']
    bounds = [b['mu_percent'], np.log(b['omega_percent_squared']).tolist(), b['alpha'], b['beta']]
    names = ['mu_percent', 'log_omega_percent_squared', 'alpha', 'beta']
    if family == 'StudentT':
        bounds.append(b['df']); names.append('df')
    def objective(theta):
        mu, logw, alpha, beta = theta[:4]
        h = variance_path(y, mu, np.exp(logw), alpha, beta, h0)
        z = (y-mu)/np.sqrt(h)
        if family == 'Gaussian':
            lp = stats.norm.logpdf(z)
        else:
            df = theta[4]; s = np.sqrt((df-2)/df)
            lp = stats.t.logpdf(z/s, df)-np.log(s)
        return float(np.mean(-lp+.5*np.log(h)))
    records, results = [], []
    for i, (alpha, beta) in enumerate(config['garch_starts']):
        start = [float(y.mean()), np.log(h0*(1-alpha-beta)), alpha, beta]
        if family == 'StudentT':
            start.append(config['starting_df'])
        result = optimize.minimize(objective, start, method='SLSQP', bounds=bounds,
            constraints=[{'type': 'ineq', 'fun': lambda t: persistence_limit-t[2]-t[3]}], options=config['optimizer'])
        records.append({'start_index': i, 'start': start, 'solution': result.x.tolist(),
                        'success': bool(result.success), 'message': str(result.message),
                        'mean_nll_percent_units': float(result.fun), 'iterations': int(result.nit)})
        results.append(result)
    successful = [r for r in results if r.success and np.isfinite(r.fun) and r.x[2]+r.x[3] <= persistence_limit+1e-9]
    if not successful:
        raise RuntimeError(f'No converged GARCH fit: {records}')
    best = min(successful, key=lambda r:r.fun)
    if min(r.fun for r in results) < best.fun-1e-7:
        raise RuntimeError('Unresolved failed optimization with better likelihood')
    p = {'mu': float(best.x[0]/scale), 'omega': float(np.exp(best.x[1])/scale**2),
         'alpha': float(best.x[2]), 'beta': float(best.x[3])}
    if family == 'StudentT':
        p['df'] = float(best.x[4])
    active = [name for name, v, (lo, hi) in zip(names, best.x, bounds) if min(v-lo, hi-v) < 1e-5]
    if persistence_limit-p['alpha']-p['beta'] < 1e-5:
        active.append('persistence_upper_bound')
    return {'family': family, 'parameters': p, 'initial_variance': h0/scale**2,
            'training_n': len(y), 'optimizer_runs': records, 'boundary_parameters': active,
            'persistence': p['alpha']+p['beta'], 'k': len(p),
            'estimator': 'conditional_marginal_MLE_fixed_training_initial_variance'}
