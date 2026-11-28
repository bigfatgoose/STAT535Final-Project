"""Univariate log-return models and stable two-dimensional copula likelihoods.

TGH is evaluated by numerical inversion of the monotone normal transform,
not the interpolated approximate likelihood of Xu & Genton (2015).
Log CDF AND log survival probabilities retain extreme observations without
clipping their probability integral transforms away from zero or one.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats


def tgh_transform(z, g, h):
    z = np.asarray(z, dtype=float)
    if h < 0:
        raise ValueError('h must be nonnegative')
    # expm1 is stable as g*z approaches zero. The exact g=0 limit is z.
    base = z if g == 0 else np.expm1(g*z)/g
    return base * np.exp(h*z*z/2)


def tgh_log_derivative(z, g, h):
    z = np.asarray(z, dtype=float)
    base = z if g == 0 else np.expm1(g*z)/g
    return h*z*z/2 + np.log(np.exp(g*z) + h*z*base)


def tgh_inverse(y, g, h, iterations=60):
    """Bracket then bisect tau(z)=y; no data-dependent truncation of y.

    For h>0 the map covers R. h=0 is handled analytically and may have a
    finite support endpoint when g != 0. Overflow is allowed ONLY while
    finding brackets; +/- infinity then provides a valid monotone bound.
    """
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).all() or h < 0:
        raise ValueError('Finite input and h >= 0 required')
    if h == 0:
        if g == 0:
            return y.copy()
        if np.any(1+g*y <= 0):
            raise ValueError('Outside h=0 TGH support')
        return np.log1p(g*y)/g
    radius = 8.0
    with np.errstate(over='ignore'):
        while tgh_transform(-radius, g, h) > y.min() or tgh_transform(radius, g, h) < y.max():
            radius *= 2
            if radius > 16384:
                raise ArithmeticError('Cannot bracket TGH inverse')
        low, high = np.full_like(y, -radius), np.full_like(y, radius)
        for _ in range(iterations):
            middle = (low+high)/2
            below = tgh_transform(middle, g, h) < y
            low = np.where(below, middle, low)
            high = np.where(below, high, middle)
    return (low+high)/2


def evaluate_margin(x, fit):
    """Return log density, log CDF, log survival, and normal-score transform."""
    x = np.asarray(x, dtype=float)
    p = fit['parameters']; family = fit['family']
    y = (x-p['loc'])/p['scale']
    if family == 'Gaussian':
        z = y
        logpdf = stats.norm.logpdf(z)-np.log(p['scale'])
        lc, ls = special.log_ndtr(z), special.log_ndtr(-z)
    elif family == 'StudentT':
        logpdf = stats.t.logpdf(y, p['df'])-np.log(p['scale'])
        lc, ls = stats.t.logcdf(y, p['df']), stats.t.logsf(y, p['df'])
        z = normal_scores(lc, ls)
    elif family == 'TukeyGH':
        z = tgh_inverse(y, p['g'], p['h'])
        logpdf = stats.norm.logpdf(z)-np.log(p['scale'])-tgh_log_derivative(z, p['g'], p['h'])
        lc, ls = special.log_ndtr(z), special.log_ndtr(-z)
    else:
        raise ValueError(family)
    if not np.isfinite(np.array([logpdf, lc, ls, z])).all():
        raise ArithmeticError('Nonfinite marginal evaluation; do not clip silently')
    return {'logpdf': logpdf, 'logcdf': lc, 'logsf': ls, 'normal_score': z}


def margin_ppf(prob, fit):
    p = fit['parameters']; family = fit['family']
    if family == 'StudentT':
        value = stats.t.ppf(prob, p['df'])
    else:
        value = special.ndtri(prob)
        if family == 'TukeyGH':
            value = tgh_transform(value, p['g'], p['h'])
    return p['loc']+p['scale']*value


def normal_scores(logcdf, logsf):
    """Compute Phi^-1(F) using the more accurate tail, including F≈1."""
    return np.where(logcdf <= logsf, special.ndtri_exp(logcdf), -special.ndtri_exp(logsf))


def student_scores(logcdf, logsf, df):
    small_log = np.minimum(logcdf, logsf)
    prob = np.exp(small_log)
    if np.any(prob == 0):
        raise ArithmeticError('Student inverse probability underflow')
    lower = special.stdtrit(df, prob)
    return np.where(logcdf <= logsf, lower, -lower)


def copula_logpdf(evaluations, family, parameters):
    """log c(u,v) = log elliptical joint density - sum marginal log density.

    rho is a latent shape/correlation parameter, not raw-return Pearson rho.
    Finite-df t copula at rho=0 is generally NOT independence.
    """
    rho = parameters['rho']; determinant = 1-rho*rho
    if determinant <= 0:
        raise ValueError('Non-positive-definite copula shape')
    if family == 'Gaussian':
        z1, z2 = [e['normal_score'] for e in evaluations]
        return -0.5*np.log(determinant) - (rho*rho*(z1*z1+z2*z2)-2*rho*z1*z2)/(2*determinant)
    df = parameters['df']
    z1, z2 = [student_scores(e['logcdf'], e['logsf'], df) for e in evaluations]
    q = (z1*z1-2*rho*z1*z2+z2*z2)/determinant
    joint = (special.gammaln((df+2)/2)-special.gammaln(df/2)-np.log(df*np.pi)
             -0.5*np.log(determinant) -(df+2)/2*np.log1p(q/df))
    return joint-stats.t.logpdf(z1, df)-stats.t.logpdf(z2, df)


def multistart(objective, starts, bounds, options):
    records, results = [], []
    for index, start in enumerate(starts):
        result = optimize.minimize(objective, start, method='L-BFGS-B', bounds=bounds, options=options)
        record = {'start_index': index, 'start': list(map(float, start)),
                  'solution': list(map(float, result.x)), 'objective_mean_nll': float(result.fun),
                  'success': bool(result.success), 'message': str(result.message),
                  'iterations': int(result.nit), 'evaluations': int(result.nfev)}
        records.append(record); results.append(result)
    successful = [r for r in results if r.success and np.isfinite(r.fun) and r.fun < 1e50]
    if not successful:
        raise RuntimeError(f'No converged optimum: {records}')
    best = min(successful, key=lambda r: r.fun)
    # A failed optimization with a materially better likelihood must be resolved.
    if min(r.fun for r in results) < best.fun-1e-7:
        raise RuntimeError(f'Failed start better than accepted optimum: {records}')
    return best, records


def fit_margin(x, family, config):
    """Constrained numerical marginal MLE under a working IID likelihood.

    Centering/scaling uses TRAINING data only. It is a numerical coordinate
    change; reported likelihood includes its Jacobian in original return units.
    Finite-variance and numerical bounds are explicit in the configuration.
    """
    x = np.asarray(x, dtype=float)
    center, unit = float(x.mean()), float(x.std(ddof=0))
    if unit <= 0:
        raise ValueError('Nondegenerate training data required')
    y = (x-center)/unit; b = config['bounds']
    if family == 'Gaussian':
        return {'family': family, 'parameters': {'loc': center, 'scale': unit}, 'k': 2,
                'estimator': 'analytic_marginal_MLE_working_IID', 'optimizer_runs': [],
                'boundary_parameters': [], 'training_n': len(x)}
    bounds = [b['location_standardized'], np.log(b['scale_standardized']).tolist()]
    if family == 'StudentT':
        bounds += [b['margin_df']]
        starts = [[0., np.log(np.sqrt((df-2)/df)), df] for df in config['student_margin_df_starts']]
        names = ['location_standardized', 'log_scale_standardized', 'df']
    else:
        bounds += [b['g'], b['h']]
        starts = [[0., np.log(.7), g, h] for g, h in config['tgh_starts']]
        names = ['location_standardized', 'log_scale_standardized', 'g', 'h']

    def objective(theta):
        a, logb = theta[:2]
        standardized = (y-a)/np.exp(logb)
        if family == 'StudentT':
            lp = stats.t.logpdf(standardized, theta[2])-logb
        else:
            z = tgh_inverse(standardized, theta[2], theta[3], config['inverse_bisections'])
            lp = stats.norm.logpdf(z)-logb-tgh_log_derivative(z, theta[2], theta[3])
        return -float(lp.mean())

    best, runs = multistart(objective, starts, bounds, config['optimizer'])
    p = {'loc': center+unit*best.x[0], 'scale': unit*np.exp(best.x[1])}
    if family == 'StudentT':
        p['df'] = best.x[2]
    else:
        p.update(g=best.x[2], h=best.x[3])
    boundary = [name for name, v, (lo, hi) in zip(names, best.x, bounds)
                if min(v-lo, hi-v) < 1e-5]
    return {'family': family, 'parameters': {k: float(v) for k, v in p.items()}, 'k': len(p),
            'estimator': 'constrained_numerical_marginal_MLE_working_IID',
            'optimizer_runs': runs, 'boundary_parameters': boundary, 'training_n': len(x)}


def fit_copula(evaluations, family, config):
    b = config['bounds']
    rho0 = float(np.clip(np.corrcoef(*[e['normal_score'] for e in evaluations])[0, 1], -.9, .9))
    if family == 'Gaussian':
        starts = [[rho0], [0.0]]; bounds = [b['rho']]; names = ['rho']
    else:
        starts = [[rho0, df] for df in config['copula_df_starts']]
        bounds = [b['rho'], b['copula_df']]; names = ['rho', 'df']
    def objective(theta):
        p = dict(zip(names, theta))
        return -float(copula_logpdf(evaluations, family, p).mean())
    best, runs = multistart(objective, starts, bounds, config['optimizer'])
    p = dict(zip(names, map(float, best.x)))
    tail = 0.0 if family == 'Gaussian' else float(2*stats.t.cdf(
        -np.sqrt((p['df']+1)*(1-p['rho'])/(1+p['rho'])), p['df']+1))
    return {'family': family, 'parameters': p, 'k': len(p), 'optimizer_runs': runs,
            'boundary_parameters': [name for name, v, (lo, hi) in zip(names, best.x, bounds)
                                    if min(v-lo, hi-v) < 1e-5],
            'lambda_lower': tail, 'lambda_upper': tail, 'estimator': 'IFM_stage_two'}


def ad_statistic(logcdf, logsf):
    order = np.argsort(logcdf)
    lc, ls = np.asarray(logcdf)[order], np.asarray(logsf)[order]
    n = len(lc); weight = 2*np.arange(1, n+1)-1
    return float(-n-np.sum(weight*(lc+ls[::-1]))/n)
