"""Independent raw-data, density, optimizer, score and environment checks."""
import csv
import json
import math
import subprocess
import sys
import warnings
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, optimize, special, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from tailrisk.audit import sha256, verify_inputs
from tailrisk.distributions import evaluate_margin, tgh_transform


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def reference_margin(x, fit):
    """Independent scalar Brent roots and Jacobian for every actual TGH value."""
    p = fit['parameters']; y = (x-p['loc'])/p['scale']
    if fit['family'] == 'Gaussian':
        return stats.norm.logpdf(x, p['loc'], p['scale']), special.log_ndtr(y), special.log_ndtr(-y), y
    if fit['family'] == 'StudentT':
        lc, ls = stats.t.logcdf(y, p['df']), stats.t.logsf(y, p['df'])
        z = np.where(lc <= ls, special.ndtri_exp(lc), -special.ndtri_exp(ls))
        return stats.t.logpdf(x, p['df'], p['loc'], p['scale']), lc, ls, z
    g, h = p['g'], p['h']
    def transform(z):
        return (math.expm1(g*z)/g if g else z)*math.exp(h*z*z/2)
    z = np.array([optimize.brentq(lambda z: transform(z)-v, -40, 40, xtol=1e-13) for v in y])
    derivative = np.array([math.exp(h*v*v/2)*(math.exp(g*v)+h*v*(math.expm1(g*v)/g if g else v)) for v in z])
    return stats.norm.logpdf(z)-math.log(p['scale'])-np.log(derivative), special.log_ndtr(z), special.log_ndtr(-z), z


def main():
    warnings.simplefilter('error', RuntimeWarning)
    config = json.loads((ROOT/'configs/experiment2.json').read_text())
    source = json.loads((ROOT/'configs/phase0.json').read_text())
    selection = json.loads((ROOT/'configs/experiment1.json').read_text())
    output = ROOT/config['output_dir']; manifest = json.loads((output/'run_manifest.json').read_text())
    require(Path(sys.prefix).resolve() == (ROOT/'.venv').resolve(), 'Use project environment')
    require(config['status'] == 'approved' and not config['allow_next_experiment'], 'Authorization')
    before = verify_inputs(ROOT, source)
    require(before == manifest['input_integrity'], 'Raw manifest')
    for name, digest in {**manifest['code_sha256'], **manifest['artifacts_sha256']}.items():
        require(sha256(ROOT/name) == digest, name)
    require(sha256(ROOT/'configs/experiment2.json') == manifest['config_sha256'], 'Config hash')
    require(sha256(ROOT/'configs/experiment1.json') == manifest['source_selection_config_sha256'], 'Selection hash')
    require(sha256(ROOT/'requirements-lock.txt') == manifest['requirements_lock_sha256'], 'Lock hash')
    installed = subprocess.check_output([sys.executable, '-m', 'pip', '--disable-pip-version-check', '--no-cache-dir', 'freeze', '--all'], text=True)
    require(set(installed.splitlines()) == set((ROOT/'requirements-lock.txt').read_text().splitlines()), 'Exact environment')
    subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True, capture_output=True, text=True)
    frame = pd.read_csv(ROOT/config['processed_dir']/'common_interval_returns.csv', float_precision='round_trip')
    raw = {}
    for m in ['US', 'CA']:
        choice = selection[f'primary_{m.lower()}']; spec = next(s for s in source['sources'] if s['id'] == choice['source'])
        with (ROOT/spec['original_path']).open(encoding=spec['encoding'], newline='') as f:
            for _ in range(spec['skiprows']):
                next(f)
            records = [(i, r) for i, r in enumerate(csv.DictReader(f), spec['skiprows']+2)
                       if not choice.get('ticker') or r['tic'] == choice['ticker']]
        raw[m] = {r[spec['date_column']]: (Decimal(r[choice['price_column']]), i) for i, r in records}
        require(len(raw[m]) == len(records), 'Unique dates')
    common = sorted(raw['US'].keys() & raw['CA'].keys())
    require(list(zip(frame.interval_start, frame.interval_end)) == list(zip(common[:-1], common[1:])), 'Exact complete common grid')
    max_return_error = 0.; max_aggregation_error = 0.
    for m in raw:
        dates = sorted(raw[m]); positions = {d: i for i, d in enumerate(dates)}
        for r in frame.itertuples():
            p0, l0 = raw[m][r.interval_start]; p1, l1 = raw[m][r.interval_end]
            simple = float(p1/p0-1); log = math.log(float(p1))-math.log(float(p0))
            difference = max(abs(getattr(r, f'simple_return_{m}')-simple), abs(getattr(r, f'log_return_{m}')-log))
            max_return_error = max(max_return_error, difference)
            require(difference < 4e-15, 'Independent Decimal/math.log return')
            require(getattr(r, f'start_source_line_{m}') == l0 and getattr(r, f'end_source_line_{m}') == l1, 'Provenance')
            i, j = positions[r.interval_start], positions[r.interval_end]
            require(getattr(r, f'native_steps_{m}') == j-i, 'Native step counts')
            logs = [math.log(float(raw[m][dates[k+1]][0]/raw[m][dates[k]][0])) for k in range(i, j)]
            compound = math.fsum(logs)
            max_aggregation_error = max(max_aggregation_error, abs(compound-getattr(r, f'log_return_{m}')))
            require(abs(compound-getattr(r, f'log_return_{m}')) < 2e-15, 'Native aggregation identity')
    ntrain = int(len(frame)*config['train_fraction'])
    require(frame.split.tolist() == ['train']*ntrain+['evaluation']*(len(frame)-ntrain), 'Chronological split')
    require(int(frame.aggregates_native_intervals.sum()) == 390, 'Audit reconciliation')
    split = json.loads((output/'sample_split.json').read_text())
    require(split['train_last_end'] == frame.interval_end.iloc[ntrain-1], 'Split provenance')
    fits = json.loads((output/'fits.json').read_text())
    scores = pd.read_csv(ROOT/config['table_dir']/'interval_log_scores.csv', float_precision='round_trip')
    margins = pd.read_csv(ROOT/config['table_dir']/'margin_fits.csv', float_precision='round_trip')
    models = pd.read_csv(ROOT/config['table_dir']/'joint_models.csv', float_precision='round_trip')
    expected_models = {f'{m}__{c}' for m in config['margins'] for c in config['copulas']}
    require(set(models.model) == expected_models and len(models) == 6, 'Six requested combinations')
    max_density_error = 0.; maximum_inverse_residual = 0.; optimizer_count = 0
    references = {}
    for family, bymarket in fits['margins'].items():
        references[family] = []
        for m, fit in bymarket.items():
            require(fit['training_n'] == ntrain, 'Training-only sample size')
            x = frame[f'log_return_{m}'].to_numpy()
            ref = reference_margin(x, fit); references[family].append(ref)
            actual = evaluate_margin(x, fit)
            for key, values in zip(['logpdf', 'logcdf', 'logsf', 'normal_score'], ref):
                max_density_error = max(max_density_error, float(np.max(np.abs(actual[key]-values))))
                np.testing.assert_allclose(actual[key], values, atol=1e-10, rtol=1e-11)
            if family == 'TukeyGH':
                p = fit['parameters']; y = (x-p['loc'])/p['scale']
                residual = np.max(np.abs(tgh_transform(actual['normal_score'], p['g'], p['h'])-y)/(1+np.abs(y)))
                maximum_inverse_residual = max(maximum_inverse_residual, float(residual))
                require(residual < config['inverse_relative_residual_limit'], 'Inverse residual')
            if family == 'Gaussian':
                np.testing.assert_allclose([fit['parameters']['loc'], fit['parameters']['scale']],
                                           [x[:ntrain].mean(), x[:ntrain].std(ddof=0)], atol=1e-14)
            if family == 'StudentT':
                independent = stats.t.fit(x[:ntrain])
                p = fit['parameters']
                np.testing.assert_allclose([p['df'], p['loc'], p['scale']], independent, rtol=2e-4, atol=1e-7)
            row = margins.loc[margins.family.eq(family) & margins.market.eq(m)].iloc[0]
            for s, index in [('train', slice(0, ntrain)), ('evaluation', slice(ntrain, None))]:
                lp, lc, ls = [v[index] for v in ref[:3]]; order = np.argsort(x[index]); n = len(lp)
                ad = -n-math.fsum((2*i-1)*(lc[order[i-1]]+ls[order[n-i]]) for i in range(1, n+1))/n
                np.testing.assert_allclose([lp.sum(), ad], [row[f'{s}_loglik'], row[f'{s}_AD']], atol=1e-8)
            np.testing.assert_allclose([row.AIC_working_IID, row.BIC_working_IID],
                [2*fit['k']-2*sum(ref[0][:ntrain]), fit['k']*math.log(ntrain)-2*sum(ref[0][:ntrain])], atol=1e-7)
    max_joint_error = 0.
    for name, fit in fits['copulas'].items():
        family = name.split('__')[0]; p = fit['parameters']; ref = references[family]
        matrix = np.array([[1., p['rho']], [p['rho'], 1.]])
        require(np.linalg.eigvalsh(matrix).min() > 0, 'Positive definite shape')
        if fit['family'] == 'Gaussian':
            z = np.column_stack([r[3] for r in ref])
            # Independent conditional factorization avoids this host's BLAS
            # matmul floating-status warnings on large finite input arrays.
            logc = stats.norm.logpdf(z[:, 1], loc=p['rho']*z[:, 0], scale=np.sqrt(1-p['rho']**2))-stats.norm.logpdf(z[:, 1])
        else:
            df = p['df']; columns = []
            for r in ref:
                lc, ls = r[1:3]; left = lc <= ls
                z = np.empty_like(lc)
                z[left] = stats.t.ppf(np.exp(lc[left]), df)
                z[~left] = stats.t.isf(np.exp(ls[~left]), df)
                columns.append(z)
            z = np.column_stack(columns)
            conditional_scale = np.sqrt((df+z[:, 0]**2)*(1-p['rho']**2)/(df+1))
            logc = stats.t.logpdf(z[:, 1], df+1, loc=p['rho']*z[:, 0], scale=conditional_scale)-stats.t.logpdf(z[:, 1], df)
        expected = logc+ref[0][0]+ref[1][0]
        error = float(np.max(np.abs(expected-scores[name].to_numpy())))
        max_joint_error = max(max_joint_error, error)
        require(error < 1e-9, 'Independent joint densities for every interval')
        row = models.loc[models.model.eq(name)].iloc[0]
        k = sum(x['k'] for x in fits['margins'][family].values())+fit['k']
        require(row.k_total == k, 'Parameter count')
        for s, index in [('train', slice(0, ntrain)), ('evaluation', slice(ntrain, None))]:
            np.testing.assert_allclose(row[f'{s}_loglik'], expected[index].sum(), atol=1e-8)
        if fit['family'] == 'Gaussian':
            require(fit['lambda_lower'] == 0, 'Gaussian limiting tail')
        else:
            threshold = math.sqrt((p['df']+1)*(1-p['rho'])/(1+p['rho']))
            tail, _ = integrate.quad(lambda x: 2*stats.t.pdf(x, p['df']+1), threshold, np.inf, epsabs=1e-10)
            require(abs(tail-fit['lambda_lower']) < 1e-8, 'Tail coefficient integral')
    allfits = [x for bymarket in fits['margins'].values() for x in bymarket.values()]+list(fits['copulas'].values())
    max_start_spread = 0.
    for fit in allfits:
        require(not fit['boundary_parameters'], 'Boundary needs explicit review')
        runs = fit['optimizer_runs']; optimizer_count += len(runs)
        if runs:
            require(all(r['success'] for r in runs), 'Optimizer failures require review')
            spread = max(r['objective_mean_nll'] for r in runs)-min(r['objective_mean_nll'] for r in runs)
            max_start_spread = max(max_start_spread, spread)
            require(spread < 1e-6, 'Multi-start stability')
    # Preserve all completed E1 research artifacts; no hidden rerun or rewrite.
    previous_manifest = json.loads((ROOT/'reports/experiment1/run_manifest.json').read_text())
    for p, h in previous_manifest['artifacts_sha256'].items():
        require(sha256(ROOT/p) == h, 'E1 changed: '+p)
    tests = subprocess.run([sys.executable, '-W', 'error::RuntimeWarning', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                           cwd=ROOT, capture_output=True, text=True)
    (output/'unit_tests.txt').write_text(tests.stdout+tests.stderr)
    require(tests.returncode == 0, 'Unit tests: see unit_tests.txt')
    require(verify_inputs(ROOT, source) == before, 'Raw hashes after validation')
    validation = {'status': 'passed', 'experiment': 2, 'run_manifest_sha256': sha256(output/'run_manifest.json'),
                  'checks': ['six raw/archive hashes before and after', 'locked isolated environment',
                             'all common returns vs raw CSV Decimal and math.log', 'all native aggregation identities',
                             'source row provenance and chronological split', 'all marginal log densities vs independent reference',
                             'all TGH roots vs independent Brent', 'Student-t estimates vs scipy.stats.t.fit',
                             'Gaussian estimates vs analytic MLE', 'AD and marginal information criteria',
                             'all six joint scores vs independent conditional Gaussian/t factorization', 'positive definite copula shapes',
                             'limiting t-tail coefficient vs quadrature', '29 multi-start optimizations and no active bounds',
                             'E1 research artifacts unchanged', 'unit tests including synthetic recovery'],
                  'max_return_error': max_return_error, 'max_native_aggregation_error': max_aggregation_error,
                  'max_margin_reference_error': max_density_error, 'max_TGH_inverse_relative_residual': maximum_inverse_residual,
                  'max_joint_reference_error': max_joint_error, 'optimizer_runs': optimizer_count,
                  'max_multistart_mean_nll_spread': max_start_spread,
                  'synthetic_seed': {'entropy': config['master_seed'], 'parent_spawn_key': [config['validation_stream']],
                                     'child_spawn_keys': [[config['validation_stream'], i] for i in range(3)]},
                  'check_code_sha256': sha256(Path(__file__)),
                  'unit_tests_sha256': sha256(output/'unit_tests.txt'), 'next_experiment_executed': False}
    (output/'validation.json').write_text(json.dumps(validation, indent=2)+'\n')
    print(json.dumps(validation, indent=2))


if __name__ == '__main__':
    main()
