"""Approved E2: common-interval returns, marginal MLE and six IFM models."""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import integrate, special, stats

from .audit import sha256, verify_inputs
from .calendar_audit import read_primary
from .distributions import (ad_statistic, copula_logpdf, evaluate_margin,
                            fit_copula, fit_margin, margin_ppf)


def common_returns(root, config):
    """Recompute from raw prices; retain both endpoints and source row numbers."""
    source = json.loads((root/'configs/phase0.json').read_text())
    previous = json.loads((root/'configs/experiment1.json').read_text())
    data = {}
    for m in ['US', 'CA']:
        choice = previous[f'primary_{m.lower()}']
        spec = next(s for s in source['sources'] if s['id'] == choice['source'])
        records = read_primary(root, spec, choice)
        data[m] = pd.DataFrame([{'date': d, 'price': v['price'], 'source_line': v['source_line'],
                                 'source_file': spec['raw_path']} for d, v in records.items()]).sort_values('date')
    prices = data['US'].merge(data['CA'], on='date', suffixes=('_US', '_CA'), validate='one_to_one').sort_values('date')
    prices = prices.reset_index(drop=True)
    out = pd.DataFrame({'interval_start': prices.date.shift(1).iloc[1:].to_numpy(),
                        'interval_end': prices.date.iloc[1:].to_numpy()})
    out['calendar_days'] = (pd.to_datetime(out.interval_end)-pd.to_datetime(out.interval_start)).dt.days
    for m in data:
        d = data[m].reset_index(drop=True)
        positions = {x: i for i, x in enumerate(d.date)}
        out[f'native_steps_{m}'] = [positions[e]-positions[s] for s, e in zip(out.interval_start, out.interval_end)]
        out[f'source_file_{m}'] = prices[f'source_file_{m}'].iloc[1:].to_numpy()
        for label in ['price', 'source_line']:
            out[f'start_{label}_{m}'] = prices[f'{label}_{m}'].iloc[:-1].to_numpy()
            out[f'end_{label}_{m}'] = prices[f'{label}_{m}'].iloc[1:].to_numpy()
        ratio = out[f'end_price_{m}']/out[f'start_price_{m}']
        out[f'simple_return_{m}'] = ratio-1
        out[f'log_return_{m}'] = np.log(ratio)
    out['aggregates_native_intervals'] = (out.native_steps_US > 1) | (out.native_steps_CA > 1)
    ntrain = int(np.floor(config['train_fraction']*len(out)))
    out['split'] = np.where(np.arange(len(out)) < ntrain, 'train', 'evaluation')
    if not (0 < ntrain < len(out)) or not np.isfinite(out[['log_return_US', 'log_return_CA']]).all().all():
        raise ValueError('Invalid common-return sample')
    return out


def descriptive_comparison(frame):
    rows = []
    for split in ['all', 'train', 'evaluation']:
        f = frame if split == 'all' else frame.loc[frame.split.eq(split)]
        for sample, selected in [('common_all', f), ('strict_native_pairs', f.loc[~f.aggregates_native_intervals]),
                                  ('aggregated_intervals', f.loc[f.aggregates_native_intervals])]:
            for m in ['US', 'CA']:
                x = selected[f'log_return_{m}'].to_numpy()
                rows.append({'split': split, 'sample': sample, 'market': m, 'n': len(x),
                             'mean': x.mean(), 'std': x.std(ddof=1), 'skew': stats.skew(x, bias=False),
                             'excess_kurtosis': stats.kurtosis(x, bias=False),
                             'q01': np.quantile(x, .01), 'q99': np.quantile(x, .99),
                             'minimum': x.min(), 'maximum': x.max()})
    return pd.DataFrame(rows)


def finite_tail_probability(q, copula):
    """C(q,q)/q via deterministic 1D conditional-density integration.

    Both copulas are radially symmetric: this equals the upper counterpart.
    It is a finite-level quantity, not the limiting tail dependence lambda.
    """
    p = copula['parameters']; rho = p['rho']
    if copula['family'] == 'Gaussian':
        threshold = special.ndtri(q)
        fn = lambda u: special.ndtr((threshold-rho*special.ndtri(u))/np.sqrt(1-rho*rho))
    else:
        df = p['df']; threshold = special.stdtrit(df, q)
        def fn(u):
            z = special.stdtrit(df, u)
            return special.stdtr(df+1, (threshold-rho*z)*np.sqrt((df+1)/((df+z*z)*(1-rho*rho))))
    probability, error = integrate.quad(fn, 0, q, epsabs=1e-10, epsrel=1e-8, limit=150)
    return float(probability/q), float(error/q)


def run(root, progress=False):
    root = Path(root); started = time.perf_counter()
    config = json.loads((root/'configs/experiment2.json').read_text())
    if config['status'] != 'approved' or config['allow_next_experiment']:
        raise RuntimeError('E2 authorization or stage gate invalid')
    if Path(sys.prefix).resolve() != (root/'.venv').resolve():
        raise RuntimeError('Use project .venv')
    source = json.loads((root/'configs/phase0.json').read_text())
    original = verify_inputs(root, source)
    paths = {key: root/config[key] for key in ['output_dir', 'table_dir', 'figure_dir', 'processed_dir']}
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    frame = common_returns(root, config)
    samples = {s: frame.loc[frame.split.eq(s)] for s in ['train', 'evaluation']}
    fits = {'margins': {}, 'copulas': {}}
    margin_rows, model_rows, tail_rows, empirical_rows = [], [], [], []
    daily_scores = frame[['interval_start', 'interval_end', 'split']].copy()
    for family in config['margins']:
        if progress:
            print(f'Fitting margins: {family}', flush=True)
        fits['margins'][family] = {}
        evaluated = {s: [] for s in samples}
        for m in ['US', 'CA']:
            fit = fit_margin(samples['train'][f'log_return_{m}'].to_numpy(), family, config)
            fits['margins'][family][m] = fit
            row = {'family': family, 'market': m, 'k': fit['k'], **fit['parameters'],
                   'boundary_parameters': ';'.join(fit['boundary_parameters'])}
            for s, f in samples.items():
                e = evaluate_margin(f[f'log_return_{m}'], fit); evaluated[s].append(e)
                ll = float(e['logpdf'].sum())
                row[f'{s}_n'] = len(f); row[f'{s}_loglik'] = ll
                row[f'{s}_mean_loglik'] = ll/len(f)
                row[f'{s}_AD'] = ad_statistic(e['logcdf'], e['logsf'])
                if s == 'train':
                    row['AIC_working_IID'] = 2*fit['k']-2*ll
                    row['BIC_working_IID'] = fit['k']*np.log(len(f))-2*ll
            margin_rows.append(row)
        for cop_family in config['copulas']:
            model = f'{family}__{cop_family}'
            if progress:
                print(f'Fitting copula: {model}', flush=True)
            cop = fit_copula(evaluated['train'], cop_family, config)
            fits['copulas'][model] = cop
            k = sum(v['k'] for v in fits['margins'][family].values())+cop['k']
            row = {'model': model, 'margin': family, 'copula': cop_family, 'k_total': k,
                   **cop['parameters'], 'lambda_lower': cop['lambda_lower'],
                   'lambda_upper': cop['lambda_upper'], 'boundary_parameters': ';'.join(cop['boundary_parameters'])}
            score_parts = []
            for s, f in samples.items():
                e = evaluated[s]
                logc = copula_logpdf(e, cop_family, cop['parameters'])
                score = logc+e[0]['logpdf']+e[1]['logpdf']
                if not np.isfinite(score).all():
                    raise ArithmeticError(f'Invalid scores: {model} {s}')
                score_parts.append(score)
                ll = float(score.sum()); row[f'{s}_loglik'] = ll
                row[f'{s}_mean_loglik'] = ll/len(f); row[f'{s}_copula_loglik'] = float(logc.sum())
                if s == 'train':
                    row['IFM_2k_minus_2loglik_NOT_joint_MLE_AIC'] = 2*k-2*ll
                    row['IFM_klogn_minus_2loglik_NOT_joint_MLE_BIC'] = k*np.log(len(f))-2*ll
            daily_scores[model] = np.concatenate(score_parts)
            model_rows.append(row)
            for q in config['tail_levels']:
                finite, error = finite_tail_probability(q, cop)
                tail_rows.append({'model': model, 'q': q, 'lower_conditional': finite,
                                  'upper_conditional': finite, 'integration_error_estimate': error,
                                  'lambda_limit': cop['lambda_lower']})
    for s, f in samples.items():
        # Within-period ranks are descriptive ONLY; never fed back into fits.
        u = np.column_stack([stats.rankdata(f[f'log_return_{m}'])/(len(f)+1) for m in ['US', 'CA']])
        for q in config['tail_levels']:
            for side, event in [('lower', u <= q), ('upper', u >= 1-q)]:
                joint = int(np.all(event, axis=1).sum())
                empirical_rows.append({'split': s, 'q': q, 'side': side, 'n': len(f), 'joint_count': joint,
                                       'US_tail_count': int(event[:, 0].sum()), 'CA_tail_count': int(event[:, 1].sum()),
                                       'CA_given_US': joint/int(event[:, 0].sum()),
                                       'US_given_CA': joint/int(event[:, 1].sum())})
    margins, models = pd.DataFrame(margin_rows), pd.DataFrame(model_rows)
    model_tail, empirical_tail = pd.DataFrame(tail_rows), pd.DataFrame(empirical_rows)
    comparison = descriptive_comparison(frame)
    frame.to_csv(paths['processed_dir']/'common_interval_returns.csv', index=False)
    tables = {'margin_fits': margins, 'joint_models': models, 'model_finite_tails': model_tail,
              'empirical_finite_tails': empirical_tail, 'alignment_sensitivity': comparison,
              'interval_log_scores': daily_scores}
    for name, table in tables.items():
        table.to_csv(paths['table_dir']/f'{name}.csv', index=False)
    split = {'train_n': len(samples['train']), 'evaluation_n': len(samples['evaluation']),
             'first_start': frame.interval_start.iloc[0], 'last_end': frame.interval_end.iloc[-1],
             'train_last_end': samples['train'].interval_end.iloc[-1],
             'evaluation_first_start': samples['evaluation'].interval_start.iloc[0],
             'evaluation_first_end': samples['evaluation'].interval_end.iloc[0],
             'aggregated_intervals': int(frame.aggregates_native_intervals.sum()),
             'holdout_status': config['holdout_status']}
    for name, value in [('fits', fits), ('sample_split', split)]:
        (paths['output_dir']/f'{name}.json').write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    from .experiment2_outputs import plots, report
    plots(frame, fits, models, model_tail, empirical_tail, paths['figure_dir'])
    report(frame, fits, margins, models, comparison, split, config, model_tail, empirical_tail,
           paths['output_dir']/'EXPERIMENT2_REPORT.md')
    if verify_inputs(root, source) != original:
        raise RuntimeError('Raw inputs changed')
    artifacts = [paths['processed_dir']/'common_interval_returns.csv']
    artifacts += sorted(paths['table_dir'].glob('*.csv'))+sorted(paths['figure_dir'].glob('*.png'))
    artifacts += [paths['output_dir']/p for p in ['fits.json', 'sample_split.json', 'EXPERIMENT2_REPORT.md']]
    code = ['src/tailrisk/distributions.py', 'src/tailrisk/experiment2.py', 'src/tailrisk/experiment2_outputs.py',
            'src/tailrisk/calendar_audit.py', 'src/tailrisk/audit.py', 'scripts/run_experiment2.py']
    manifest = {'status': 'computed_pending_independent_validation', 'experiment': 2,
                'run_at': datetime.now(ZoneInfo('America/Vancouver')).isoformat(),
                'wall_seconds': time.perf_counter()-started, 'python': sys.version, 'platform': platform.platform(),
                'command': '.venv/bin/python scripts/run_experiment2.py', 'configuration': config,
                'input_integrity': original, 'config_sha256': sha256(root/'configs/experiment2.json'),
                'source_selection_config_sha256': sha256(root/'configs/experiment1.json'),
                'requirements_lock_sha256': sha256(root/'requirements-lock.txt'),
                'packages': {p: version(p) for p in ['numpy', 'pandas', 'scipy', 'matplotlib', 'statsmodels']},
                'code_sha256': {p: sha256(root/p) for p in code},
                'artifacts_sha256': {str(p.relative_to(root)): sha256(p) for p in artifacts},
                'randomness_in_fitting': False, 'next_experiment_executed': False}
    (paths['output_dir']/'run_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if progress:
        print(models[['model', 'evaluation_mean_loglik', 'lambda_lower']].to_string(index=False), flush=True)
        print(f'Completed in {manifest["wall_seconds"]:.1f} seconds; validation is separate.', flush=True)
    return {'frame': frame, 'fits': fits, 'margins': margins, 'models': models, 'comparison': comparison, 'split': split}
