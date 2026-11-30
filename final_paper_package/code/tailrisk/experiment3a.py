"""E3a: time-varying volatility diagnostics, not yet drawdown simulation."""
from __future__ import annotations
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.multitest import multipletests

from .audit import sha256, verify_inputs
from .distributions import copula_logpdf, evaluate_margin, fit_copula
from .experiment2 import finite_tail_probability
from .garch import evaluate_garch, fit_garch


def ranked_tail_rows(x, y, levels, labels):
    """Period-specific ranks describe dependence, not fixed-return forecasts."""
    n = len(x); u = stats.rankdata(x)/(n+1); v = stats.rankdata(y)/(n+1)
    out = []
    for q in levels:
        for side in ['lower', 'upper']:
            a, b = (u <= q, v <= q) if side == 'lower' else (u >= 1-q, v >= 1-q)
            joint = int((a & b).sum()); na, nb = int(a.sum()), int(b.sum())
            out.append({**labels, 'q': q, 'side': side, 'n': n, 'US_count': na,
                        'CA_count': nb, 'joint_count': joint, 'CA_given_US': joint/na,
                        'US_given_CA': joint/nb})
    return out


def dependence(x, y, labels):
    return {**labels, 'n': len(x), 'pearson': float(stats.pearsonr(x,y).statistic),
            'spearman': float(stats.spearmanr(x,y).statistic), 'kendall': float(stats.kendalltau(x,y).statistic)}


def diagnostics(series, frame, config):
    """Raw and standardized returns; post-estimation p-values are approximate."""
    rows = []
    for name, array in series.items():
        for split in ['train', 'evaluation']:
            selected = array[frame.split.eq(split).to_numpy()]
            for j, market in enumerate(['US', 'CA']):
                x = selected[:,j]; centered = x-x.mean()
                for transform, values in [('return_or_residual', x), ('centered_square', centered**2)]:
                    lb = acorr_ljungbox(values, lags=config['diagnostic_lags'], model_df=0)
                    for lag, r in lb.iterrows():
                        rows.append({'series': name, 'market': market, 'split': split,
                                     'test': 'LjungBox', 'transform': transform, 'lag': int(lag),
                                     'n': len(x), 'statistic': float(r.lb_stat), 'p_raw': float(r.lb_pvalue)})
                for lag in config['diagnostic_lags']:
                    lm, p, _, _ = het_arch(centered, nlags=lag, ddof=1)
                    rows.append({'series': name, 'market': market, 'split': split, 'test': 'ARCH_LM',
                                 'transform': 'centered_square', 'lag': lag, 'n': len(x)-lag,
                                 'statistic': float(lm), 'p_raw': float(p)})
    table = pd.DataFrame(rows)
    reject, corrected, _, _ = multipletests(table.p_raw, alpha=config['diagnostic_significance'], method='holm')
    table['p_holm_all'] = corrected; table['reject_holm'] = reject
    table['p_underflow'] = table.p_raw.eq(0)
    return table


def run(root, progress=False):
    root = Path(root); start = time.perf_counter()
    config = json.loads((root/'configs/experiment3a.json').read_text())
    c2 = json.loads((root/'configs/experiment2.json').read_text())
    if config['status'] != 'approved' or config['allow_next_experiment']:
        raise RuntimeError('Invalid E3a authorization')
    if Path(sys.prefix).resolve() != (root/'.venv').resolve():
        raise RuntimeError('Use project .venv')
    source = json.loads((root/'configs/phase0.json').read_text()); before = verify_inputs(root, source)
    prior = json.loads((root/'reports/experiment2/run_manifest.json').read_text())
    for path, digest in prior['artifacts_sha256'].items():
        if sha256(root/path) != digest:
            raise RuntimeError(f'E2 artifact changed: {path}')
    frame = pd.read_csv(root/config['input'], float_precision='round_trip')
    ntrain = int(frame.split.eq('train').sum()); n = len(frame)
    series = {'raw': frame[['log_return_US', 'log_return_CA']].to_numpy()}
    masks = {s: frame.split.eq(s).to_numpy() for s in ['train','evaluation']}
    paths = {k: root/config[k] for k in ['output_dir','table_dir','figure_dir','processed_dir']}
    for p in paths.values(): p.mkdir(parents=True,exist_ok=True)
    static = json.loads((root/'reports/experiment2/fits.json').read_text())
    fits = {'garch': {}, 'copulas': {}}; evaluations = {}; copulas = {}
    margin_rows = []; scores = frame[['interval_start','interval_end','split']].copy()
    filtered = frame[['interval_start','interval_end','split','calendar_days']].copy()
    for family in config['families']:
        fits['garch'][family] = {}; ev = []
        if progress: print(f'GARCH margins: {family}',flush=True)
        for j, market in enumerate(['US','CA']):
            x = series['raw'][:,j]
            fit = fit_garch(x[:ntrain],family,config); fits['garch'][family][market] = fit
            e = evaluate_garch(x,fit); ev.append(e)
            filtered[f'{family}_variance_{market}'] = e['variance']
            filtered[f'{family}_residual_{market}'] = e['residual']
            row = {'family': family, 'market': market, **fit['parameters'],
                   'persistence': fit['persistence'], 'k': fit['k'],
                   'boundary_parameters': ';'.join(fit['boundary_parameters'])}
            for s, mask in masks.items():
                row[f'{s}_mean_loglik'] = float(e['logpdf'][mask].mean())
                row[f'{s}_residual_mean'] = float(e['residual'][mask].mean())
                row[f'{s}_residual_variance'] = float(e['residual'][mask].var(ddof=0))
            margin_rows.append(row)
        series[f'GARCH_{family}'] = np.column_stack([e['residual'] for e in ev])
        for copfamily in config['copulas']:
            name = f'GARCH_{family}__{copfamily}'
            if progress: print(f'Copula: {name}',flush=True)
            train_e = [{k:v[:ntrain] for k,v in e.items()} for e in ev]
            cop = fit_copula(train_e,copfamily,c2);fits['copulas'][name]=cop
            evaluations[name]=ev;copulas[name]=cop
    # Preserve static fits, including TGH references; never re-estimate E2.
    for name,cop in static['copulas'].items():
        family = name.split('__')[0]
        evaluations[f'Static_{name}'] = [evaluate_margin(series['raw'][:,j],static['margins'][family][m])
                                        for j,m in enumerate(['US','CA'])]
        copulas[f'Static_{name}'] = cop
    model_rows=[];calibration=[];model_tails=[]
    for name,ev in evaluations.items():
        cop=copulas[name];logc=copula_logpdf(ev,cop['family'],cop['parameters'])
        score=ev[0]['logpdf']+ev[1]['logpdf']+logc;scores[name]=score
        row={'model':name,'copula':cop['family'],**cop['parameters'],'lambda_limit':cop['lambda_lower']}
        for split,mask in masks.items():
            row[f'{split}_mean_loglik']=float(score[mask].mean())
            row[f'{split}_copula_mean_loglik']=float(logc[mask].mean())
        model_rows.append(row)
        for q in config['tail_levels']:
            conditional,error=finite_tail_probability(q,cop);joint_prob=q*conditional
            model_tails.append({'model':name,'q':q,'conditional_tail':conditional,
                                'joint_probability':joint_prob,'lambda_limit':cop['lambda_lower'],
                                'integration_error_estimate':error})
            for split,mask in masks.items():
                for side,key in [('lower','logcdf'),('upper','logsf')]:
                    a,b=[e[key][mask]<=np.log(q) for e in ev];na,nb=int(a.sum()),int(b.sum());both=int((a&b).sum());nn=int(mask.sum())
                    calibration.append({'model':name,'split':split,'side':side,'q':q,'n':nn,
                        'US_count':na,'CA_count':nb,'joint_count':both,'US_rate':na/nn,'CA_rate':nb/nn,
                        'observed_joint_rate':both/nn,'model_joint_probability':joint_prob,
                        'observed_CA_given_US':both/na if na else np.nan,'model_conditional':conditional,
                        'expected_joint_count':nn*joint_prob,
                        'threshold_definition':'model_specific_predictive_PIT_not_period_ranks'})
    models=pd.DataFrame(model_rows)
    for index,row in models.iterrows():
        if row.model.startswith('GARCH_'):
            static_name='Static_'+row.model.removeprefix('GARCH_')
            base=models.loc[models.model.eq(static_name)].iloc[0]
            models.loc[index,'evaluation_gain_vs_matching_static']=row.evaluation_mean_loglik-base.evaluation_mean_loglik
    empirical=[];blocks=[];rolling=[]
    for name,array in series.items():
        for split,mask in masks.items():
            a=array[mask]
            empirical+=ranked_tail_rows(a[:,0],a[:,1],config['tail_levels'],{'series':name,'split':split})
            count=config[f'descriptive_{split}_blocks'];indices=np.flatnonzero(mask)
            for block,part in enumerate(np.array_split(indices,count),1):
                labels={'series':name,'split':split,'block':block,'start':frame.interval_start.iloc[part[0]],
                        'end':frame.interval_end.iloc[part[-1]]}
                dep=dependence(array[part,0],array[part,1],labels)
                for tail in ranked_tail_rows(array[part,0],array[part,1],config['tail_levels'],{}):
                    blocks.append({**dep,**tail})
        window,step=config['rolling_window'],config['rolling_step']
        for end in range(window,n+1,step):
            a=array[end-window:end]
            rolling.append(dependence(a[:,0],a[:,1],{'series':name,'start':frame.interval_start.iloc[end-window],
                            'end':frame.interval_end.iloc[end-1], 'end_split':frame.split.iloc[end-1]}))
    diag=diagnostics(series,frame,config)
    tables={'garch_parameters':pd.DataFrame(margin_rows),'joint_models':models,
            'predictive_tail_calibration':pd.DataFrame(calibration),'model_finite_tails':pd.DataFrame(model_tails),
            'empirical_rank_tails':pd.DataFrame(empirical),'time_blocks':pd.DataFrame(blocks),
            'rolling_dependence':pd.DataFrame(rolling),'residual_diagnostics':diag,'interval_log_scores':scores}
    for name,table in tables.items(): table.to_csv(paths['table_dir']/f'{name}.csv',index=False)
    filtered.to_csv(paths['processed_dir']/'filtered_returns.csv',index=False)
    (paths['output_dir']/'fits.json').write_text(json.dumps(fits,indent=2)+'\n')
    from .experiment3a_outputs import plots,report
    plots(frame,filtered,tables,paths['figure_dir'])
    report(frame,tables,config,paths['output_dir']/'EXPERIMENT3A_REPORT.md')
    if verify_inputs(root,source)!=before: raise RuntimeError('Raw inputs changed')
    code=['src/tailrisk/garch.py','src/tailrisk/experiment3a.py','src/tailrisk/experiment3a_outputs.py',
          'src/tailrisk/distributions.py','src/tailrisk/experiment2.py','scripts/run_experiment3a.py']
    artifacts=list(paths['table_dir'].glob('*.csv'))+list(paths['figure_dir'].glob('*.png'))
    artifacts+=[paths['processed_dir']/'filtered_returns.csv',paths['output_dir']/'fits.json',paths['output_dir']/'EXPERIMENT3A_REPORT.md']
    manifest={'status':'computed_pending_validation','experiment':'3a',
        'run_at':datetime.now(ZoneInfo('America/Vancouver')).isoformat(),'wall_seconds':time.perf_counter()-start,
        'python':sys.version,'platform':platform.platform(),'configuration':config,'input_integrity':before,
        'command':'.venv/bin/python scripts/run_experiment3a.py','config_sha256':sha256(root/'configs/experiment3a.json'),
        'E2_config_sha256':sha256(root/'configs/experiment2.json'),'E2_manifest_sha256':sha256(root/'reports/experiment2/run_manifest.json'),
        'requirements_lock_sha256':sha256(root/'requirements-lock.txt'),'code_sha256':{p:sha256(root/p) for p in code},
        'artifacts_sha256':{str(p.relative_to(root)):sha256(p) for p in sorted(artifacts)},
        'randomness_in_analysis':False,'pareto_fitted':False,'drawdown_simulation_executed':False}
    (paths['output_dir']/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if progress: print(models[['model','evaluation_mean_loglik','lambda_limit']].to_string(index=False),flush=True)
    return {'tables':tables,'filtered':filtered,'frame':frame,'fits':fits}
