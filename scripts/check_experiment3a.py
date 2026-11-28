"""Independent E3a checks: scalar recursion, conditional densities and counts."""
import csv
import itertools
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import integrate,special,stats

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from tailrisk.audit import sha256,verify_inputs
from tailrisk.garch import evaluate_garch
from reference_math import reference_acf,reference_ljungbox,reference_arch,reference_holm


def require(ok,message):
    if not ok:raise AssertionError(message)


def rank_reference(values):
    ordered=sorted(enumerate(values),key=lambda p:p[1]);out=np.empty(len(values));position=1
    for _,group in itertools.groupby(ordered,key=lambda p:p[1]):
        items=list(group);average=(2*position+len(items)-1)/2
        for i,_ in items:out[i]=average/(len(values)+1)
        position+=len(items)
    return out


def main():
    warnings.simplefilter('error',RuntimeWarning)
    c=json.loads((ROOT/'configs/experiment3a.json').read_text());out=ROOT/c['output_dir'];table=ROOT/c['table_dir']
    m=json.loads((out/'run_manifest.json').read_text());fits=json.loads((out/'fits.json').read_text())
    source=json.loads((ROOT/'configs/phase0.json').read_text());before=verify_inputs(ROOT,source)
    require(c['status']=='approved' and not c['allow_next_experiment'] and c['pareto']=='user_confirmed_defer_do_not_fit','Scope')
    require(Path(sys.prefix).resolve()==(ROOT/'.venv').resolve(),'Project environment')
    require(sha256(ROOT/'configs/experiment3a.json')==m['config_sha256'],'Configuration hash')
    require(sha256(ROOT/'configs/experiment2.json')==m['E2_config_sha256'],'E2 configuration unchanged')
    require(sha256(ROOT/'reports/experiment2/run_manifest.json')==m['E2_manifest_sha256'],'E2 manifest unchanged')
    for p,h in {**m['code_sha256'],**m['artifacts_sha256']}.items():require(sha256(ROOT/p)==h,p)
    require(sha256(ROOT/'requirements-lock.txt')==m['requirements_lock_sha256'],'Dependencies unchanged')
    installed=subprocess.check_output([sys.executable,'-m','pip','--disable-pip-version-check','--no-cache-dir','freeze','--all'],text=True)
    require(set(installed.splitlines())==set((ROOT/'requirements-lock.txt').read_text().splitlines()),'Exact locked environment')
    subprocess.run([sys.executable,'-m','pip','check'],check=True,capture_output=True,text=True)
    for phase in ['experiment1','experiment2']:
        prior=json.loads((ROOT/f'reports/{phase}/run_manifest.json').read_text())
        for p,h in prior['artifacts_sha256'].items():require(sha256(ROOT/p)==h,f'{phase} artifact changed: {p}')
    read=lambda p:pd.read_csv(p,float_precision='round_trip')
    frame=read(ROOT/c['input']);filtered=read(ROOT/c['processed_dir']/'filtered_returns.csv');scores=read(table/'interval_log_scores.csv')
    ntrain=int(frame.split.eq('train').sum());n=len(frame)
    require(filtered[['interval_start','interval_end','split']].equals(frame[['interval_start','interval_end','split']]),'All original intervals and split retained')
    refs={};series={'raw':frame[['log_return_US','log_return_CA']].to_numpy()}
    max_variance_error=0.;max_density_error=0.;max_start_spread=0.;optimizer_count=0
    for family,by_market in fits['garch'].items():
        refs[family]=[];zs=[]
        for j,market in enumerate(['US','CA']):
            fit=by_market[market];p=fit['parameters'];x=series['raw'][:,j]
            require(fit['training_n']==ntrain,'Train only fit')
            require(p['omega']>0 and p['alpha']>0 and p['beta']>0 and p['alpha']+p['beta']<=c['max_persistence']+1e-10,'Variance constraints')
            require(not fit['boundary_parameters'],'Active boundary requires review')
            h=np.empty(n);h[0]=float(np.var(x[:ntrain],ddof=0))
            require(abs(h[0]-fit['initial_variance'])<1e-16,'Training-only h0')
            for i in range(1,n):h[i]=p['omega']+p['alpha']*(float(x[i-1])-p['mu'])**2+p['beta']*h[i-1]
            err=float(np.max(np.abs(h-filtered[f'{family}_variance_{market}'])))
            max_variance_error=max(max_variance_error,err);require(err<1e-14,'Independent scalar variance recursion')
            z=(x-p['mu'])/np.sqrt(h);zs.append(z)
            np.testing.assert_allclose(z,filtered[f'{family}_residual_{market}'],atol=1e-12)
            if family=='Gaussian':
                lp=stats.norm.logpdf(x,loc=p['mu'],scale=np.sqrt(h));lc=special.log_ndtr(z);ls=special.log_ndtr(-z)
            else:
                df=p['df'];scale=np.sqrt(h*(df-2)/df)
                lp=stats.t.logpdf(x,df,loc=p['mu'],scale=scale)
                lc=stats.t.logcdf(x,df,loc=p['mu'],scale=scale);ls=stats.t.logsf(x,df,loc=p['mu'],scale=scale)
            ev=evaluate_garch(x,fit)
            for key,ref in [('logpdf',lp),('logcdf',lc),('logsf',ls)]:
                max_density_error=max(max_density_error,float(np.max(np.abs(ref-ev[key]))))
                np.testing.assert_allclose(ref,ev[key],atol=1e-10,rtol=1e-11)
            # Alter future realized data at an evaluation date: earlier/current
            # forecasts must be unchanged, while the following state may change.
            k=ntrain+100;altered=x.copy();altered[k:]=x[k:]+.3
            counter=evaluate_garch(altered,fit)
            np.testing.assert_array_equal(counter['variance'][:k+1],ev['variance'][:k+1])
            require(counter['variance'][k+1]!=ev['variance'][k+1],'Recursion responds only after observation')
            refs[family].append((lp,lc,ls))
    joint_error=0.
    for name,cop in fits['copulas'].items():
        family=name.split('__')[0].removeprefix('GARCH_');p=cop['parameters'];rho=p['rho'];r=refs[family]
        require(abs(rho)<1,'Positive definite copula')
        z=[]
        for lp,lc,ls in r:
            if cop['family']=='Gaussian':zz=np.where(lc<=ls,special.ndtri_exp(lc),-special.ndtri_exp(ls))
            else:
                left=lc<=ls;zz=np.empty(n);zz[left]=stats.t.ppf(np.exp(lc[left]),p['df']);zz[~left]=stats.t.isf(np.exp(ls[~left]),p['df'])
            z.append(zz)
        if cop['family']=='Gaussian':logc=stats.norm.logpdf(z[1],loc=rho*z[0],scale=np.sqrt(1-rho*rho))-stats.norm.logpdf(z[1])
        else:
            df=p['df'];s=np.sqrt((df+z[0]**2)*(1-rho*rho)/(df+1))
            logc=stats.t.logpdf(z[1],df+1,loc=rho*z[0],scale=s)-stats.t.logpdf(z[1],df)
        expected=r[0][0]+r[1][0]+logc
        error=float(np.max(np.abs(expected-scores[name])));joint_error=max(joint_error,error);require(error<1e-9,'Independent conditional joint likelihood')
    previous=read(ROOT/'reports/tables/experiment2/interval_log_scores.csv')
    for name in scores:
        if name.startswith('Static_'):np.testing.assert_allclose(scores[name],previous[name.removeprefix('Static_')],atol=1e-12)
    for family in fits['garch']:
        series[f'GARCH_{family}']=filtered[[f'{family}_residual_US',f'{family}_residual_CA']].to_numpy()
    rank_table=read(table/'empirical_rank_tails.csv');cal=read(table/'predictive_tail_calibration.csv')
    for name,a in series.items():
        for split in ['train','evaluation']:
            mask=frame.split.eq(split).to_numpy();u=rank_reference(a[mask,0]);v=rank_reference(a[mask,1])
            for row in rank_table.loc[rank_table.series.eq(name)&rank_table.split.eq(split)].itertuples():
                x,y=(u<=row.q,v<=row.q) if row.side=='lower' else (u>=1-row.q,v>=1-row.q)
                require((int(x.sum()),int(y.sum()),int((x&y).sum()))==(row.US_count,row.CA_count,row.joint_count),'Independent period rank tail counts')
    for row in cal.loc[cal.model.str.startswith('GARCH_')].itertuples():
        family=row.model.split('__')[0].removeprefix('GARCH_');mask=frame.split.eq(row.split).to_numpy();key=1 if row.side=='lower' else 2
        a,b=[r[key][mask]<=math.log(row.q) for r in refs[family]]
        require((int(a.sum()),int(b.sum()),int((a&b).sum()))==(row.US_count,row.CA_count,row.joint_count),'Predictive PIT counts')
        np.testing.assert_allclose(row.expected_joint_count,row.n*row.model_joint_probability,atol=1e-12)
        np.testing.assert_allclose(row.model_joint_probability,row.q*row.model_conditional,atol=1e-12)
    diagnostic=read(table/'residual_diagnostics.csv');diagnostic_error=0.
    for row in diagnostic.itertuples():
        x=series[row.series][frame.split.eq(row.split).to_numpy(),0 if row.market=='US' else 1]
        if row.test=='LjungBox':
            values=x if row.transform=='return_or_residual' else (x-x.mean())**2
            statistic,pvalue=reference_ljungbox(values,row.lag)
        else:
            statistic,pvalue,n_eff=reference_arch(x,row.lag,ddof=1)
            require(n_eff==row.n,'ARCH effective count')
        diagnostic_error=max(diagnostic_error,abs(statistic-row.statistic))
        np.testing.assert_allclose(statistic,row.statistic,rtol=1e-9,atol=1e-8)
        np.testing.assert_allclose(pvalue,row.p_raw,rtol=1e-7,atol=1e-12)
    np.testing.assert_allclose(reference_holm(diagnostic.p_raw.tolist()),diagnostic.p_holm_all,rtol=1e-12,atol=1e-14)
    # Independent integration in latent return coordinates verifies all four
    # finite tail levels, using a different integration domain from production.
    finite=read(table/'model_finite_tails.csv');tail_error=0.
    for row in finite.loc[finite.model.str.startswith('GARCH_')].itertuples():
        cop=fits['copulas'][row.model];p=cop['parameters'];rho=p['rho']
        if cop['family']=='Gaussian':
            threshold=stats.norm.ppf(row.q)
            fun=lambda z:stats.norm.pdf(z)*stats.norm.cdf((threshold-rho*z)/math.sqrt(1-rho*rho))
        else:
            df=p['df'];threshold=stats.t.ppf(row.q,df)
            fun=lambda z:stats.t.pdf(z,df)*stats.t.cdf((threshold-rho*z)/math.sqrt((df+z*z)*(1-rho*rho)/(df+1)),df+1)
        value,_=integrate.quad(fun,-np.inf,threshold,epsabs=1e-11,epsrel=1e-10,limit=200)
        tail_error=max(tail_error,abs(value/row.q-row.conditional_tail))
        require(abs(value/row.q-row.conditional_tail)<1e-7,'Independent finite tail integral')
    allfits=[v for fam in fits['garch'].values() for v in fam.values()]+list(fits['copulas'].values())
    for fit in allfits:
        require(not fit['boundary_parameters'],'Boundary needs review')
        runs=fit['optimizer_runs'];require(all(r['success'] for r in runs),'Optimizer convergence')
        values=[r.get('mean_nll_percent_units',r.get('objective_mean_nll')) for r in runs]
        spread=max(values)-min(values);max_start_spread=max(max_start_spread,spread);require(spread<1e-6,'Multistart stability')
        optimizer_count+=len(runs)
    tests=subprocess.run([sys.executable,'-W','error::RuntimeWarning','-m','unittest','discover','-s','tests','-v'],cwd=ROOT,capture_output=True,text=True)
    (out/'unit_tests.txt').write_text(tests.stdout+tests.stderr);require(tests.returncode==0,'See unit_tests.txt')
    require(verify_inputs(ROOT,source)==before,'Original hashes after')
    result={'status':'passed','experiment':'3a','run_manifest_sha256':sha256(out/'run_manifest.json'),
        'checks':['unchanged raw/archive and E1/E2 artifacts','exact locked environment','all common intervals and split retained',
                  'all conditional variances vs scalar recurrence','all marginal densities and PIT vs independent conditional distributions',
                  'future/current return perturbation does not change current forecast','all GARCH joint scores vs conditional factorization',
                  'static scores identical to E2','independent period-rank tails','predictive tail counts and expectation identities',
                  'all residual diagnostics vs independent LB/ARCH/Holm formulas','finite tail probabilities vs latent-space integrals',
                  'stationarity/positive variance/positive definite copula constraints','all multistart optimizations converge without active bounds',
                  'unit tests including analytic limits and synthetic GARCH recovery'],
        'max_variance_reference_error':max_variance_error,'max_density_reference_error':max_density_error,
        'max_joint_score_reference_error':joint_error,'optimizer_runs':optimizer_count,'max_multistart_nll_spread':max_start_spread,
        'max_diagnostic_statistic_reference_error':diagnostic_error,'max_tail_integral_reference_error':tail_error,
        'synthetic_seed':{'entropy':c['master_seed'],'spawn_key':[c['validation_stream'],0]},
        'check_code_sha256':sha256(Path(__file__)),'test_source_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/'tests').glob('*.py'))},
        'unit_tests_sha256':sha256(out/'unit_tests.txt'),'pareto_fitted':False,'drawdown_simulation_executed':False}
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
