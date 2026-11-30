"""Yeo-Johnson normal on fixed percentage log returns; normalized on R."""
import numpy as np
from scipy import stats, special, optimize

def evaluate(r,fit):
 p=fit['parameters'];x=np.asarray(r)*fit['input_multiplier'];l=p['lambda']
 y=stats.yeojohnson(x,l);z=(y-p['loc'])/p['scale']
 jac=(l-1)*np.sign(x)*np.log1p(abs(x))+np.log(fit['input_multiplier'])
 return dict(logpdf=stats.norm.logpdf(z)-np.log(p['scale'])+jac,logcdf=special.log_ndtr(z),logsf=special.log_ndtr(-z),normal_score=z)

def ppf(q,fit):
 p=fit['parameters'];l=p['lambda'];y=p['loc']+p['scale']*special.ndtri(q)
 x=np.empty_like(y);pos=y>=0
 x[pos]=np.expm1(y[pos]) if l==0 else np.expm1(np.log1p(l*y[pos])/l)
 k=2-l
 x[~pos]=-np.expm1(-y[~pos]) if k==0 else -np.expm1(np.log1p(-k*y[~pos])/k)
 return x/fit['input_multiplier']

def fit_margin(r,config):
 r=np.asarray(r);factor=config['input_multiplier'];x=factor*r
 def objective(l):return -float(stats.yeojohnson_llf(l,x)/len(x))
 runs=[];candidates=[(objective(l),l) for l in [0.,1.,2.]]
 for interval in config['profile_intervals']:
  result=optimize.minimize_scalar(objective,bounds=interval,method='bounded',options=config['scalar_optimizer'])
  runs.append(dict(success=bool(result.success),solution=float(result.x),objective_mean_nll=float(result.fun),interval=interval))
  if not result.success:raise RuntimeError('Profile optimization failed')
  candidates.append((float(result.fun),float(result.x)))
 _,l=min(candidates);y=stats.yeojohnson(x,l)
 return dict(family='YeoJohnsonNormal',parameters=dict(loc=float(y.mean()),scale=float(y.std()),**{'lambda':l}),k=3,training_n=len(r),input_multiplier=factor,optimizer_runs=runs,boundary_parameters=['lambda'] if min(l,2-l)<1e-5 else [],estimator='training_profile_MLE_fixed_percentage_units')
