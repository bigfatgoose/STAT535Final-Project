"""Financial path mappings; no estimation or conditional MCMC kernels."""
import numpy as np
from scipy import stats,special

def innovations(latent,rho,copula_df,margin_df):
 """Three independent N(0,1) coordinates per step -> t copula -> unit-t.

 The third normal yields a chi-square mixing variable by inverse CDF.
 Shared mixing within each pair is essential to the t copula.
 """
 a=np.asarray(latent,float)
 if a.shape[-1]!=3 or not np.isfinite(a).all():raise ValueError('Finite three-coordinate latent required')
 u=special.ndtr(a[...,2]);mix=stats.chi2.ppf(u,copula_df)
 if np.any(mix<=0) or not np.isfinite(mix).all():raise ArithmeticError('Mixing inverse outside numerical range; no clipping')
 t=np.stack([a[...,0],rho*a[...,0]+np.sqrt(1-rho*rho)*a[...,1]],axis=-1)/np.sqrt(mix[...,None]/copula_df)
 z=np.empty_like(t)
 for j,df in enumerate(margin_df):
  small=stats.t.cdf(-abs(t[...,j]),copula_df)
  z[...,j]=np.where(t[...,j]<=0,stats.t.ppf(small,df),stats.t.isf(small,df))*np.sqrt((df-2)/df)
 if not np.isfinite(z).all():raise ArithmeticError('Nonfinite innovation')
 return z

def simulate(z,parameters,initial_variance):
 """First-step variance is known at origin; updates use simulated shocks."""
 z=np.asarray(z,float);n,H,k=z.shape
 h=np.empty((n,H+1,k));r=np.empty_like(z);h[:,0]=initial_variance
 for j,p in enumerate(parameters):
  for t in range(H):
   e=np.sqrt(h[:,t,j])*z[:,t,j];r[:,t,j]=p['mu']+e
   h[:,t+1,j]=p['omega']+p['alpha']*e*e+p['beta']*h[:,t,j]
 if not np.isfinite(r).all() or not np.isfinite(h).all() or np.any(h<=0):raise ArithmeticError('Invalid path; never discard or redraw')
 return r,h

def metrics(r,weight=.5,drawdown_threshold=.1,loss_threshold=.1):
 """Rebalance each step. Cumulative loss is 1-W_t, NOT drawdown."""
 r=np.asarray(r,float)
 if not 0<=weight<=1 or not np.isfinite(r).all():raise ValueError('Invalid inputs')
 if weight==0:g=r[...,1]
 elif weight==1:g=r[...,0]
 else:g=np.logaddexp(np.log(weight)+r[...,0],np.log1p(-weight)+r[...,1])
 logw=np.concatenate([np.zeros((*g.shape[:-1],1)),np.cumsum(g,axis=-1)],axis=-1)
 d=-np.expm1(logw-np.maximum.accumulate(logw,axis=-1))
 with np.errstate(over='raise'):loss=-np.expm1(logw)
 def touch(values,level):
  event=values[...,1:]>=level
  return np.where(event.any(axis=-1),event.argmax(axis=-1)+1,np.inf)
 return dict(log_wealth=logw,drawdown=d,cumulative_loss=loss,mdd=d.max(axis=-1),terminal_loss=loss[...,-1],tau_drawdown=touch(d,drawdown_threshold),tau_loss=touch(loss,loss_threshold))
