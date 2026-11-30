"""Frozen financial events and deterministic references for Experiments 4/6.

No fitting or MCMC. score(z) accepts independent standard normal coordinates.
Log-loss scores preserve event sets and remain continuous without exponentiating
large positive wealth. Numerical range failures raise; no clipping/redrawing.
"""
from pathlib import Path
import json
import numpy as np
from scipy import special, stats, integrate, optimize
from . import distributions as dist, yeojohnson, paths


def models(root):
    result = {}
    for name in ['experiment2', 'experiment2b_yeojohnson']:
        fits = json.loads((Path(root)/'reports'/name/'fits.json').read_text())
        for key, cop in fits['copulas'].items():
            family = key.split('__')[0]
            result[key] = dict(id=key, margins=[fits['margins'][family][m] for m in ['US','CA']], copula=cop)
    return result


def cdf(x, fit):
    fn = yeojohnson.evaluate if fit['family']=='YeoJohnsonNormal' else dist.evaluate_margin
    return np.exp(fn(np.asarray(x), fit)['logcdf'])


def ppf(u, fit):
    fn = yeojohnson.ppf if fit['family']=='YeoJohnsonNormal' else dist.margin_ppf
    return fn(np.asarray(u), fit)


def conditional_cdf(v, u, cop):
    """dC(u,v)/du. Conditional t has df nu+1, not nu."""
    if v <= 0: return 0.0
    if v >= 1: return 1.0
    p = cop['parameters']; rho = p['rho']
    if cop['family']=='Gaussian':
        x,y=special.ndtri(u),special.ndtri(v)
        return float(special.ndtr((y-rho*x)/np.sqrt(1-rho*rho)))
    nu=p['df'];x,y=special.stdtrit(nu,u),special.stdtrit(nu,v)
    return float(special.stdtr(nu+1,(y-rho*x)/np.sqrt((nu+x*x)*(1-rho*rho)/(nu+1))))


def segmented_quad(fn, points, epsabs=1e-13, epsrel=1e-9):
    """Sum local errors; QUADPACK diagnostics are estimates, not rigorous bounds."""
    points=sorted(set(points)); vals=[];errs=[];calls=0
    for a,b in zip(points[:-1],points[1:]):
        ans=integrate.quad(fn,a,b,epsabs=epsabs*(b-a),epsrel=epsrel,limit=250,full_output=1)
        if len(ans)>3: raise ArithmeticError('Quadrature warning: '+ans[3])
        val,err,info=ans;vals.append(val);errs.append(err);calls+=info['neval']
    return float(sum(vals)),float(sum(errs)),calls


def joint_reference(u,v,cop,rtol=1e-4):
    """Scaled lower-tail integration, swapped variable and extra tail splits."""
    grid=[0,1e-6,1e-4,.01,.1,.5,.9,1]
    p,e,n=segmented_quad(lambda t:conditional_cdf(v,u*t,cop),grid,epsabs=1e-15)
    p*=u;e*=u
    q,f,m=segmented_quad(lambda t:conditional_cdf(u,v*t,cop),[0,1e-8,1e-5,.001,.05,.25,.75,.99,1],epsabs=1e-16,epsrel=1e-10)
    q*=v;f*=v
    rel=abs(p-q)/max(p,q,np.finfo(float).tiny)
    ok=p>0 and rel<=rtol and max(e,f)/p<=rtol
    return dict(probability=p,alternate=q,absolute_error_estimate=max(e,f,abs(p-q)),relative_discrepancy=rel,relative_error_estimate=max(e,f)/p,validated=bool(ok),integrand_calls=n+m,reference_type='validated_numerical_reference' if ok else 'unvalidated_numerical_estimate')


def portfolio_integral(ell,w,model,swap=False,fine=False):
    """P(w exp(X)+(1-w)exp(Y)<=1-ell) via conditional integration.

    u=F_X(x), then u=u_max*t. Breakpoints resolve both marginal tails
    and the transition near the loss threshold rather than hoping adaptive
    quadrature discovers a narrow event region.
    """
    margins=model['margins'][::-1] if swap else model['margins']; w=1-w if swap else w
    if w==0:return float(cdf(np.log1p(-ell),margins[1])),0.,0
    if w==1:return float(cdf(np.log1p(-ell),margins[0])),0.,0
    if not 0<ell<1: raise ValueError('Loss threshold must be in (0,1)')
    xmax=np.log1p(-ell)-np.log(w);umax=float(cdf(xmax,margins[0]))
    def fn(t):
        x=float(ppf(umax*t,margins[0]))
        # b(x)=log(1-ell)+log(1-exp(x-xmax))-log(1-w).
        if x>=xmax:return 0.
        b=np.log1p(-ell)+np.log(-np.expm1(x-xmax))-np.log1p(-w)
        return conditional_cdf(float(cdf(b,margins[1])),umax*t,model['copula'])
    grid=[0,1e-10,1e-8,1e-6,1e-4,.001,.01,.1,.5,.9,.99,.999,1]
    for level in [np.log1p(-ell),0.]:
        t=float(cdf(level,margins[0]))/umax
        if 0<t<1:grid.append(t)
    if fine:grid += [1e-12,1e-9,1e-7,1e-5,.0005,.005,.05,.25,.75,.95,.995,.9999,.99999]
    p,e,n=segmented_quad(fn,grid,epsabs=1e-14 if fine else 1e-13,epsrel=1e-10 if fine else 1e-9)
    return p*umax,e*umax,n


def portfolio_reference(ell,w,model,rtol=1e-4):
    runs=[portfolio_integral(ell,w,model),portfolio_integral(ell,w,model,True),portfolio_integral(ell,w,model,False,True)]
    vals=np.array([r[0] for r in runs]);p=float(vals[0]);spread=float(np.ptp(vals));err=max(spread,max(r[1] for r in runs))
    return dict(probability=p,alternate_probabilities=vals[1:].tolist(),absolute_error_estimate=err,relative_discrepancy=spread/p,validated=bool(p>0 and err/p<=rtol),integrand_calls=sum(r[2] for r in runs),reference_type='validated_numerical_reference' if p>0 and err/p<=rtol else 'unvalidated_numerical_estimate')


def calibrate(target,w,model):
    root=optimize.brentq(lambda ell:np.log(portfolio_integral(ell,w,model)[0])-np.log(target),1e-5,.999,xtol=2e-12)
    ref=portfolio_reference(root,w,model)
    if not ref['validated'] or abs(ref['probability']/target-1)>1e-4:raise ArithmeticError('Reference calibration failed')
    return root,ref


def static_returns(z,model):
    """2 normals for Gaussian copula; 3 normals for t copula mixing."""
    z=np.asarray(z,float);p=model['copula']['parameters'];rho=p['rho']
    t=np.stack([z[...,0],rho*z[...,0]+np.sqrt(1-rho*rho)*z[...,1]],axis=-1)
    if model['copula']['family']=='Gaussian':u=special.ndtr(t)
    else:
        nu=p['df'];q=stats.chi2.ppf(special.ndtr(z[...,2]),nu)
        if np.any(q<=0) or not np.isfinite(q).all():raise ArithmeticError('Latent mixing outside representable range')
        t=t/np.sqrt(q[...,None]/nu);u=special.stdtr(nu,t)
    if np.any((u<=0)|(u>=1)):raise ArithmeticError('CDF endpoint cannot be inverted; no clipping')
    r=np.stack([ppf(u[...,j],model['margins'][j]) for j in range(2)],axis=-1)
    if not np.isfinite(r).all():raise ArithmeticError('Nonfinite static return')
    return r


def portfolio_score(r,w):
    """Continuous score -log(gross portfolio return); threshold -log(1-loss)."""
    if w==0:return -r[...,1]
    if w==1:return -r[...,0]
    return -np.logaddexp(np.log(w)+r[...,0],np.log1p(-w)+r[...,1])


def path_scores(z,state,w=.5):
    a=np.asarray(z,float);horizon=a.shape[-1]//3
    if a.shape[-1]!=3*horizon:raise ValueError('Dimension must be 3H')
    cp=state['copula'];innov=paths.innovations(a.reshape(-1,horizon,3),cp['rho'],cp['df'],[p['df'] for p in state['parameters']])
    r,h=paths.simulate(innov,state['parameters'],state['first_step_variance'])
    increments=-portfolio_score(r,w)
    lw=np.concatenate([np.zeros((len(r),1)),np.cumsum(increments,axis=1)],axis=1)
    return {'mdd':np.max(np.maximum.accumulate(lw,axis=1)-lw,axis=1),'terminal_loss':-lw[:,-1]}


def score(z,event):
    """Uniform E6 interface. Events include full frozen models and initial state.

    All event sets are score(z)>=target_threshold; all scores are continuous
    on the mathematical normal space. Finite floating-point limits raise.
    Conditional probability is a ratio of separately registered events.
    """
    a=np.asarray(z,float);single=a.ndim==1;a=np.atleast_2d(a)
    if a.shape[1]!=event['latent_dimension'] or not np.isfinite(a).all():raise ValueError('Wrong or nonfinite latent coordinates')
    if event['kind'] in ['mdd','terminal_loss']:
        s=path_scores(a,event['initial_state'],event['weight'])[event['kind']]
    else:
        r=static_returns(a,event['model'])
        if event['kind']=='portfolio':s=portfolio_score(r,event['weight'])
        elif event['kind']=='joint':s=np.minimum(event['return_thresholds'][0]-r[:,0],event['return_thresholds'][1]-r[:,1])
        elif event['kind']=='marginal':s=event['return_threshold']-r[:,event['asset']]
        else:raise ValueError(event['kind'])
    return float(s[0]) if single else s


def binomial_summary(k,n):
    lo=0. if k==0 else stats.beta.ppf(.025,k,n-k+1)
    hi=1. if k==n else stats.beta.ppf(.975,k+1,n-k)
    return dict(hits=int(k),n=int(n),estimate=k/n,ci95_low=float(lo),ci95_high=float(hi),zero_hit_upper95_one_sided=float(-np.expm1(np.log(.05)/n)) if k==0 else None)


def rng(seed,*keys):
    return np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(4,*keys)))
