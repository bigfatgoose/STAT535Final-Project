"""Revision of zhangzhaoyue2006's 40dae9d Experiment 6, not a new model.

Retains the upstream prior-filter / system-filter MMA and D-direction lifted
MMA construction. Batched across independent seed chains; replaces the old
financial evaluator with frozen E4 score(), adds random-scan coordinate MH,
corrects tied seeds, and makes budget/stall/numerical failures explicit.
Upstream source and results: reports/experiment6_revision/upstream/.
"""
from __future__ import annotations
import time
import numpy as np
from scipy import stats
from .experiment4 import score as financial_score, binomial_summary


class BudgetExceeded(RuntimeError):
    pass


class ScoreCounter:
    """Count actual mathematical score evaluations, not vectorized Python calls."""
    def __init__(self,event,cap):
        self.event=event;self.cap=int(cap);self.calls=0
    def __call__(self,z):
        z=np.atleast_2d(z);n=len(z)
        if self.calls+n>self.cap:raise BudgetExceeded('model_call_cap')
        self.calls+=n
        if self.event['kind']=='analytic_linear':out=z.sum(axis=1)/np.sqrt(z.shape[1])
        elif self.event['kind']=='analytic_chi2':out=np.sum(z*z,axis=1)
        else:out=financial_score(z,self.event)
        if not np.isfinite(out).all():raise ArithmeticError('nonfinite_score')
        return np.asarray(out,float)


def transition(x,v,s,b,method,step,refresh,score,rng,draws=None):
    """One simultaneous transition of independent chains.

    MMA: independent scalar MH filters against phi, then ONE full subset test.
    Lifted MMA: half-normal directional proposals, local rejection flips, and
    global reversal R(x,v)=(x,-v) on subset rejection (upstream construction).
    Direction refresh preserves the augmented target, but the composition is
    only claimed invariant, not automatically skew reversible as a whole.
    Coordinate MH: uniform random coordinate and symmetric scalar proposal;
    including the subset indicator gives a reversible random-scan mixture.
    """
    n,d=x.shape;v=v.copy();draws={} if draws is None else draws
    if method=='nonrev_lifted_ss':
        refresh_mask=draws.get('refresh_mask')
        if refresh_mask is None:refresh_mask=rng.random(n)<refresh
        if refresh_mask.any():v[refresh_mask]=rng.choice([-1,1],size=(int(refresh_mask.sum()),d))
    noise=draws.get('noise')
    if method=='coordinate_mh_ss':
        coords=draws.get('coordinates')
        if coords is None:coords=rng.integers(d,size=n)
        if noise is None:noise=rng.normal(size=n)
        proposal=x.copy();idx=np.arange(n);proposal[idx,coords]+=step*noise
        logr=-.5*(proposal[idx,coords]**2-x[idx,coords]**2)
        uniforms=draws.get('uniforms')
        if uniforms is None:uniforms=rng.random(n)
        ok=np.log(np.maximum(uniforms,np.finfo(float).tiny))<np.minimum(0,logr)
        candidate=x.copy();candidate[idx[ok],coords[ok]]=proposal[idx[ok],coords[ok]]
        v_candidate=v.copy();prior_num=int(ok.sum());prior_den=n
    else:
        if noise is None:noise=rng.normal(size=(n,d))
        proposal=x+step*(v*np.abs(noise) if method=='nonrev_lifted_ss' else noise)
        logr=-.5*(proposal*proposal-x*x)
        uniforms=draws.get('uniforms')
        if uniforms is None:uniforms=rng.random((n,d))
        ok=np.log(np.maximum(uniforms,np.finfo(float).tiny))<np.minimum(0,logr)
        candidate=np.where(ok,proposal,x)
        v_candidate=np.where(ok,v,-v) if method=='nonrev_lifted_ss' else v.copy()
        prior_num=int(ok.sum());prior_den=n*d
    changed=np.any(candidate!=x,axis=1)
    cand_score=s.copy()
    if changed.any():cand_score[changed]=score(candidate[changed])
    inside=cand_score>=b
    new_x=np.where(inside[:,None],candidate,x);new_s=np.where(inside,cand_score,s)
    new_v=np.where(inside[:,None],v_candidate,-v) if method=='nonrev_lifted_ss' else v
    moved=changed&inside
    return new_x,new_v,new_s,dict(proposals=n,prior_accepted=prior_num,prior_proposals=prior_den,subset_accepted=int(inside.sum()),position_moved=int(moved.sum()),direction_flips=int((new_v!=v).sum()) if method=='nonrev_lifted_ss' else 0)


def lag_acf(chains,max_lag=8):
    """Within-chain pooled score ACF, never concatenate unrelated chains."""
    values=np.concatenate(chains);mean=float(values.mean());variance=float(np.mean((values-mean)**2))
    if variance<=1e-24:return []
    out=[]
    for k in range(1,min(max_lag,max(map(len,chains))-1)+1):
        pairs=[(a[:-k]-mean)*(a[k:]-mean) for a in chains if len(a)>k]
        out.append(float(np.concatenate(pairs).mean()/variance))
    return out


def indicator_diagnostic(chains,threshold,p,n):
    """Au-Beck-style WITHIN-level diagnostic, with unequal chain lengths.

    gamma = 2 sum_lag sum_chain sum_t (I_t-p)(I_t+k-p)/(N p(1-p)).
    Preserves negative correlations; does not silently clamp gamma to zero.
    Finite short-chain estimates and cross-level dependence limit reliability.
    ESS refers to a level indicator only, never to the product estimator.
    """
    if not 0<p<1:return dict(gamma=None,level_indicator_ess=None,variance_factor=None)
    if chains is None:return dict(gamma=0.,level_indicator_ess=float(n),variance_factor=1.)
    centered=[(np.asarray(a)>=threshold).astype(float)-p for a in chains]
    cross=0.
    for a in centered:
        for k in range(1,len(a)):cross+=float(np.dot(a[:-k],a[k:]))
    gamma=2*cross/(n*p*(1-p));factor=1+gamma
    return dict(gamma=gamma,variance_factor=factor,level_indicator_ess=float(n/factor) if factor>0 else None)


def seed_indices(values,threshold,rng):
    """Retain ALL qualifying observations, including duplicates at a tie.

    Random order avoids selecting sorted extreme scores as a privileged subset.
    Every retained seed is used; chain lengths differ by at most one.
    """
    return rng.permutation(np.flatnonzero(values>=threshold))


def subset_simulation(event,method,rng,n=500,p0=.1,step=.8,refresh=.05,cap=5000,max_levels=12):
    start=time.perf_counter();d=event['latent_dimension'];target=event['target_threshold'];counter=ScoreCounter(event,cap)
    result=dict(status='started',estimate=None,model_calls=0,levels=[],method=method,score_acf_by_level=[],ci95=None)
    aggregate=dict(proposals=0,prior_accepted=0,prior_proposals=0,subset_accepted=0,position_moved=0,direction_flips=0)
    product=1.;prev=-np.inf;chains=None;delta2=0.;diag_valid=True
    try:
        x=rng.normal(size=(n,d));s=counter(x)
        for level in range(max_levels):
            kth=max(1,int(round(n*p0)));candidate=float(np.partition(s,n-kth)[n-kth]);b=min(candidate,target)
            final=candidate>=target
            keep=seed_indices(s,b,rng);p=len(keep)/n
            diag=indicator_diagnostic(chains,b,p,n)
            row=dict(level=level+1,threshold=b,conditional_fraction=p,seed_count=len(keep),final=final,model_calls_before=counter.calls,**diag)
            result['levels'].append(row)
            if not final and b<=prev:
                result['status']='stalled_threshold';break
            product*=p
            if 0<p<1:
                factor=diag['variance_factor']
                if factor is None or factor<=0:diag_valid=False
                else:delta2+=(1-p)*factor/(n*p)
            if final:
                result.update(status='completed',estimate=product)
                if diag_valid and delta2>0:
                    width=1.96*np.sqrt(np.log1p(delta2));result['ci95']=[float(product*np.exp(-width)),float(min(1.,product*np.exp(width)))];result['estimated_cov']=float(np.sqrt(delta2))
                else:result['estimated_cov']=None
                break
            if level==max_levels-1:
                result['status']='max_levels';break
            if not len(keep) or len(keep)==n:
                result['status']='no_subdivision';break
            # All seeds equally represented up to one extra draw, allocated randomly.
            ns=len(keep);lengths=np.full(ns,n//ns,dtype=int);lengths[:n%ns]+=1
            cx=x[keep].copy();cs=s[keep].copy();v=rng.choice([-1,1],size=(ns,d))
            lists=[[float(t)] for t in cs];newx=[cx.copy()];news=[cs.copy()]
            for t in range(1,int(lengths.max())):
                active=np.flatnonzero(lengths>t)
                xx,vv,ss,counts=transition(cx[active],v[active],cs[active],b,method,step,refresh,counter,rng)
                cx[active]=xx;v[active]=vv;cs[active]=ss
                for k,val in zip(active,ss):lists[int(k)].append(float(val))
                newx.append(xx.copy());news.append(ss.copy())
                for k,val in counts.items():aggregate[k]+=val
            x=np.concatenate(newx);s=np.concatenate(news);assert len(x)==n and np.all(s>=b)
            chains=[np.array(a) for a in lists];result['score_acf_by_level'].append(lag_acf(chains));prev=b
        else:result['status']='max_levels'
    except BudgetExceeded:result['status']='budget_exhausted'
    except (ArithmeticError,ValueError,FloatingPointError) as exc:
        result.update(status='numerical_failure',error=str(exc))
    result.update(model_calls=counter.calls,seconds=time.perf_counter()-start,**aggregate)
    result['subset_acceptance']=aggregate['subset_accepted']/aggregate['proposals'] if aggregate['proposals'] else None
    result['position_move_rate']=aggregate['position_moved']/aggregate['proposals'] if aggregate['proposals'] else None
    result['prior_acceptance']=aggregate['prior_accepted']/aggregate['prior_proposals'] if aggregate['prior_proposals'] else None
    return result


def direct_mc(event,rng,n=5000,batch=1000):
    t=time.perf_counter();score=ScoreCounter(event,n);hits=0
    try:
        for offset in range(0,n,batch):
            size=min(batch,n-offset);hits+=int((score(rng.normal(size=(size,event['latent_dimension'])))>=event['target_threshold']).sum())
        b=binomial_summary(hits,n)
        return dict(status='completed',method='direct_mc',estimate=b['estimate'],hits=hits,model_calls=score.calls,seconds=time.perf_counter()-t,ci95=[b['ci95_low'],b['ci95_high']],zero_hit_upper95_one_sided=b['zero_hit_upper95_one_sided'],levels=[],score_acf_by_level=[],estimated_cov=np.sqrt((1-b['estimate'])/(n*b['estimate'])) if hits else None)
    except (ArithmeticError,ValueError,FloatingPointError) as exc:
        return dict(status='numerical_failure',method='direct_mc',estimate=None,error=str(exc),model_calls=score.calls,seconds=time.perf_counter()-t,ci95=None,levels=[])


def make_events(registry,config):
    """Original 20D linear case retained; additions are predefined validation."""
    result=[]
    specs=[('analytic_linear',20,1e-4)]+[(kind,d,p) for kind in ['analytic_linear','analytic_chi2'] for d in config['analytic_dimensions'] for p in config['analytic_probabilities']]
    for kind,d,p in specs:
        b=float(stats.norm.isf(p) if kind=='analytic_linear' else stats.chi2.isf(p,d))
        result.append(dict(id=f'{kind}_d{d}_p{p:g}',kind=kind,latent_dimension=d,target_threshold=b,initial_state=None,model={'distribution':'independent_standard_normal'},reference={'reference_type':'analytic_truth','probability':p,'absolute_error_estimate':0.}))
    reg={e['id']:e for e in registry}
    result += [reg[k] for k in config['portfolio_event_ids']+config['path_event_ids']]
    return result
