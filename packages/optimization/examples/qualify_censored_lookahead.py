"""Independent Sobol/inclusion-exclusion reference, including exact censored-event mixture."""
import itertools
import json
import time
import numpy as np
from scipy.special import ndtr, ndtri, log_ndtr
from scipy.integrate import quad
from scipy.stats import qmc
from fluxcommon_optimization import evaluate_pareto_lookahead, refine_pareto_lookahead

CASES = [
 ('two_exp_exact',[[.25,.6]], [[-.45,.4],[-.65,.55]],[[.35,.4],[.4,.3]],[-.8,.7],[.07,.07],['survival','inverse-exp'],'exact'),
 ('two_exp_censored',[[.25,.6]], [[-.45,.4],[-.65,.55]],[[.35,.4],[.4,.3]],[-.8,.7],[.07,.07],['survival','inverse-exp'],'first-survival-censored'),
 ('censor_frequent',[[.2,.45],[.4,.3]], [[.15,.65],[-.1,.45],[.1,.7]],[[.6,.2],[.5,.2],[.7,.25]],[-.45,.7],[.045,.05,.055],['survival','identity'],'first-survival-censored'),
 ('three_exp_censored',[[.3,.5,.5],[.5,.4,.35]], [[-.4,.65,.4],[-.2,.5,.3],[-.55,.6,.6]],[[.4,.2,.4],[.5,.2,.3],[.45,.18,.35]],[-.4,.7,-.3],[.05,.055,.055],['survival','identity','inverse-exp'],'first-survival-censored'),
 ('eight_actions',[[.35,.7,.65],[.5,.5,.5]], [[-.35-.07*i,.45+.04*i,.25+.045*i] for i in range(8)],[[.35+.015*i,.15,.25] for i in range(8)],[.65,.5,.4],[.055+.003*i for i in range(8)],['survival','identity','inverse-exp'],'first-survival-censored'),
]
# Deliberate cost stress of an existing case, not independent held-out data.
CASES.append(('censor_high_cost',*CASES[2][1:5],[.075,.08,.085],*CASES[2][6:]))
SEEDS=(101,211,307,401)
COUNTS=(16,64,256,1024)


def transform(x, mode):
    if mode == 'identity':
        return np.clip(x,0,1)
    if mode == 'survival':
        return -np.expm1(np.minimum(x,0))
    return np.exp(-np.maximum(x,0))


def trunc(m,s,t,mode):
    s0=np.where(s>1e-14,s,1.)
    if mode=='identity':
        a,b=-m/s0,(t-m)/s0
        phi=lambda z:np.exp(-z*z/2)/np.sqrt(2*np.pi)
        v=m*(ndtr(b)-ndtr(a))+s0*(phi(a)-phi(b))+t*ndtr(-b)
    elif mode=='survival':
        with np.errstate(divide='ignore'):
            a=np.log1p(-t)
        b=(a-m)/s0; z=-m/s0
        v=t*ndtr(b)+ndtr(z)-ndtr(b)-np.exp(m+s0*s0/2)*(ndtr(z-s0)-ndtr(b-s0))
    else:
        with np.errstate(divide='ignore'):
            a=-np.log(t)
        b=(a-m)/s0
        v=t*ndtr(b)+np.exp(-m+s0*s0/2)*ndtr(-b-s0)
    return np.where(s>1e-14,np.clip(v,0,t),np.minimum(t,transform(m,mode)))


def product(m,s,t,modes):
    t=np.broadcast_to(t,np.broadcast_shapes(np.shape(m),np.shape(t)))
    return np.prod([trunc(m[...,k],s[...,k],t[...,k],mode) for k,mode in enumerate(modes)],axis=0)


def gain(m,s,frontier,modes):
    out=product(m,s,1.,modes)
    for k in range(1,len(frontier)+1):
        for group in itertools.combinations(frontier,k):
            overlap=group[0]
            for point in group[1:]:
                overlap=np.minimum(overlap,point)
            out=out+(-1)**k*product(m,s,overlap,modes)
    return np.maximum(0,out)


def reference(case,seed,power=15):
    name,f,m,s,r,c,modes,mode=case
    f,m,s,r,c=map(np.asarray,(f,m,s,r,c))
    n,d=m.shape
    z=ndtri(qmc.Sobol(d,scramble=True,seed=seed).random_base2(power))
    results=[]; exact=[]
    for i in range(n):
        one=float(gain(m[i],s[i],f,modes))-c[i]
        latent=m[i]+s[i]*z
        fantasy=np.stack([transform(latent[:,k],t) for k,t in enumerate(modes)],axis=1)
        a=-m[i,0]/s[i,0]
        event_prob=ndtr(-a) if mode!='exact' else 0.
        mask=(z[:,0]<a) if mode!='exact' else np.ones(len(z),bool)
        future=np.zeros(len(z)); censored_best=0.; mixture_best=0.
        for j in range(n):
            if i==j:
                continue
            conditional_mean=m[j]+r*s[j]*z
            conditional_sd=s[j]*np.sqrt(1-r*r)
            g=gain(conditional_mean,conditional_sd,[*f,fantasy],modes)-c[j]
            future=np.maximum(future,g)
            if event_prob>0:
                mills=np.exp(-a*a/2-.5*np.log(2*np.pi)-log_ndtr(-a))
                cm=m[j].copy(); cs=s[j].copy()
                cm[0]+=r[0]*s[j,0]*mills
                cs[0]*=np.sqrt(max(0,1-r[0]**2*mills*(mills-a)))
                censored_best=max(censored_best,float(gain(cm,cs,f,modes))-c[j])
                # Integrate the conditional gain before choosing the second action:
                # a censored observation reveals the event, not the latent value.
                def integrand(x):
                    cm=m[j].copy(); cs=s[j].copy()
                    cm[0]+=r[0]*s[j,0]*x
                    cs[0]*=np.sqrt(1-r[0]**2)
                    return float(gain(cm,cs,f,modes))*np.exp(-x*x/2)/np.sqrt(2*np.pi)
                mixture=quad(integrand,a,np.inf,epsabs=1e-9)[0]/event_prob
                mixture_best=max(mixture_best,mixture-c[j])
        noncensored=float(np.mean(future*mask))
        results.append(one+noncensored+event_prob*censored_best)
        exact.append(one+noncensored+event_prob*mixture_best)
    return results,exact


def main():
    rows=[]
    for case in CASES:
        name,f,m,s,r,c,modes,mode=case
        m,s,r,c=map(np.asarray,(m,s,r,c));n,d=m.shape
        refs=np.array([reference(case,seed) for seed in SEEDS])
        oracle,mixture=refs.mean(axis=0)
        probes=[dict(channels=[dict(mean=float(mu),sd=float(sd),transform=t)
                for mu,sd,t in zip(me,st,modes)],cost=float(co)) for me,st,co in zip(m,s,c)]
        cov=[]
        for k in range(d):
            corr=np.full((n,n),r[k]);np.fill_diagonal(corr,1.)
            cov.append((corr*np.outer(s[:,k],s[:,k])).tolist())
        opts=dict(dimensions=d,observation_mode=mode,timeout_seconds=60)
        fixed={}; wall={}
        for count in COUNTS:
            start=time.perf_counter()
            fixed[count]=[x['net'] for x in evaluate_pareto_lookahead(f,probes,cov,fantasy_count=count,**opts)]
            wall[count]=time.perf_counter()-start
        start=time.perf_counter()
        adapt=refine_pareto_lookahead(f,probes,cov,initial_fantasy_count=16,
            max_fantasy_count=1024,absolute_tolerance=.001,**opts)
        aw=time.perf_counter()-start
        row=dict(name=name,oracle=oracle.tolist(),exact_censored_mixture=mixture.tolist(),
            reference_spread=float(np.max(np.ptp(refs,axis=0))),fixed=fixed,wall=wall,adapt=adapt,adapt_wall=aw,
            adapt_error=float(np.max(np.abs(np.array([x['net'] for x in adapt['values']])-oracle))),
            censor_approximation_error=float(np.max(np.abs(mixture-oracle))))
        rows.append(row)
        print(json.dumps(row,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
