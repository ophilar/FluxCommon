"""Independent exact-observation multi-axis numerical reference.

Uses scrambled Sobol integration and inclusion-exclusion of dominated
rectangles, rather than the shared engine's Halton and uncovered boxes.
The boundary panel is exploratory, selected after finding a reference root.
"""
import itertools
import json
import time

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from fluxcommon_optimization import evaluate_pareto_lookahead, refine_pareto_lookahead

CASES = [
    ('2d_anticorrelated', [[.4,.6]], [[.46,.55],[.51,.53]], [[.25,.2],[.22,.23]], [-.9,-.7], [.035,.035]),
    ('2d_independent', [[.4,.6],[.6,.35]], [[.52,.54],[.66,.38]], [[.2,.18],[.15,.17]], [0,0], [.07,.07]),
    ('2d_positive', [[.5,.5]], [[.55,.55],[.6,.45]], [[.2,.25],[.24,.2]], [.9,.8], [.065,.065]),
    ('2d_three', [[.45,.55],[.7,.25]], [[.6,.45],[.48,.65],[.7,.4]], [[.2,.2],[.2,.15],[.14,.21]], [-.45,.6], [.05,.055,.06]),
    ('3d_independent', [[.5,.5,.5]], [[.55,.55,.55],[.65,.45,.6]], [[.2,.2,.2],[.18,.22,.25]], [0,0,0], [.06,.06]),
    ('3d_mixed', [[.55,.5,.4],[.35,.7,.6]], [[.6,.55,.6],[.45,.67,.65],[.65,.42,.68]], [[.2,.2,.2],[.18,.16,.21],[.21,.23,.18]], [-.45,.7,0], [.06,.06,.06]),
    ('3d_boundary', [[.8,.9,.7]], [[1.05,.85,.9],[.9,1.1,.8]], [[.25,.25,.2],[.2,.3,.25]], [-.8,.7,-.8], [.12,.12]),
    ('2d_higher_cost', [[.4,.6]], [[.46,.55],[.51,.53]], [[.25,.2],[.22,.23]], [-.9,-.7], [.083,.083]),
]
BOUNDARY_COSTS = (.124614, .125914, .126314, .127614)
COUNTS = (16, 64, 256, 1024)
SEEDS = (101, 211, 307, 401)


def truncated(mean, sd, t):
    """E[min(t, clip(X,0,1))], with independent truncated normal moments."""
    s = np.where(sd > 1e-14, sd, 1.)
    a, b = -mean/s, (t-mean)/s
    def phi(z):
        return np.exp(-z*z/2)/np.sqrt(2*np.pi)
    value = mean*(ndtr(b)-ndtr(a)) + s*(phi(a)-phi(b)) + t*ndtr(-b)
    return np.where(sd > 1e-14, np.clip(value,0,t), np.minimum(t,np.clip(mean,0,1)))


def gain(mean, sd, frontier):
    base = np.prod(truncated(mean,sd,1.),axis=-1)
    for k in range(1,len(frontier)+1):
        for group in itertools.combinations(frontier,k):
            overlap = group[0]
            for point in group[1:]:
                overlap = np.minimum(overlap,point)
            base += (-1)**k*np.prod(truncated(mean,sd,overlap),axis=-1)
    return np.maximum(0,base)


def reference(frontier, means, sds, rhos, costs, seed, power=16):
    z = ndtri(qmc.Sobol(means.shape[1],scramble=True,seed=seed).random_base2(power))
    result = []
    for i in range(len(means)):
        one = float(gain(means[i],sds[i],frontier))-costs[i]
        fantasy = np.clip(means[i]+sds[i]*z,0,1)
        future = np.zeros(len(z))
        for j in range(len(means)):
            if i == j:
                continue
            conditional_mean = means[j]+rhos*sds[j]*z
            conditional_sd = sds[j]*np.sqrt(1-rhos*rhos)
            future = np.maximum(future,gain(conditional_mean,conditional_sd,[*frontier,fantasy])-costs[j])
        result.append(one+float(np.mean(future)))
    return result


def evaluate_case(case, *, fixed=True):
    name, frontier, means, sds, rhos, costs = case
    frontier,means,sds,rhos,costs = map(np.asarray,(frontier,means,sds,rhos,costs))
    n,d = means.shape
    refs = np.array([reference(frontier,means,sds,rhos,costs,seed) for seed in SEEDS])
    oracle, spread = refs.mean(axis=0), np.ptp(refs,axis=0)
    probes = [dict(channels=[dict(mean=float(m),sd=float(s),transform='identity')
                for m,s in zip(mu,sd,strict=True)],cost=float(c))
              for mu,sd,c in zip(means,sds,costs,strict=True)]
    cov = []
    for k in range(d):
        corr = np.full((n,n),rhos[k])
        np.fill_diagonal(corr,1.)
        cov.append((corr*np.outer(sds[:,k],sds[:,k])).tolist())
    opts = dict(dimensions=d,observation_mode='exact',timeout_seconds=30)
    values = {}
    start = time.perf_counter()
    if fixed:
        for count in COUNTS:
            batch = evaluate_pareto_lookahead(frontier.tolist(),probes,cov,fantasy_count=count,**opts)
            values[count] = [v['net'] for v in batch]
    fixed_wall = time.perf_counter()-start
    start = time.perf_counter()
    adapt = refine_pareto_lookahead(frontier.tolist(),probes,cov,initial_fantasy_count=16,
        max_fantasy_count=1024,absolute_tolerance=.001,**opts)
    adapt_wall = time.perf_counter()-start
    net = [v['net'] for v in adapt['values']]
    return dict(name=name,oracle=oracle.tolist(),spread=spread.tolist(),fixed=values,adapt=adapt,
        adapt_error=float(np.max(np.abs(net-oracle))),fixed_wall=fixed_wall,adapt_wall=adapt_wall)


def main():
    results = [evaluate_case(case) for case in CASES]
    boundary = [evaluate_case((f'boundary_{cost}',*CASES[0][1:-1],[cost,cost]),fixed=False)
                for cost in BOUNDARY_COSTS]
    print(json.dumps(dict(cases=results,boundary=boundary),indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
