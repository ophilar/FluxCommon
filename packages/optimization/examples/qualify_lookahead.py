"""Independent numerical oracle for two-action, one-axis exact observation.

Run against an explicitly admitted installed wheel with SciPy available.
The reference integrates conditional Gaussian survival probabilities; it
does not supply proposals to the production optimizer.
"""
import json
import math
import time

from scipy.integrate import quad
from scipy.special import ndtr

from fluxcommon_optimization import evaluate_pareto_lookahead


CASES = [
    ("anticorrelated", .5, (.45,.25,.085), (.45,.25,.085), -1.),
    ("independent", .5, (.45,.25,.085), (.45,.25,.085), 0.),
    ("positive", .5, (.45,.25,.085), (.45,.25,.085), .9),
    ("asymmetric", .4, (.35,.2,.03), (.65,.15,.09), -.6),
    ("near_deterministic", .65, (.7,.0001,.03), (.64,.05,.015), .5),
    ("boundary", .9, (1.1,.4,.04), (.8,.2,.02), -.8),
    ("costly", .1, (.2,.3,.3), (.4,.2,.5), .5),
    ("near_stop", .5, (.45,.25,.108), (.45,.25,.108), -1.),
]
COUNTS = (16, 64, 256, 1024)


def gain(mean, sd, incumbent):
    if sd < 1e-14:
        return max(0, min(1, mean)-incumbent)
    return quad(lambda t: ndtr((mean-t)/sd), incumbent, 1, epsabs=1e-12)[0]


def reference(first, second, rho, incumbent):
    mean, sd, cost = first
    mean2, sd2, cost2 = second
    one = gain(mean, sd, incumbent)-cost

    def integrand(z):
        updated = max(incumbent, min(1, mean+sd*z))
        conditional_mean = mean2+rho*sd2*z
        conditional_sd = sd2*math.sqrt(max(0, 1-rho*rho))
        net = max(0, gain(conditional_mean, conditional_sd, updated)-cost2)
        return net*math.exp(-z*z/2)/math.sqrt(2*math.pi)

    continuation = quad(integrand, -10, 10, epsabs=1e-10, limit=300, points=[0])[0]
    return one, continuation, one+continuation


def main():
    results = []
    for name, base, a, b, rho in CASES:
        cov = [[[a[1]**2, rho*a[1]*b[1]], [rho*a[1]*b[1], b[1]**2]]]
        probes = [dict(channels=[dict(mean=m, sd=s, transform="identity")], cost=c)
                  for m,s,c in (a,b)]
        refs = [reference(a,b,rho,base), reference(b,a,rho,base)]
        row = dict(name=name, base=base, actions=[a,b], rho=rho, reference=refs, runs=[])
        for count in COUNTS:
            start = time.perf_counter()
            values = evaluate_pareto_lookahead([[base]], probes, cov, dimensions=1,
                fantasy_count=count, observation_mode="exact", timeout_seconds=20)
            row["runs"].append(dict(count=count, values=values, wall=time.perf_counter()-start,
                max_error=max(abs(x["net"]-r[2]) for x,r in zip(values,refs,strict=True)),
                agreement=(max(x["net"] for x in values)>0)==(max(r[2] for r in refs)>0)))
        results.append(row)
    summary = [dict(count=count, max_error=max(r["runs"][i]["max_error"] for r in results),
                    decisions_agree=sum(r["runs"][i]["agreement"] for r in results),
                    wall=sum(r["runs"][i]["wall"] for r in results))
               for i,count in enumerate(COUNTS)]
    print(json.dumps(dict(cases=results, summary=summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
