import math
import unittest
from fluxcommon_optimization import propose_feasible_catalogue, search_feasible_catalogue


class ConstraintPolicyTest(unittest.TestCase):
    def test_measured_feasibility_and_replay(self):
        domain = tuple(range(5))
        covariance = lambda a,b: math.exp(-.5*(a-b)**2)
        options = dict(bounds=[(-.1,.1),(-.1,.1)], prior_means=[0,0],
                       prior_variances=[4,4], evaluation_budget=5,
                       initial_index=0, timeout_seconds=10)
        result = search_feasible_catalogue(domain, lambda x: (x-2,2*(x-2)),
                                           covariance, **options)
        self.assertEqual(result["coordinate"],2)
        self.assertTrue(result["feasible"])
        self.assertEqual(result["violation"],0)
        self.assertEqual(len(result["trials"]),5)
        self.assertEqual(result["stopping"]["reason"],"catalogue-exhausted")
        self.assertFalse(result["stopping"]["optimalityCertified"])
        history = []
        for coordinate, values in result["trials"]:
            self.assertEqual(propose_feasible_catalogue(domain,history,covariance,**options)["coordinate"],coordinate)
            history.append((coordinate,values))
        self.assertEqual(result["first_feasible_evaluation"],next(i for i,(x,_) in enumerate(history,1) if x==2))

    def test_nominal_feasibility_prefers_correlated_nearby_point(self):
        kernel = lambda a,b: math.exp(-.5*(a-b)**2)
        options = dict(bounds=[(-.1,.1),(-.1,.1)],prior_means=[5,5],
                       prior_variances=[1,1],evaluation_budget=2,initial_index=0,timeout_seconds=10)
        proposal = propose_feasible_catalogue((0,1,5),[(0,(0,0))],kernel,**options)
        self.assertEqual(proposal["coordinate"],1)

    def test_invalid_evidence_and_budget(self):
        options = dict(bounds=[(-1,1)],prior_means=[0],prior_variances=[1],
                       evaluation_budget=1,initial_index=0,timeout_seconds=10)
        for observations in ([(0,(0,0))],[(0,(float("nan"),))],[(3,(0,))],[(0,(0,)),(1,(0,))]):
            with self.subTest(observations=observations), self.assertRaises(ValueError):
                propose_feasible_catalogue((0,1),observations,lambda a,b:float(a==b),**options)
        stopped = propose_feasible_catalogue((0,1),[(0,(2,))],lambda a,b:float(a==b),**options)
        self.assertTrue(stopped["stopping"]["shouldStop"])
        self.assertFalse(stopped["stopping"]["optimalityCertified"])
