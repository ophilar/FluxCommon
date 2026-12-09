from math import exp
import unittest

from fluxcommon_optimization import propose_catalogue, search_catalogue


class ProposalReplayTests(unittest.TestCase):
    def test_resume_from_completed_prefix_matches_continuous_search(self):
        domain = tuple(range(5))
        kernel = lambda a, b: exp(-0.5 * (a-b)**2)
        options = dict(evaluation_budget=4, initial_index=0, timeout_seconds=10)
        def evaluate(x):
            return 1 / (1 + (x-3)**2)
        result = search_catalogue(domain, evaluate, kernel, **options)
        history = []
        for coordinate, score in result["trials"]:
            proposal = propose_catalogue(domain, history, kernel, **options)
            self.assertFalse(proposal["stopping"]["shouldStop"])
            self.assertEqual(proposal["coordinate"], coordinate)
            history.append((coordinate, score))
        stopped = propose_catalogue(domain, history, kernel, **options)
        self.assertEqual(stopped["stopping"], result["stopping"])
        self.assertIsNone(stopped["coordinate"])

    def test_rejects_unadmitted_evidence(self):
        options = dict(evaluation_budget=2, initial_index=0, timeout_seconds=10)
        for observations in ([(3, .5)], [(0,.4),(0,.5)], [(0,float("nan"))],
                             [(0,.4),(1,.5),(2,.6)]):
            with self.subTest(observations=observations), self.assertRaises(ValueError):
                propose_catalogue((0,1,2), observations, lambda a,b: float(a==b), **options)
