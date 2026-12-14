import unittest
from fluxcommon_ml_experiments import Evaluation
from fluxcommon_ml_experiments.benchmark import compare_paired, run_benchmark


class BenchmarkTest(unittest.TestCase):
    def test_real_workloads_and_order_independent_pairs(self):
        cases = {"a": 3, "b": 5}
        left = run_benchmark("base", "a" * 64, cases, lambda n: {"error": n})
        right = run_benchmark("new", "a" * 64, dict(reversed(tuple(cases.items()))),
                              lambda n: {"error": n - 2})
        result = compare_paired(left, right, "error", direction="minimize")
        self.assertEqual((result.count, result.mean_improvement, result.worst_improvement), (2, 2, 2))
        self.assertEqual(result.improvement_stdev, 0)
        self.assertTrue(all(row.metrics["wall_seconds"] >= 0 for row in right.values()))
        self.assertEqual(compare_paired(left, right, "error", direction="maximize").mean_improvement, -2)

    def test_protocol_case_metric_and_identity_mismatch(self):
        row = Evaluation("base", "a" * 64, {"x": 1})
        left = {"a": row, "b": row}
        for right in ({"a": row},
                      {"a": row, "b": Evaluation("base", "b" * 64, {"x": 1})},
                      {"a": row, "b": Evaluation("base", "a" * 64, {"y": 1})},
                      {"a": row, "b": Evaluation("other", "a" * 64, {"x": 1})}):
            with self.assertRaises(ValueError):
                compare_paired(left, right, "x", direction="maximize")

    def test_single_pair_and_failures(self):
        row = Evaluation("base", "a" * 64, {"x": 1})
        self.assertIsNone(compare_paired({"a": row}, {"a": row}, "x", direction="maximize").improvement_stdev)
        with self.assertRaises(ValueError):
            run_benchmark("base", "invalid", {"a": 1}, lambda n: self.fail("must not run"))
        with self.assertRaises(ValueError):
            run_benchmark("base", "a" * 64, {"a": 1}, lambda n: {"wall_seconds": 1})
        with self.assertRaises(ZeroDivisionError):
            run_benchmark("base", "a" * 64, {"a": 0}, lambda n: {"x": 1/n})

    def test_publication_survives_later_failure_and_stops_on_publish_error(self):
        published = {}
        with self.assertRaises(ZeroDivisionError):
            run_benchmark("base", "a" * 64, {"a": 2, "b": 0},
                          lambda n: {"x": 1/n}, publish=published.__setitem__)
        self.assertEqual(list(published), ["a"])
        self.assertEqual(published["a"].metrics["x"], 0.5)
        evaluated = []
        def evaluate(n):
            evaluated.append(n)
            return {"x": n}
        def reject(case, result):
            raise OSError("publication failed")
        with self.assertRaisesRegex(OSError, "publication failed"):
            run_benchmark("base", "a" * 64, {"a": 1, "b": 2},
                          evaluate, publish=reject)
        self.assertEqual(evaluated, [1])
