import unittest
from fluxcommon_ml_experiments import Sample, Evaluation, partition_audit, rank_candidates


class ExperimentTests(unittest.TestCase):
    def test_group_overlap_and_stable_membership(self):
        rows = [Sample("a", "train", "scene1"), Sample("b", "validation", "scene1"), Sample("c", "test", "scene2")]
        report = partition_audit(rows)
        self.assertEqual(report["group_overlap"], {"scene1": ["train", "validation"]})
        self.assertEqual(report, partition_audit(reversed(rows)))
        self.assertEqual(report["splits"]["train"]["count"], 1)
        self.assertNotEqual(report, partition_audit([Sample("d", "train", "scene1"), *rows[1:]]))

    def test_absent_group_metadata_is_not_disjointness_evidence(self):
        self.assertIsNone(partition_audit([Sample("a", "train"), Sample("b", "test")])["group_overlap"])
        self.assertEqual(partition_audit([Sample("a", "train", "g1"), Sample("b", "test", "g2")])["group_overlap"], {})

    def test_invalid_membership(self):
        for rows in ([], [Sample("a", "train"), Sample("a", "test")], [Sample("a", "train", "g"), Sample("b", "test")], [Sample("", "train")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                partition_audit(rows)

    def test_rank_and_ties(self):
        a, b, c = [Evaluation(name, "a" * 64, {"score": score}) for name, score in [("a", .5), ("b", .7), ("c", .7)]]
        self.assertEqual(rank_candidates([a, b, c], "score", direction="maximize"), (b, c, a))
        self.assertEqual(rank_candidates([a, b, c], "score", direction="minimize"), (a, b, c))

    def test_comparison_rejects_invalid_evidence(self):
        a = Evaluation("a", "a" * 64, {"score": .5})
        for rows in ([a, Evaluation("b", "b" * 64, {"score": .7})], [a, a], [a, Evaluation("b", "a" * 64, {"loss": .3})], []):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                rank_candidates(rows, "score", direction="maximize")
        for value in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                Evaluation("a", "a" * 64, {"score": value})

    def test_metrics_snapshot(self):
        metrics = {"score": .5}
        evaluation = Evaluation("a", "a" * 64, metrics)
        metrics["score"] = .8
        self.assertEqual(evaluation.metrics["score"], .5)


if __name__ == "__main__":
    unittest.main()
