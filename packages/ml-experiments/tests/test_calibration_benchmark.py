"""Automatic calibration benchmark against a direct labeled-score oracle."""
import hashlib
import json
import platform
import random
import sys
import unittest

from fluxcommon_ml_experiments.benchmark import compare_paired, run_benchmark
from fluxcommon_ml_experiments.calibration import select_recall_cutoff


def workload(n, seed, floor):
    rng = random.Random(seed)
    rows = [(rng.randrange(101) / 100, rng.randrange(2)) for _ in range(n)]
    return rows, floor


def exhaustive(case):
    rows, floor = case
    positives = sum(label for _, label in rows)
    choices = []
    for cutoff in sorted({score for score, _ in rows}):
        selected = [label for score, label in rows if score >= cutoff]
        tp = sum(selected)
        if selected and tp / positives >= floor:
            choices.append((tp / len(selected), cutoff))
    precision, cutoff = max(choices)
    return {"cutoff": cutoff, "precision": precision}


def calibrated(case):
    rows, floor = case
    thresholds = sorted({score for score, _ in rows})
    positives = sum(label for _, label in rows)
    # Real threshold counts derived by a descending score sweep.
    counts = {}
    tp = fp = 0
    for score, label in sorted(rows, reverse=True):
        tp += label
        fp += 1 - label
        counts[score] = (tp, fp)
    true = [counts[t][0] for t in thresholds]
    false = [counts[t][1] for t in thresholds]
    cutoff = select_recall_cutoff(thresholds, true, false,
                                 [positives - t for t in true], minimum_recall=floor)
    tp, fp = counts[cutoff]
    return {"cutoff": cutoff, "precision": tp / (tp + fp)}


class CalibrationBenchmark(unittest.TestCase):
    def test_matched_calibration_benchmark(self):
        cases = {f"{n}-{seed}-{floor}": workload(n, seed, floor)
                 for n in (100, 1000, 10000) for seed in (1, 2)
                 for floor in (0.3, 0.9)}
        protocol = hashlib.sha256(json.dumps({
            "cases": cases, "metrics": ["cutoff", "precision", "wall_seconds"],
            "scope": "end-to-end labeled scores to cutoff; one run per case",
            "oracle_revision": 1, "python": sys.version, "platform": platform.platform(),
            "machine": platform.machine(),
        }, sort_keys=True).encode()).hexdigest()
        reference = run_benchmark("exhaustive", protocol, cases, exhaustive)
        candidate = run_benchmark("sweep-calibration", protocol, cases, calibrated)
        for case in cases:
            for metric in ("cutoff", "precision"):
                self.assertEqual(candidate[case].metrics[metric], reference[case].metrics[metric])
        timing = compare_paired(reference, candidate, "wall_seconds", direction="minimize")
        print(json.dumps({"benchmark": "recall_calibration", "protocol": protocol,
                          "cases": len(cases), "baseline_mean_seconds": timing.baseline_mean,
                          "candidate_mean_seconds": timing.candidate_mean,
                          "mean_improvement_seconds": timing.mean_improvement,
                          "worst_improvement_seconds": timing.worst_improvement}))
