"""Decision calibration over native-library threshold counts."""

from math import isfinite
from operator import index


def select_recall_cutoff(thresholds, true_positives, false_positives, false_negatives, *, minimum_recall):
    """Maximize observed precision subject to a recall floor.

    Ties favor the higher threshold. Counts must describe the same labeled
    calibration population at every threshold. This is empirical calibration,
    not a guarantee of recall on a held-out population.
    """
    if isinstance(minimum_recall, bool) or not isfinite(minimum_recall) or not 0 <= minimum_recall <= 1:
        raise ValueError("Recall floor must be finite and in [0, 1]")
    support = None
    feasible = []
    for threshold, tp, fp, fn in zip(thresholds, true_positives, false_positives, false_negatives, strict=True):
        threshold = float(threshold)
        tp, fp, fn = index(tp), index(fp), index(fn)
        if not isfinite(threshold) or min(tp, fp, fn) < 0 or tp + fn <= 0:
            raise ValueError("Invalid calibration threshold or counts")
        if support is None:
            support = tp + fn
        if tp + fn != support:
            raise ValueError("Calibration population changed across thresholds")
        if tp + fp and tp / support >= minimum_recall:
            feasible.append((tp / (tp + fp), threshold))
    if not feasible:
        raise ValueError("No threshold meets the observed recall floor")
    return max(feasible)[1]
