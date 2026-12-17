"""Post-mask box evaluation. Coordinates use continuous (x1, y1, x2, y2) bounds."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    frame: str
    label: str
    xyxy: tuple[float, float, float, float]
    score: float = 1.0
    trajectory: str = ""

    def __post_init__(self):
        x1, y1, x2, y2 = self.xyxy
        if not (np.isfinite(self.xyxy).all() and x2 > x1 and y2 > y1 and 0 <= self.score <= 1):
            raise ValueError("Check box coordinates and score")


def iou(a, b):
    x, y, u, v = a
    i, j, k, l = b
    common = max(0, min(u, k) - max(x, i)) * max(0, min(v, l) - max(y, j))
    return common / ((u - x) * (v - y) + (k - i) * (l - j) - common)


def nms(predictions, threshold=0.60):
    if not 0 <= threshold <= 1:
        raise ValueError("NMS IoU must lie in [0, 1]")
    kept = defaultdict(list)
    for p in sorted(predictions, key=lambda p: -p.score):
        group = kept[p.frame, p.label]
        if all(iou(p.xyxy, other.xyxy) <= threshold for other in group):
            group.append(p)
    return [p for group in kept.values() for p in group]


def matches(truth, predictions, threshold):
    if not 0 < threshold <= 1:
        raise ValueError("Matching IoU must lie in (0, 1]")
    by_frame = defaultdict(list)
    for idx, target in enumerate(truth):
        by_frame[target.frame, target.label].append(idx)
    used = set()
    for p in sorted(predictions, key=lambda p: -p.score):
        candidates = ((iou(p.xyxy, truth[i].xyxy), i)
                      for i in by_frame[p.frame, p.label] if i not in used)
        overlap, idx = max(candidates, default=(-1, None))
        if overlap >= threshold:
            used.add(idx)
            yield idx
        else:
            yield None


def average_precision(truth, predictions, threshold):
    """One class, post-NMS predictions, 101-point interpolated precision envelope."""
    if not truth:
        raise ValueError("AP needs ground truth for this class")
    hits = np.array([i is not None for i in matches(truth, predictions, threshold)])
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.r_[np.maximum.accumulate(precision[::-1])[::-1], 0.]
    indices = np.searchsorted(tp / len(truth), np.arange(101) / 100)
    return float(envelope[indices].mean())


def ap_report(truth, predictions, labels=("Person", "Craft", "Vessel")):
    """Return AP50, AP75 and AP50:95 as fractions per class and macro-averaged."""
    result = {}
    for label in labels:
        targets = [g for g in truth if g.label == label]
        detected = [p for p in predictions if p.label == label]
        values = [average_precision(targets, detected, t / 100) for t in range(50, 100, 5)]
        result[label] = (values[0], values[5], float(np.mean(values)))
    result["macro"] = tuple(np.mean(list(result.values()), axis=0))
    return result


def person_recall(truth, predictions, score, match_iou=0.50):
    """Return the unweighted mean of per-trajectory recall (Section 5.2).

    Pass valid ground truth and post-NMS detections with ignore regions
    excluded. Within each frame, match Person detections at or above the
    selected score one-to-one in descending score order. The study uses
    IoU >= 0.50. An explicit match_iou overrides this value for other analyses.
    """
    if not 0 <= score <= 1:
        raise ValueError("Person score threshold must lie in [0, 1]")
    gt = [g for g in truth if g.label == "Person"]
    if not gt or any(not g.trajectory for g in gt):
        raise ValueError("Every valid Person box needs a trajectory")
    candidates = [p for p in predictions if p.label == "Person" and p.score >= score]
    found = set(matches(gt, candidates, match_iou))
    fractions = defaultdict(list)
    for i, g in enumerate(gt):
        fractions[g.trajectory].append(i in found)
    return float(np.mean([np.mean(v) for v in fractions.values()]))


def common_far_recall(seed_curves, far=6.0):
    """Input one iterable of (FAR, recall) per seed. Preserve the caller's recall units."""
    if not np.isfinite(far) or far < 0:
        raise ValueError("Target FAR must be finite and nonnegative")
    values = []
    for points in seed_curves:
        best = {}
        for x, y in points:
            if not (np.isfinite(x) and x >= 0 and np.isfinite(y) and 0 <= y <= 100):
                raise ValueError("Supply finite, nonnegative FAR and recall in fractions or percent")
            best[x] = max(y, best.get(x, -np.inf))
        if not best or not min(best) <= far <= max(best):
            raise ValueError("Requested FAR lies outside a seed's support")
        xs = sorted(best)
        values.append(np.interp(far, xs, [best[x] for x in xs]))
    if not values:
        raise ValueError("At least one seed is required")
    return float(np.mean(values))
