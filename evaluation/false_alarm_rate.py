"""Count persistent unmatched Person tracks on a continuous, ordered frame stream."""
from dataclasses import dataclass
from math import hypot
from .detection_metrics import iou


def linked(a, b):
    x, y, u, v = a
    i, j, k, l = b
    distance = 0.5 * hypot(x + u - i - k, y + v - j - l)
    diagonal = max(hypot(u - x, v - y), hypot(k - i, l - j))
    return iou(a, b) >= 0.30 or distance <= 0.5 * diagonal


@dataclass
class Track:
    box: tuple
    streak: int = 0
    misses: int = 0
    active: bool = False


def count_events(frames, score, start=3, end=5):
    """Pass one iterable of reviewed, unmatched Person boxes per frame, including gaps.

    Start a fresh call for each independent stream. Greedy highest-IoU assignment
    resolves conflicts between spatially eligible candidates. Section 5.2 starts
    an event above the threshold and ends it below the threshold. A score equal
    to the threshold breaks both streaks and preserves the event's active state.
    A missing observation counts as a miss.
    """
    if min(start, end) < 1 or not 0 <= score <= 1:
        raise ValueError("Invalid persistence or score threshold")
    tracks = []
    events = 0
    for frame in frames:
        candidates = [p for p in frame if p.label == "Person" and p.score >= score]
        pairs = sorted((-iou(t.box, p.xyxy), i, j) for i, t in enumerate(tracks)
                       for j, p in enumerate(candidates) if linked(t.box, p.xyxy))
        assigned, taken = {}, set()
        for _, i, j in pairs:
            if i in assigned or j in taken:
                continue
            assigned[i] = candidates[j]
            taken.add(j)
        for j, p in enumerate(candidates):
            if j not in taken and p.score > score:
                assigned[len(tracks)] = p
                tracks.append(Track(p.xyxy))
        for i, t in enumerate(tracks):
            if i in assigned:
                t.box = assigned[i].xyxy
                t.streak = t.streak + 1 if assigned[i].score > score else 0
                t.misses = 0
                if not t.active and t.streak >= start:
                    events += 1
                    t.active = True
            else:
                t.streak = 0
                t.misses += 1
        tracks = [t for t in tracks if t.misses < end]
    return events


def rate(events, hours):
    if events < 0 or hours <= 0:
        raise ValueError("Check event count and exposure")
    return events / hours
