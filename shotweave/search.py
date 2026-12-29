"""Exact cosine search with a directed temporal join over consecutive shots."""

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    video: str
    name: str
    position: int
    start: float
    end: float
    motion: float
    vector: np.ndarray


def rank(rows, query=None, then=None, limit=10, unordered=False):
    if not rows:
        return []
    if query is None:
        return [hit(s, None, None) for s in rows[:limit]]
    vectors = np.stack([s.vector for s in rows])
    left = vectors @ query
    if then is None:
        indices = np.argsort(-left, kind="stable")[:limit]
        return [hit(rows[i], None, left[i]) for i in indices]
    right = vectors @ then

    # Penalize one-sided matches. The stronger component retains a smaller weight.
    def combine(a, b):
        return 0.7 * np.minimum(a, b) + 0.3 * np.maximum(a, b)

    scores = combine(left[:-1], right[1:])
    if unordered:
        scores = np.maximum(scores, combine(right[:-1], left[1:]))
    valid = [
        i
        for i, (a, b) in enumerate(itertools.pairwise(rows))
        if a.video == b.video and b.position == a.position + 1 and abs(b.start - a.end) < 1e-5
    ]
    if not valid:
        return []
    best = np.asarray(valid)[np.argsort(-scores[valid], kind="stable")[:limit]]
    return [hit(rows[i], rows[i + 1], scores[i], (left[i], right[i + 1])) for i in best]


def hit(a, b, score, parts=()):
    return {
        "video": a.video,
        "name": a.name,
        "position": a.position,
        "start": a.start,
        "end": (b or a).end,
        "transition": b.start if b else None,
        "score": None if score is None else float(score),
        "evidence": list(map(float, parts)),
        "motion": a.motion,
    }
