"""Offline recovery of short gaps with conservative one-to-one assignment."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from math import log

import numpy as np

from .detector import LABELS
from .model import normalized
from .tracking import MAX_GAP, Point


def center(p):
    return np.array([p.x, (p.box[1] + p.box[3]) / 2])


def size(p):
    return np.subtract(p.box[2:], p.box[:2])


def velocity(a, b):
    return (center(b) - center(a)) / (b.t - a.t)


def barriers(frames):
    return [
        t
        for i, (t, _, _, _, cut) in enumerate(frames)
        if cut or (i and t - frames[i - 1][0] > MAX_GAP + 1e-6)
    ]


def extend(tracks, frames):
    """Recover adjacent detector observations omitted during birth or loss."""
    occupied = defaultdict(list)
    result = [replace(t, points=t.points.copy()) for t in tracks]
    for tr in tracks:
        for p in tr.points:
            occupied[p.t, tr.label].append(p)
    times = [f[0] for f in frames]
    index = {t: i for i, t in enumerate(times)}
    for direction in (-1, 1):
        pending = list(enumerate(result))
        for _ in range(3):
            options = []
            for i, tr in pending:
                p, q = tr.points[:2] if direction < 0 else tr.points[-1:-3:-1]
                j = index[p.t] + direction
                if j < 0 or j >= len(times) or frames[max(j, index[p.t])][-1]:
                    continue
                t, w, h, rows, _ = frames[j]
                if abs(t - p.t) > 0.35:
                    continue
                expected = center(p) + velocity(q, p) * (t - p.t)
                for k, (label, conf, *xyxy) in enumerate(rows):
                    if LABELS[label] != tr.label or conf < 0.35:
                        continue
                    r = Point(t, tuple(np.divide(xyxy, [w, h, w, h])), conf)
                    if not 0.45 < r.area / p.area < 2.2:
                        continue
                    error = np.linalg.norm((center(r) - expected) / size(p))
                    if error < 0.55:
                        options.append((error, i, k, r))
            used = set()
            pending = []
            for _, i, _, r in sorted(options, key=lambda x: x[:3]):
                if i in used:
                    continue
                tr = result[i]
                taken = occupied[r.t, tr.label]
                if any(np.linalg.norm((center(s) - center(r)) / size(r)) < 0.4 for s in taken):
                    continue
                taken.append(r)
                used.add(i)
                tr.points.insert(0 if direction < 0 else len(tr.points), r)
                pending.append((i, tr))
    return result


def cost(a, b, appearance):
    p, q = a.points[-1], b.points[0]
    dt = q.t - p.t
    if abs(log(p.area / q.area)) > 1.5:
        return None
    v = (velocity(a.points[-3], p) + velocity(q, b.points[2])) * 0.5
    scale = (size(p) + size(q)) * 0.5
    delta = center(q) - center(p)
    err = np.linalg.norm((delta - v * dt) / scale)
    distance = np.linalg.norm(delta / scale)
    if err > 1.6 or distance > 3:
        return None
    value = 0.12 * err + 0.04 * distance + 0.04 * dt
    if appearance:
        if a.reid is None or b.reid is None:
            return None
        sim = float(a.reid @ b.reid)
        if sim < 0.46 or a.features @ b.features < 0.72:
            return None
        value += 1 - sim
    return value


def links(tracks, cuts, appearance=True):
    """Mutual best endpoints with an ambiguity margin. Time strictly increases."""
    by_start = sorted(range(len(tracks)), key=lambda i: tracks[i].points[0].t)
    times = [tracks[i].points[0].t for i in by_start]
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for i, a in enumerate(tracks):
        t = a.points[-1].t
        for j in by_start[bisect_right(times, t) : bisect_right(times, t + 1.6 + 1e-6)]:
            b = tracks[j]
            if a.label != b.label or bisect_right(cuts, t) != bisect_right(cuts, b.points[0].t):
                continue
            score = cost(a, b, appearance)
            if score is not None:
                outgoing[i].append((score, j))
                incoming[j].append((score, i))

    def best(row):
        row.sort()
        if len(row) == 1 or row[1][0] - row[0][0] > 0.05:
            return row[0][1]

    return {
        i: j
        for i, row in outgoing.items()
        if (j := best(row)) is not None and best(incoming[j]) == i
    }


def merge(tracks, edges):
    tails = set(edges.values())
    result = []
    for i, first in enumerate(tracks):
        if i in tails:
            continue
        chain = [first]
        while i in edges:
            i = edges[i]
            chain.append(tracks[i])
        if len(chain) == 1:
            result.append(first)
            continue
        weights = [len(t.points) for t in chain]

        def pool(name):
            parts = [getattr(t, name) for t in chain]
            if any(p is None for p in parts):
                return None
            return normalized(np.average(parts, axis=0, weights=weights)).astype(np.float32)

        result.append(
            replace(
                chain[np.argmax(weights)],
                points=[p for tr in chain for p in tr.points],
                vector=pool("vector"),
                reid=pool("reid"),
                features=pool("features"),
                joins=tuple(t.points[0].t for t in chain[1:]),
            )
        )
    return result
