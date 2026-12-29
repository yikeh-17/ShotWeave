"""Image-plane events. No claim of physical speed or world-space motion."""

from dataclasses import dataclass
from math import hypot

from .motion import MOTION_KINDS
from .tracking import STEP


@dataclass(frozen=True)
class Event:
    kind: str
    start: float
    end: float


KINDS = ("visible", "center", "visit", "right", "left", "still", *MOTION_KINDS)


def continuous(points):
    """Do not infer behavior during tracking gaps, even if the ID survives."""
    start = 0
    for j in range(1, len(points) + 1):
        if j == len(points) or points[j].t - points[j - 1].t > STEP * 1.75:
            yield points[start:j]
            start = j


def events(track, duration):
    pts = track.points
    yield Event("visible", pts[0].t, min(duration, pts[-1].t + STEP))
    for kind in MOTION_KINDS:
        for a, b in getattr(track, kind):
            yield Event(kind, a, min(duration, b))
    for run in continuous(pts):
        entry = None
        side = None
        origin = None
        still = None
        for i, p in enumerate(run):
            if 1 / 3 <= p.x <= 2 / 3:
                if entry is None:
                    entry = i
            elif entry is not None:
                yield Event("center", run[entry].t, p.t)
                if entry > 0:
                    yield Event("visit", run[entry].t, p.t)
                entry = None
            # Hysteresis avoids counting small oscillations around the line twice.
            now = -1 if p.x < 0.48 else 1 if p.x > 0.52 else None
            if now is not None:
                if side is not None and side != now:
                    yield Event("right" if now == 1 else "left", origin, min(duration, p.t + STEP))
                side, origin = now, p.t
            if still is None:
                still = p
            y = (p.box[1] + p.box[3]) / 2
            if hypot(p.x - still.x, y - (still.box[1] + still.box[3]) / 2) > 0.025:
                if p.t - still.t >= 1 - 1e-6:
                    yield Event("still", still.t, p.t)
                still = p
        end = min(duration, run[-1].t + STEP)
        if entry is not None:
            yield Event("center", run[entry].t, end)
        if end - still.t >= 1 - 1e-6:
            yield Event("still", still.t, end)
