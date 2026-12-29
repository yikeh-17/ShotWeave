"""Estimate inter-frame camera motion from background features, without pose input."""

import itertools
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Background:
    gray: np.ndarray
    mask: np.ndarray


def background(image, rows):
    h, w = image.shape[:2]
    width = min(w, 720)
    height = max(1, round(h * width / w))
    gray = cv2.cvtColor(
        cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY
    )
    mask = np.full_like(gray, 255)
    for _, score, x, y, u, v in rows:
        if score >= 0.25:
            cv2.rectangle(
                mask,
                (int(x * width / w) - 3, int(y * height / h) - 3),
                (int(u * width / w) + 3, int(v * height / h) + 3),
                0,
                -1,
            )
    return Background(gray, mask)


def correspondences(a, b):
    """Bidirectional Lucas-Kanade flow. Coordinates are fractions of the frame."""
    empty = np.empty((0, 4), np.float32)
    if a is None or a.gray.shape != b.gray.shape:
        return empty
    p = cv2.goodFeaturesToTrack(a.gray, 500, 0.006, 7, mask=a.mask, blockSize=5)
    if p is None or len(p) < 12:
        return empty
    options = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.02),
    }
    q, status, err = cv2.calcOpticalFlowPyrLK(a.gray, b.gray, p, None, **options)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b.gray, a.gray, q, None, **options)
    p, q, back = [x.reshape(-1, 2) for x in (p, q, back)]
    h, w = a.gray.shape
    inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    idx = np.flatnonzero(
        inside
        & (status.ravel() > 0)
        & (valid.ravel() > 0)
        & (err.ravel() < 28)
        & (np.linalg.norm(back - p, axis=1) < 1.25)
    )
    if not len(idx):
        return empty
    x, y = q[idx].astype(int).T
    idx = idx[b.mask[y, x] != 0]
    return np.column_stack([p[idx], q[idx]]) / np.float32([w, h, w, h])


@dataclass
class Warp:
    affine: np.ndarray | None = None
    road: np.ndarray | None = None

    def shift(self, p, mode="road"):
        x, y = p.x, p.box[3]
        if mode == "raw":
            return 0.0, 0.0
        if mode == "road" and self.road is not None and y >= 0.5:
            u, v, z = self.road @ [x, y, 1]
            if z > 0.4 and abs(u / z - x) < 0.28 and abs(v / z - y) < 0.3:
                return u / z - x, v / z - y
        if self.affine is None:
            return None
        u, v = self.affine @ [x, y, 1]
        return u - x, v - y


def estimate(pairs):
    """Fit global motion, then try a plane below the approximate horizon."""
    result = Warp()
    if len(pairs) < 12:
        return result
    a, b = np.ascontiguousarray(pairs[:, :2]), np.ascontiguousarray(pairs[:, 2:])
    m, mask = cv2.estimateAffine2D(a, b, ransacReprojThreshold=0.012, maxIters=500)
    if (
        m is not None
        and mask.sum() >= max(10, 0.3 * len(a))
        and 0.65 < np.linalg.det(m[:, :2]) < 1.6
        and np.abs(m[:, 2]).max() < 0.3
    ):
        result.affine = m
    lower = a[:, 1] > 0.51
    if lower.sum() >= 16:
        c = a[lower]
        h, inliers = cv2.findHomography(c, b[lower], cv2.RANSAC, 0.009, maxIters=400)
        if h is not None and inliers.sum() >= max(12, 0.48 * len(c)):
            span = np.ptp(c[inliers.ravel() > 0], axis=0)
            if span[0] > 0.27 and span[1] > 0.085 and np.isfinite(h).all():
                result.road = h
    return result


def windows(points):
    for end in range(1, len(points)):
        start = end
        while start > 0 and points[end].t - points[start].t < 1 - 1e-6:
            if points[start].t - points[start - 1].t > 0.35 + 1e-6:
                break
            start -= 1
        if points[end].t - points[start].t >= 1 - 1e-6:
            yield points[start : end + 1]


def residual(run, warps, mode="road"):
    dx = dy = 0.0
    for p, q in itertools.pairwise(run):
        shift = warps[q.t].shift(p, mode)
        if shift is None:
            return None
        dx += q.x - p.x - shift[0]
        dy += q.box[3] - p.box[3] - shift[1]
    return dx, dy


def evidence(run, warps, mode="road"):
    """Residual and predicted camera displacement in box heights per second."""
    delta = residual(run, warps, mode)
    if delta is None:
        return None
    height = sum(p.box[3] - p.box[1] for p in run) / len(run)
    norm = height * (run[-1].t - run[0].t)
    scale = np.hypot(run[-1].x - run[0].x - delta[0], run[-1].box[3] - run[0].box[3] - delta[1])
    return np.hypot(*delta) / norm, scale / norm


def stationary(values, base=0.08, gain=0.35):
    if values is None:
        return None
    error, shift = values
    return bool(error <= base + gain * shift)


def low_motion(run, warps, mode="road"):
    return stationary(evidence(run, warps, mode))


def context_windows(points, warps):
    """Yield the original one-second decision window and up to a second on either side."""
    index = {p.t: i for i, p in enumerate(points)}
    for run in windows(points):
        left, right = index[run[0].t], index[run[-1].t]
        while left > 0 and run[0].t - points[left - 1].t <= 1 + 1e-6:
            a, b = points[left - 1], points[left]
            if b.t - a.t > 0.35 + 1e-6 or warps[b.t].shift(a) is None:
                break
            left -= 1
        while right + 1 < len(points) and points[right + 1].t - run[-1].t <= 1 + 1e-6:
            a, b = points[right], points[right + 1]
            if b.t - a.t > 0.35 + 1e-6 or warps[b.t].shift(a) is None:
                break
            right += 1
        yield run, points[left : right + 1]


def agreement(run, warps, base=0.05, gain=0.20):
    """Compare camera and object displacements with symmetric tolerance."""
    delta = residual(run, warps)
    if delta is None:
        return None
    dx, dy = delta
    x, y = run[-1].x - run[0].x, run[-1].box[3] - run[0].box[3]
    height = sum(p.box[3] - p.box[1] for p in run) / len(run)
    # Give horizontal disagreement extra weight in normalized road-view coordinates.
    error = np.hypot(2 * dx, dy)
    predicted = np.hypot(2 * (x - dx), y - dy)
    observed = np.hypot(2 * x, y)
    return bool(error <= base * height * (run[-1].t - run[0].t) + gain * (predicted + observed))


def contextual(run, support, warps):
    """Veto clear local movement even if it cancels out in the longer context."""
    return agreement(run, warps, 0.16, 0.30) and agreement(support, warps)


MOTION_KINDS = ("stable", "wide", "strict")


def decisions(points, warps):
    """Each policy scores the same local window, independent of the support length."""
    for run, support in context_windows(points, warps):
        yield (
            run,
            {
                "stable": low_motion(run, warps),
                "wide": low_motion(support, warps),
                "strict": contextual(run, support, warps),
            },
        )


def motion_spans(points, warps):
    by_kind = {kind: [] for kind in MOTION_KINDS}
    for run, flags in decisions(points, warps):
        a, b = run[0].t, run[-1].t
        for kind, positive in flags.items():
            if not positive:
                continue
            spans = by_kind[kind]
            if spans and spans[-1][1] >= a:
                spans[-1] = (spans[-1][0], b)
            else:
                spans.append((a, b))
    return by_kind


def intervals(points, warps):
    """Keep the original one-second interval interface."""
    return motion_spans(points, warps)["stable"]
