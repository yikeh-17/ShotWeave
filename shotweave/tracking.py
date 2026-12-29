"""Class-isolated ByteTrack association and compact, time-stratified crop descriptors."""

from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps
from supervision import Detections
from trackers import ByteTrackTracker

from . import motion, reid
from .detector import LABELS
from .index import difference, open_video, signature
from .model import normalized

HZ = 5
STEP = 1 / HZ
MAX_GAP = 0.6


@dataclass
class Point:
    t: float
    box: tuple[float, float, float, float]
    score: float

    @property
    def x(self):
        return (self.box[0] + self.box[2]) / 2

    @property
    def area(self):
        x, y, u, v = self.box
        return (u - x) * (v - y)


@dataclass
class Track:
    label: str
    points: list[Point]
    vector: np.ndarray | None = None
    preview: bytes = b""

    reid: np.ndarray | None = None
    features: np.ndarray | None = None
    stable: tuple = ()
    joins: tuple = ()
    wide: tuple = ()
    strict: tuple = ()

    @property
    def confidence(self):
        return sum(p.score for p in self.points) / len(self.points)

    def anchors(self):
        # A large, clear view from each third avoids sampling near-duplicate bursts.
        n = len(self.points)
        return [
            max(self.points[i * n // 3 : (i + 1) * n // 3], key=lambda p: p.score * p.area**0.25)
            for i in range(3)
        ]


def associate(frames, low=True):
    """Each frame contains (relative time, width, height, detections, hard cut)."""
    trackers = {}
    groups = defaultdict(list)
    epoch = 0
    previous = None
    for t, w, h, rows, cut in frames:
        if cut or (previous is not None and t - previous > MAX_GAP + 1e-6):
            epoch += 1
            trackers.clear()
        previous = t
        by_class = defaultdict(list)
        for row in rows:
            if low or row[1] >= 0.35:
                by_class[row[0]].append(row)
        for label in sorted(set(trackers) | set(by_class)):
            if label not in trackers:
                trackers[label] = ByteTrackTracker(
                    frame_rate=HZ,
                    lost_track_buffer=18,
                    high_conf_det_threshold=0.35,
                    track_activation_threshold=0.4,
                    minimum_consecutive_frames=1,
                    minimum_iou_threshold=0.15,
                )
            values = np.asarray(by_class[label], dtype=np.float32).reshape(-1, 6)
            det = Detections(xyxy=values[:, 2:], confidence=values[:, 1])
            matches = trackers[label].update(det)
            for box, score, idx in zip(matches.xyxy, matches.confidence, matches.tracker_id):
                if idx < 0:
                    continue
                coords = tuple((box / [w, h, w, h]).clip(0, 1).tolist())
                groups[epoch, label, int(idx)].append(Point(t, coords, float(score)))
    result = []
    for (_, label, _), points in groups.items():
        start = 0
        for j in range(1, len(points) + 1):
            if j == len(points) or points[j].t - points[j - 1].t > MAX_GAP + 1e-6:
                if j - start >= 3:
                    result.append(Track(LABELS[label], points[start:j]))
                start = j
    return sorted(result, key=lambda tr: tr.points[0].t)


def crop(image, point):
    # Expand to a square before CLIP center-cropping. Pad at frame edges.
    w, h = image.size
    x, y, u, v = point.box
    side = max(8, round(1.18 * max((u - x) * w, (v - y) * h)))
    left = round((x + u) * w / 2 - side / 2)
    top = round((y + v) * h / 2 - side / 2)
    return image.crop((left, top, left + side, top + side)).resize(
        (224, 224), Image.Resampling.BICUBIC
    )


def encode_tracks(tracks, images, model, include_scenes=False, encoder=None):
    """Join anchor requests by PTS so a frame containing many objects is decoded once."""
    requests = defaultdict(list)
    for i, tr in enumerate(tracks):
        for j, p in enumerate(tr.anchors()):
            requests[p.t].append((i, j, p))
    vectors = np.zeros((len(tracks), 3, 512), dtype=np.float32)
    scenes = np.zeros_like(vectors) if include_scenes else None
    appearance = defaultdict(list)
    batch = []
    slots = []

    def flush():
        if not batch:
            return
        for vector, locations in zip(model.images(batch), slots, strict=True):
            for array, i, j in locations:
                array[i, j] = vector
        batch.clear()
        slots.clear()

    def add(img, locations):
        batch.append(img)
        slots.append(locations)
        if len(batch) >= 8:
            flush()

    if requests:
        for t, image in images(set(requests)):
            entries = requests.pop(t)
            if include_scenes:
                add(ImageOps.pad(image, (224, 224)), [(scenes, i, j) for i, j, _ in entries])
            for i, j, p in entries:
                label = tracks[i].label
                if encoder is not None and label in reid.CLASSES:
                    appearance[i].append(encoder.encode(label, image, p))
                view = crop(image, p)
                if j == 1:
                    buf = BytesIO()
                    view.save(buf, "JPEG", quality=84)
                    tracks[i].preview = buf.getvalue()
                add(view, [(vectors, i, j)])
        if requests:
            raise ValueError("Missing anchor timestamps")
        flush()
    for tr, vec in zip(tracks, normalized(vectors.mean(1)), strict=True):
        tr.vector = vec
    for i, rows in appearance.items():
        ids, colors = zip(*rows, strict=True)
        tracks[i].reid = normalized(np.mean(ids, axis=0))
        tracks[i].features = reid.fuse(tracks[i].vector, tracks[i].reid, np.mean(colors, axis=0))
    return vectors, scenes


def track_video(path, detector, model):
    from .recovery import barriers, extend, links, merge

    warps = {}

    def observations():
        previous = None
        with open_video(path) as movie:
            origin = last = None
            due = 0.0
            for f in movie.decode(video=0):
                if origin is None:
                    origin = f.time
                t = f.time - origin
                if t + 1e-6 < due:
                    continue
                due = (int((t + 1e-6) * HZ) + 1) / HZ
                rgb, hist = signature(f)
                cut = (
                    last is not None
                    and difference(rgb, last[0]) > 0.13
                    and np.abs(hist - last[1]).sum() > 1.06
                )
                last = rgb, hist
                image = f.to_ndarray(format="rgb24")
                rows = detector(image)
                current = motion.background(image, rows)
                warps[t] = motion.estimate(
                    motion.correspondences(None if cut else previous, current)
                )
                previous = current
                yield t, f.width, f.height, rows, cut

    def images(times):
        with open_video(path) as movie:
            origin = None
            for f in movie.decode(video=0):
                if origin is None:
                    origin = f.time
                t = f.time - origin
                if t in times:
                    times.remove(t)
                    yield t, f.to_image()
                    if not times:
                        break

    frames = list(observations())
    tracks = associate(frames)
    encode_tracks(tracks, images, model, encoder=reid.installed())
    tracks = extend(tracks, frames)
    tracks = merge(tracks, links(tracks, barriers(frames)))
    for track in tracks:
        spans = motion.motion_spans(track.points, warps)
        track.stable = tuple(spans["stable"])
        track.wide = tuple(spans["wide"])
        track.strict = tuple(spans["strict"])
    return tracks
