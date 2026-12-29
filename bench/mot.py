"""KITTI training-set diagnostic. Only aggregate statistics are written to the repo."""

import json
import platform
import sys
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from shotweave.behavior import events
from shotweave.detector import YoloX
from shotweave.model import Clip, normalized
from shotweave.tracking import Point, Track, associate, encode_tracks

from .kitti_data import LABEL_SHA, ROOT, checksum, verified

PROMPTS = {"car": "a photo of a car", "person": "a photo of a pedestrian"}
MAPPING = {"Car": "car", "Pedestrian": "person"}


def truth(labels, sizes, *, keys=None):
    groups = defaultdict(list)
    for row in labels.decode().splitlines():
        parts = row.split()
        frame, identity = int(parts[0]), int(parts[1])
        if frame % 2 or parts[2] not in MAPPING or identity < 0:
            continue
        w, h = sizes[frame]
        box = np.array(parts[6:10], dtype=float)
        if box[3] - box[1] < 25:
            continue
        xyxy = tuple((box / [w, h, w, h]).clip(0, 1))
        groups[MAPPING[parts[2]], identity].append(Point(frame / 10, xyxy, 1.0))
    if keys is not None:
        keys.extend(k for k, v in groups.items() if len(v) >= 3)
    return [
        Track(label, sorted(pts, key=lambda p: p.t))
        for (label, _), pts in groups.items()
        if len(pts) >= 3
    ]


def iou(a, b):
    left, top, right, bottom = a.box
    x, y, u, v = b.box
    intersection = max(0, min(right, u) - max(left, x)) * max(0, min(bottom, v) - max(top, y))
    return intersection / max(1e-12, a.area + b.area - intersection)


def counts(pred, gt):
    # Potential spatial matches for each identity pair, before global assignment.
    lookup = defaultdict(list)
    for j, tr in enumerate(gt):
        for p in tr.points:
            lookup[p.t].append((j, p))
    matrix = np.zeros((len(pred), len(gt)), dtype=int)
    for i, tr in enumerate(pred):
        for p in tr.points:
            for j, q in lookup[p.t]:
                if iou(p, q) >= 0.5:
                    matrix[i, j] += 1
    return matrix


@dataclass
class Totals:
    predicted: int = 0
    reference: int = 0
    matched: int = 0

    def add(self, pred, gt, tp):
        self.predicted += int(pred)
        self.reference += int(gt)
        self.matched += int(tp)

    def summary(self):
        return dict(
            **asdict(self),
            precision=self.matched / max(1, self.predicted),
            recall=self.matched / max(1, self.reference),
            f1=2 * self.matched / max(1, self.predicted + self.reference),
        )


def identity(pred, gt, matrix, totals):
    valid = np.array([[tr.label == g.label for g in gt] for tr in pred], dtype=bool).reshape(
        matrix.shape
    )
    affinity = matrix * valid
    indexes = linear_sum_assignment(affinity, maximize=True)
    totals.add(
        sum(len(t.points) for t in pred), sum(len(t.points) for t in gt), affinity[indexes].sum()
    )


def behavior(pred, gt, kind, totals):
    def intervals(tracks):
        return [
            (e, t, {p.t: p for p in t.points if e.start <= p.t < e.end})
            for t in tracks
            for e in events(t, 1e6)
            if e.kind == kind and (kind != "center" or e.end - e.start >= 1 - 1e-6)
        ]

    a, b = intervals(pred), intervals(gt)
    matches = np.zeros((len(a), len(b)), dtype=int)
    for i, (e, tr, box) in enumerate(a):
        for j, (f, g, ref) in enumerate(b):
            if tr.label != g.label:
                continue
            overlap = min(e.end, f.end) - max(e.start, f.start)
            union = max(e.end, f.end) - min(e.start, f.start)
            if overlap / union < 0.5:
                continue
            both = box.keys() & ref.keys()
            if both and np.mean([iou(box[t], ref[t]) for t in both]) >= 0.5:
                matches[i, j] = 1
    totals.add(len(a), len(b), matches[linear_sum_assignment(matches, maximize=True)].sum())


def retrieval(scores, pred, gt, matrix, label):
    # GT identities are consumed once in ranked order. Class and embedding rankers share this evaluator.
    available = {j for j, g in enumerate(gt) if g.label == label}
    n = len(available)
    if not n:
        return None
    precision_sum = 0.0
    found = 0
    for k, i in enumerate(np.argsort(-scores, kind="stable"), 1):
        if not available:
            break
        j = max(sorted(available), key=lambda j: matrix[i, j])
        if matrix[i, j] >= max(3, len(pred[i].points) * 0.5):
            available.remove(j)
            found += 1
            precision_sum += found / k
    return precision_sum / n


def sequence(z, seq, detector):
    prefix = f"training/image_02/{seq:04d}/"
    files = sorted(f for f in z.namelist() if f.startswith(prefix) and f.endswith(".png"))

    def frame(i):
        data = z.read(files[i])
        return cv2.cvtColor(
            cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
        )

    frames = []
    sizes = {}
    for i in range(0, len(files), 2):
        rgb = frame(i)
        h, w = rgb.shape[:2]
        sizes[i] = (w, h)
        rows = [d for d in detector(rgb) if d[0] in (0, 2) and d[5] - d[3] >= 25]
        frames.append((i / 10, w, h, rows, False))

    def images(times):
        for t in sorted(times):
            yield t, Image.fromarray(frame(round(t * 10)))

    return frames, sizes, images, len(files)


def appearance(pred, gt, crops, scenes, stats, *, same_label=False):
    # A controlled same-class ranking test with one distinct reference per target.
    refs = [{p.t: p for p in t.points} for t in gt]
    gallery = defaultdict(list)
    used = set()
    for i in sorted(range(len(pred)), key=lambda i: -len(pred[i].points)):
        first, _, last = pred[i].anchors()
        if last.t - first.t < 1:
            continue

        def match(p):
            pairs = [(iou(p, r[p.t]), j) for j, r in enumerate(refs) if p.t in r]
            score, j = max(pairs, default=(0, -1))
            return j if score >= 0.5 else None

        target = match(first)
        if same_label and target is not None and gt[target].label != pred[i].label:
            continue
        if target is not None and target == match(last) and target not in used:
            used.add(target)
            gallery[gt[target].label].append(i)
    for ids in gallery.values():
        if len(ids) < 2:
            continue
        stats["queries"] += len(ids)
        stats["random_expected_hits"] += 1
        for mode, emb in (("crop_hits", crops), ("scene_hits", scenes)):
            scores = emb[ids, 0] @ emb[ids, 2].T
            # Fractional credit avoids index-order bias on identical frame embeddings.
            for i, row in enumerate(scores):
                if row[i] == row.max():
                    stats[mode] += 1 / float((row == row.max()).sum())


def supported(tracks):
    """Only retain weak detections bracketed by strong observations."""
    kept = []
    for tr in tracks:
        strong = [i for i, p in enumerate(tr.points) if p.score >= 0.35]
        if strong and strong[-1] - strong[0] >= 2:
            kept.append(Track(tr.label, tr.points[strong[0] : strong[-1] + 1]))
    return kept


def paired_interval(by_video):
    """Resample whole sequences so prompts from one recording stay together."""
    data = np.asarray([(sum(deltas), len(deltas)) for deltas in by_video if deltas])
    rng = np.random.default_rng(42)
    totals = data[rng.integers(0, len(data), size=(10000, len(data)))].sum(axis=1)
    return np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5]).tolist()


def main():
    if not verified(ROOT / "train.zip") or checksum(ROOT / "labels.zip") != LABEL_SHA:
        raise ValueError("Run python -m bench.kitti_data to verify the training data")
    model = Clip()
    detector = YoloX()
    prompts = {label: model.text(q) for label, q in PROMPTS.items()}
    totals = {
        key: Totals()
        for key in ("high_only", "two_stage", "supported", "center", "right", "left", "still")
    }
    scores = {
        key: defaultdict(list)
        for key in ("scene", "single_crop", "three_crops", "detector_class", "filtered_crop")
    }
    deltas = []
    examples = {"queries": 0, "random_expected_hits": 0, "scene_hits": 0.0, "crop_hits": 0.0}
    n_frames = n_probes = n_tracks = n_gt = 0
    started = perf_counter()
    with zipfile.ZipFile(ROOT / "train.zip") as z, zipfile.ZipFile(ROOT / "labels.zip") as labels:
        for seq in range(21):
            frames, sizes, images, length = sequence(z, seq, detector)
            gt = truth(labels.read(f"training/label_02/{seq:04d}.txt"), sizes)
            high = associate(frames, low=False)
            pred = associate(frames)
            matrix = counts(pred, gt)
            identity(high, gt, counts(high, gt), totals["high_only"])
            identity(pred, gt, matrix, totals["two_stage"])
            trimmed = supported(pred)
            identity(trimmed, gt, counts(trimmed, gt), totals["supported"])
            deltas.append([])
            for kind in ("center", "right", "left", "still"):
                behavior(pred, gt, kind, totals[kind])
            crops, scenes = encode_tracks(pred, images, model, include_scenes=True)
            appearance(pred, gt, crops, scenes, examples)
            for label, query in prompts.items():
                ranking = {
                    "scene": normalized(scenes.mean(1)) @ query,
                    "single_crop": crops[:, 1] @ query,
                    "three_crops": normalized(crops.mean(1)) @ query,
                    "detector_class": np.array(
                        [
                            np.mean([p.score for p in tr.points]) if tr.label == label else -1.0
                            for tr in pred
                        ]
                    ),
                }
                ranking["filtered_crop"] = ranking["three_crops"]
                for method, values in ranking.items():
                    if method in ("detector_class", "filtered_crop"):
                        values = values.copy()
                        # A hard category filter returns no hits outside that class.
                        mask = ranking["detector_class"] >= 0
                        ap = retrieval(
                            values[mask],
                            [p for p, m in zip(pred, mask) if m],
                            gt,
                            matrix[mask],
                            label,
                        )
                    else:
                        ap = retrieval(values, pred, gt, matrix, label)
                    if ap is not None:
                        scores[method][label].append(ap)
                        if method == "three_crops":
                            deltas[-1].append(ap - scores["scene"][label][-1])
            n_frames += length
            n_probes += len(frames)
            n_tracks += len(pred)
            n_gt += len(gt)
            print(
                f"Sequence {seq:02d} | {len(frames)} probes | {len(pred)} predictions | {len(gt)} references",
                flush=True,
            )
    if n_frames != 8008:
        raise ValueError("Incomplete run")
    result = {
        "sequences": 21,
        "crop_minus_scene_bootstrap_95": paired_interval(deltas),
        "source_frames": n_frames,
        "appearance": examples,
        "probes": n_probes,
        "tracks": n_tracks,
        "reference_tracks": n_gt,
        "wall_seconds": round(perf_counter() - started, 2),
        "python": platform.python_version(),
        "arch": platform.machine(),
        "system": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.release(),
        "packages": {
            p: version(p)
            for p in (
                "numpy",
                "opencv-python",
                "trackers",
                "supervision",
                "scipy",
                "onnxruntime",
                "Pillow",
            )
        },
        "metrics": {key: t.summary() for key, t in totals.items()},
        "retrieval": {
            k: {
                "mAP": float(np.mean([v for seqs in vals.values() for v in seqs])),
                "classes": {
                    label: {"queries": len(v), "AP": float(np.mean(v))} for label, v in vals.items()
                },
            }
            for k, vals in scores.items()
        },
    }
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "metrics.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
