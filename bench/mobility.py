"""Compare mobile-camera retrieval, identity continuity and motion on fixed detections."""

import json
import platform
import sys
import zipfile
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from shotweave import motion
from shotweave.model import normalized
from shotweave.recovery import barriers, extend, links, merge
from shotweave.reid import fuse
from shotweave.tracking import associate

from .cache_motion import ROOT, read
from .cache_reid import fingerprint, path_for
from .kitti_data import LABEL_SHA, checksum
from .mot import Totals, appearance, counts, identity, truth
from .world import FILES, targets


def dominant(matrix, tracks, index):
    row = matrix[index]
    if (
        len(row)
        and row.max() >= max(2, len(tracks[index].points) * 0.5)
        and (row == row.max()).sum() == 1
    ):
        return int(row.argmax())


def fragment_search(tracks, matrix):
    """Rank later fragments against every same-class distractor, including false positives."""
    ids = [dominant(matrix, tracks, i) for i in range(len(tracks))]
    stats = Counter()
    used = set()
    for i, tr in enumerate(tracks):
        if ids[i] is None or ids[i] in used:
            continue
        gallery = [
            j
            for j, b in enumerate(tracks)
            if b.label == tr.label and b.points[0].t > tr.points[-1].t
        ]
        if (
            len(gallery) < 2
            or not any(ids[j] == ids[i] for j in gallery)
            or all(ids[j] == ids[i] for j in gallery)
        ):
            continue
        used.add(ids[i])
        stats["queries"] += 1
        for name in ("vector", "reid", "features"):
            sims = [float(getattr(tr, name) @ getattr(tracks[j], name)) for j in gallery]
            winners = [j for j, s in zip(gallery, sims, strict=True) if s == max(sims)]
            stats[name] += sum(ids[j] == ids[i] for j in winners) / len(winners)
    return stats


def prepare(seq, labels):
    result = defaultdict(Counter)
    frames, pairs = read(seq)
    tracks = associate(frames)
    keys = []
    gt = truth(labels, {round(t * 10): (w, h) for t, w, h, *_ in frames}, keys=keys)
    classify = targets(seq, labels, gt, keys)
    warps = {f[0]: motion.estimate(p) for f, p in zip(frames, pairs, strict=True)}
    result["counts"].update(
        probes=len(frames),
        tracks=len(tracks),
        reference=len(gt),
        road_fits=sum(w.road is not None for w in warps.values()),
        affine_fits=sum(w.affine is not None for w in warps.values()),
    )
    with np.load(path_for(seq), allow_pickle=False) as z:
        if z["anchors"].item() != fingerprint(tracks):
            raise ValueError("Rerun bench.cache_reid after track changes")
        clip, ids, colors = z["clip"], z["ids"], z["colors"]
    for name, emb in [
        ("clip", clip),
        ("reid", ids),
        ("color", colors),
        ("fusion", fuse(clip, ids, colors)),
    ]:
        stats = Counter()
        appearance(tracks, gt, emb, clip, stats, same_label=True)
        result["rank1"][name] = stats["crop_hits"]
        result["rank1"]["queries"] = stats["queries"]
        result["rank1"]["random"] = stats["random_expected_hits"]
    for tr, c, v, h in zip(tracks, clip, ids, colors, strict=True):
        tr.vector = normalized(c.mean(0))
        tr.reid = normalized(v.mean(0))
        tr.features = fuse(tr.vector, tr.reid, h.mean(0))

    def score(name, pred):
        m = counts(pred, gt)
        totals = Totals()
        identity(pred, gt, m, totals)
        result[name].update(vars(totals))
        valid = np.array([[p.label == g.label for g in gt] for p in pred], bool).reshape(m.shape)
        m = m * valid
        result[name]["fragmented"] = int(((m >= 3).sum(0) > 1).sum())
        return m

    result["future_fragments"] = fragment_search(tracks, score("byte", tracks))
    score("byte_filtered", [t for t in tracks if t.confidence >= 0.5])
    score("high_only", associate(frames, low=False))
    expanded = extend(tracks, frames)
    matrix = score("extended", expanded)
    for mode, name in [(False, "geometry"), (True, "gated")]:
        edges = links(expanded, barriers(frames), mode)
        for i, j in edges.items():
            a, b = dominant(matrix, expanded, i), dominant(matrix, expanded, j)
            result[name]["unverified" if None in (a, b) else "correct" if a == b else "wrong"] += 1
        final = merge(expanded, edges)
        score(name, final)
    score("gated_filtered", [t for t in final if t.confidence >= 0.5])
    return result, final, warps, classify


def evaluate(seq, labels):
    result, final, warps, classify = prepare(seq, labels)
    samples = defaultdict(list)
    # Hold detections, associations and windows fixed across motion tests.
    for tr in final:
        for run in motion.windows(tr.points):
            target = classify(tr.label, run)
            if target is None:
                continue
            stationary, moving = target
            for mode, baseline, adaptive in (
                ("raw", "raw", "raw_scaled"),
                ("affine", "affine", "affine_scaled"),
                ("road", "fixed", "road"),
            ):
                values = motion.evidence(run, warps, mode)
                if moving:
                    samples[mode].append(
                        (stationary, *(values if values is not None else (np.inf, 0)))
                    )
                for method, pred in [
                    (baseline, motion.stationary(values, 0.32, 0)),
                    (adaptive, motion.stationary(values)),
                ]:
                    c = result[("mobile_" if moving else "slow_") + method]
                    if pred is None:
                        c["unknown"] += 1
                    if stationary:
                        c["tp" if pred else "fn"] += 1
                    else:
                        c["fp" if pred else "tn"] += 1
    return result, samples


def leave_one_out(samples):
    """Calibrate each motion baseline on all other recordings, then pool test counts."""
    base, gain = np.meshgrid(
        [0.02, 0.04, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64, 1.0],
        [0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65],
    )
    result = {}
    for mode in ("raw", "affine", "road"):
        folds = []
        for sample in samples:
            truth, err, shift = np.asarray(sample[mode]).reshape(-1, 3).T
            actual = truth[:, None] > 0
            pred = err[:, None] <= base.ravel() + shift[:, None] * gain.ravel()
            folds.append(
                np.stack(
                    [
                        (actual & pred).sum(0),
                        (~actual & pred).sum(0),
                        (~actual & ~pred).sum(0),
                        (actual & ~pred).sum(0),
                    ]
                )
            )
        all_counts = np.sum(folds, axis=0)
        counts = np.zeros(4, int)
        for test in folds:
            tp, fp, tn, fn = all_counts - test
            scores = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
            counts += test[:, np.argmax(scores)]
        tp, fp, tn, fn = counts
        result[mode] = {
            "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
            "tp_fp_tn_fn": counts.tolist(),
        }
    return result


def summarize(rows):
    totals = defaultdict(Counter)
    for row in rows:
        for k, v in row.items():
            totals[k].update(v)
    for name, c in totals.items():
        if "matched" in c:
            c.update({"idf1": 2 * c["matched"] / max(1, c["predicted"] + c["reference"])})
        elif name.startswith(("mobile_", "slow_")):
            tp, fp, tn, fn = [c[k] for k in ("tp", "fp", "tn", "fn")]
            c["balanced_accuracy"] = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
            c["f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
            c["precision"] = tp / max(1, tp + fp)
            c["recall"] = tp / max(1, tp + fn)
    return totals


def paired_intervals(rows):
    """Resample entire videos together across methods, never overlapping windows."""
    rng = np.random.default_rng(42)
    sample = rng.integers(len(rows), size=(10000, len(rows)))

    def counts_for(name, fields):
        values = np.asarray([[r[name][k] for k in fields] for r in rows])
        return values[sample].sum(axis=1).T

    def accuracy(name):
        tp, fp, tn, fn = counts_for(name, ("tp", "fp", "tn", "fn"))
        return 0.5 * (tp / (tp + fn) + tn / (tn + fp))

    def idf(name):
        m, p, r = counts_for(name, ("matched", "predicted", "reference"))
        return 2 * m / (p + r)

    with np.errstate(invalid="ignore"):
        f, c, n = counts_for("rank1", ("fusion", "clip", "queries"))
        changes = {
            "rank1_fusion_minus_clip": (f - c) / n,
            "idf1_gated_minus_byte": idf("gated") - idf("byte"),
            "idf1_gated_minus_geometry": idf("gated") - idf("geometry"),
            "mobile_balanced_road_minus_affine_scaled": accuracy("mobile_road")
            - accuracy("mobile_affine_scaled"),
        }
    return {
        name: {
            "draws": int(np.isfinite(x).sum()),
            "bounds": np.nanpercentile(x, [2.5, 97.5]).tolist(),
        }
        for name, x in changes.items()
    }


def main():
    for name, sha in {**FILES, "labels": LABEL_SHA}.items():
        if checksum(ROOT / f"{name}.zip") != sha:
            raise ValueError("Verify data with bench.kitti_data and bench.world")
    with zipfile.ZipFile(ROOT / "labels.zip") as labels:
        rows, samples = zip(
            *(evaluate(i, labels.read(f"training/label_02/{i:04d}.txt")) for i in range(21)),
            strict=True,
        )
    data = {
        "dev_00_10": summarize(rows[:11]),
        "validation_11_20": summarize(rows[11:]),
        "all": summarize(rows),
        "mobile_leave_one_sequence_out": leave_one_out(samples),
        "validation_paired_95": paired_intervals(rows[11:]),
        "all_paired_95": paired_intervals(rows),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "versions": {
            p: version(p)
            for p in (
                "openvino",
                "numpy",
                "scipy",
                "opencv-python",
                "trackers",
                "onnxruntime",
                "supervision",
            )
        },
    }
    if data["all"]["counts"]["probes"] != sum((n + 1) // 2 for n in lengths()):
        raise ValueError("Incomplete cache")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "mobility.json"
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(path)


def lengths():
    with zipfile.ZipFile(ROOT / "train.zip") as z:
        counts = Counter(
            n.split("/")[2]
            for n in z.namelist()
            if n.startswith("training/image_02/") and n.endswith(".png")
        )
    if sum(counts.values()) != 8008:
        raise ValueError("Incomplete KITTI train split")
    return counts.values()


if __name__ == "__main__":
    main()
