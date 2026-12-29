"""Paired temporal localization benchmark. No source metadata enters ranking."""

import itertools
import json
import platform
import statistics
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from PIL import Image

from shotweave.index import analyze
from shotweave.model import REVISION, Clip
from shotweave.search import Segment, rank

from .reels import ROOT, SOURCES, manifest


def overlap(hit, label):
    video, start, end = label
    if video != hit["video"]:
        return 0.0
    return max(0.0, min(end, hit["end"]) - max(start, hit["start"])) / (
        max(end, hit["end"]) - min(start, hit["start"])
    )


def labels():
    singles, pairs = defaultdict(list), defaultdict(list)
    for name, items in manifest():
        for key, start, end in items:
            singles[key].append((name, start, end))
        for (a, start, split), (b, _, end) in itertools.pairwise(items):
            pairs[a, b].append((name, start, split, end))
    return singles, pairs


def pair_match(hit, truth):
    for video, start, split, end in truth:
        first = overlap(dict(hit, end=hit["transition"]), (video, start, split))
        second = overlap(dict(hit, start=hit["transition"]), (video, split, end))
        if min(first, second) >= 0.5:
            return True
    return False


def evaluate(rows, vectors):
    singles, pairs = labels()
    ious = []
    recall = []
    details = {}
    for q, truth in singles.items():
        hits = rank(rows, vectors[q], limit=3)
        remaining = list(truth)
        for hit in hits:
            if remaining:
                target = max(remaining, key=lambda t: overlap(hit, t))
                if overlap(hit, target) >= 0.5:
                    remaining.remove(target)
        recall.append(1 - len(remaining) / len(truth))
        ious.append(max(overlap(hits[0], target) for target in truth))
        details[q] = [round(ious[-1], 4), len(truth) - len(remaining)]
    stats = {
        "mean_iou": statistics.mean(ious),
        "recall3": statistics.mean(recall),
        "per_query": details,
    }
    for blind in [True, False]:
        success = []
        for (a, b), truth in pairs.items():
            hits = rank(rows, vectors[a], vectors[b], limit=1, unordered=blind)
            if hits and pair_match(hits[0], truth):
                success.append(f"{a}>{b}")
        stats["blind" if blind else "ordered"] = {
            "hits": len(success),
            "total": len(pairs),
            "matches": success,
        }
    return stats


def run(mode, model):
    rows = []
    encoded = probes = 0
    start = perf_counter()
    for name, _ in manifest():
        shots, meta = analyze(ROOT / f"{name}.mp4", model, mode)
        probes += meta["probes"]
        encoded += meta["encoded"]
        rows.extend(
            Segment(name, name, i, s.start, s.end, s.motion, s.vector) for i, s in enumerate(shots)
        )
    return rows, {
        "seconds": round(perf_counter() - start, 4),
        "encoded": encoded,
        "probes": probes,
        "shots": len(rows),
        "vector_bytes": sum(s.vector.nbytes for s in rows),
    }


def main():
    model = Clip()
    vectors = {k: model.text(v["query"]) for k, v in SOURCES.items()}
    model.images([Image.new("RGB", (224, 224))])
    modes = ["uniform", "dense", "sparse", "adaptive"]
    out = {
        "system": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "model": REVISION,
        "packages": {p: version(p) for p in ["av", "pillow", "numpy", "onnxruntime", "tokenizers"]},
        "results": {},
    }
    timings = defaultdict(list)
    for cycle in range(3):
        for mode in modes[cycle:] + modes[:cycle]:
            rows, meta = run(mode, model)
            timings[mode].append(meta.pop("seconds"))
            if not cycle:
                out["results"][mode] = dict(**meta, **evaluate(rows, vectors))
            print(mode, timings[mode], flush=True)
    for mode in modes:
        out["results"][mode].update(times=timings[mode], median=statistics.median(timings[mode]))
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
