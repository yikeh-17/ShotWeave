"""Paired motion tests against the original KITTI v0.3 reference windows."""

import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from shotweave import motion

from .kitti_data import LABEL_SHA, ROOT, checksum
from .mobility import prepare, summarize
from .world import FILES


def evaluate(seq, labels):
    _, tracks, warps, classify = prepare(seq, labels)
    result = defaultdict(Counter)
    for track in tracks:
        for run, flags in motion.decisions(track.points, warps):
            target = classify(track.label, run)
            if target is None:
                continue
            stationary, moving = target
            group = "mobile_" if moving else "slow_"
            methods = {
                "road": flags["stable"],
                "long": flags["wide"],
                "symmetric": motion.agreement(run, warps),
                "context": flags["strict"],
            }
            for name, pred in methods.items():
                c = result[group + name]
                if pred is None:
                    c["unknown"] += 1
                if stationary:
                    c["tp" if pred else "fn"] += 1
                else:
                    c["fp" if pred else "tn"] += 1
    return result


def paired(rows, method):
    rng = np.random.default_rng(42)
    sample = rng.integers(len(rows), size=(10000, len(rows)))

    def metrics(method):
        counts = np.asarray(
            [[r["mobile_" + method][k] for k in ("tp", "fp", "tn", "fn")] for r in rows]
        )
        tp, fp, tn, fn = counts[sample].sum(axis=1).T
        with np.errstate(invalid="ignore"):
            return {
                "precision": tp / (tp + fp),
                "recall": tp / (tp + fn),
                "f1": 2 * tp / (2 * tp + fp + fn),
                "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
            }

    old = metrics("road")
    return {
        k: np.nanpercentile(v - old[k], [2.5, 97.5]).tolist() for k, v in metrics(method).items()
    }


def main():
    for name, sha in {**FILES, "labels": LABEL_SHA}.items():
        if checksum(ROOT / f"{name}.zip") != sha:
            raise ValueError("Verify calibration, poses and labels")
    with zipfile.ZipFile(ROOT / "labels.zip") as labels:
        rows = [evaluate(i, labels.read(f"training/label_02/{i:04d}.txt")) for i in range(21)]
    reference = json.loads(Path(__file__).with_name("mobility.json").read_text())
    report = {}
    for key, subset in [("dev_00_10", rows[:11]), ("validation_11_20", rows[11:]), ("all", rows)]:
        metrics = summarize(subset)
        for group in ("mobile_road", "slow_road"):
            if metrics[group] != reference[key][group]:
                raise ValueError("Baseline changed, check the inference cache")
        report[key] = dict(
            metrics, mobile_paired_95={name: paired(subset, name) for name in ("long", "context")}
        )
        print(key)
        for k, v in metrics.items():
            if "precision" in v:
                print(
                    k,
                    *(v.get(field, 0) for field in ("tp", "fp")),
                    *(
                        round(100 * v[f], 2)
                        for f in ("precision", "recall", "f1", "balanced_accuracy")
                    ),
                )
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "context.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
