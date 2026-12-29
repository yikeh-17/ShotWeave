"""Measure SQL materialization plus exact ranking with synthetic unit vectors."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from shotweave.index import Shot
from shotweave.model import HOME, normalized
from shotweave.search import rank
from shotweave.store import Store


def run():
    rng = np.random.default_rng(42)
    result = {}
    query, then = normalized(rng.standard_normal((2, 512), dtype=np.float32))
    with TemporaryDirectory() as tmp:
        store = Store(Path(tmp))
        for i in range(100):
            vectors = normalized(rng.standard_normal((100, 512), dtype=np.float32))
            rows = [Shot(j * 2, j * 2 + 2, v, 0.03, 1, b"") for j, v in enumerate(vectors)]
            store.begin(str(i), "synthetic")
            store.publish(
                str(i), rows, {"seconds": 200, "frames": 2400, "probes": 800, "encoded": 100}
            )
            if i + 1 not in [1, 10, 100]:
                continue
            result[str(i + 1)] = {}
            for key in ["all", "one_video"]:
                times = []
                for _ in range(31):
                    t = perf_counter()
                    candidates = store.segments("0" if key == "one_video" else "", 0, 1801, 0)
                    hits = rank(candidates, query, then)
                    times.append(1000 * (perf_counter() - t))
                    assert len(hits) == 10
                median, p95 = np.percentile(times[1:], [50, 95])
                result[str(i + 1)][key] = {
                    "shots": len(candidates),
                    "median_ms": round(float(median), 3),
                    "p95_ms": round(float(p95), 3),
                }
    return result


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else HOME / "scale.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(run(), indent=2) + "\n")
    print(target.read_text())
