"""Construct a reproducible hard-cut stress test using only CC0 video."""

import json
from pathlib import Path
from time import sleep

import av
from PIL import ImageOps

from shotweave.model import HOME, digest, fetch

ROOT = HOME / "benchmark"
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
ORDERS = [
    "elephant train fire egret jelly cat waterfall butterfly traffic turtle",
    "turtle traffic butterfly waterfall cat jelly egret fire train elephant",
    "fire turtle cat train waterfall traffic egret butterfly elephant jelly",
]
LENGTHS = [3.25, 2, 4.25, 1.25, 3.75, 2.75, 4, 1.5, 3.5, 2.25]
FPS = 12


def manifest():
    for i, order in enumerate(ORDERS):
        time = 0.0
        labels = []
        for j, key in enumerate(order.split()):
            duration = LENGTHS[(j + 3 * i) % 10] + (1 if j % 2 == 0 else -1) / FPS
            labels.append((key, time, time + duration))
            time += duration
        yield f"reel-{i + 1}", labels


def frames(path, offset):
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        if offset:
            movie.seek(int(offset / stream.time_base), stream=stream)
        for frame in movie.decode(stream):
            if frame.time + 1e-5 >= offset:
                yield ImageOps.fit(frame.to_image(), (640, 360))
                offset += 1 / FPS


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    clips = {}
    for key, data in SOURCES.items():
        path = ROOT / f"{key}.webm"
        if not path.exists():
            sleep(3)
        fetch(data["url"], path, data["sha256"])
        assert digest(path) == data["sha256"]
        seq = frames(path, {"waterfall": 28, "train": 6}.get(key, 0))
        clips[key] = [next(seq) for _ in range(int(max(LENGTHS) * FPS) + 1)]
        seq.close()
    for name, labels in manifest():
        with av.open(str(ROOT / f"{name}.mp4"), "w") as dest:
            out = dest.add_stream("libx264", rate=FPS)
            out.width, out.height = 640, 360
            out.pix_fmt = "yuv420p"
            out.options = {"crf": "20", "threads": "1"}
            for key, start, end in labels:
                for img in clips[key][: round((end - start) * FPS)]:
                    dest.mux(out.encode(av.VideoFrame.from_image(img)))
            dest.mux(out.encode())
        print(f"Built {name}")


if __name__ == "__main__":
    build()
