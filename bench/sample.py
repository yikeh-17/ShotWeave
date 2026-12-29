"""Rebuild the small offline example from the verified benchmark cache."""

from pathlib import Path

import av

from shotweave.model import digest

from .reels import FPS, ROOT, SOURCES, frames

SAMPLE = Path(__file__).resolve().parents[1] / "docs" / "sample.mp4"


def main():
    with av.open(str(SAMPLE), "w") as dest:
        out = dest.add_stream("libx264", rate=FPS)
        out.width, out.height = 640, 360
        out.pix_fmt = "yuv420p"
        out.options = {"crf": "25", "threads": "1"}
        for key in ("butterfly", "fire", "egret", "turtle", "jelly"):
            path = ROOT / f"{key}.webm"
            if digest(path) != SOURCES[key]["sha256"]:
                raise ValueError("Rebuild the benchmark cache first")
            seq = frames(path, 0)
            for _ in range(3 * FPS):
                dest.mux(out.encode(av.VideoFrame.from_image(next(seq))))
            seq.close()
        dest.mux(out.encode())


if __name__ == "__main__":
    main()
