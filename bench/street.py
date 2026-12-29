"""Build the compact CC0 street demonstration without audio or source metadata."""

from pathlib import Path

import av

from shotweave.model import fetch

from .reels import ROOT, SOURCES

STREET = Path(__file__).resolve().parents[1] / "docs" / "street.mp4"


def main():
    source = SOURCES["traffic"]
    path = ROOT / "traffic.webm"
    fetch(source["url"], path, source["sha256"])
    with av.open(str(path)) as movie, av.open(str(STREET), "w") as dest:
        out = dest.add_stream("libx264", rate=20)
        out.width, out.height = 960, 720
        out.pix_fmt = "yuv420p"
        out.options = {"crf": "22", "threads": "1"}
        due = 0
        for f in movie.decode(video=0):
            if f.time + 1e-6 >= due:
                frame = av.VideoFrame.from_image(f.to_image().resize((960, 720)))
                frame.pts = None
                frame.pict_type = 0
                dest.mux(out.encode(frame))
                due += 0.05
        dest.mux(out.encode())


if __name__ == "__main__":
    main()
