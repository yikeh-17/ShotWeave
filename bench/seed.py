"""Add the benchmark reels to a stopped local library for a quick demo."""

import argparse
from shutil import copyfile
from uuid import uuid4

from shotweave import objects
from shotweave.detector import PATH, YoloX
from shotweave.index import analyze
from shotweave.model import HOME, Clip, digest
from shotweave.store import Store
from shotweave.tracking import track_video

from .reels import ROOT, build, manifest
from .sample import SAMPLE
from .street import STREET


def seed():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reels", action="store_true", help="Use all benchmark reels instead of the bundled sample"
    )
    args = parser.parse_args()
    if args.reels and not all((ROOT / f"{name}.mp4").is_file() for name, _ in manifest()):
        build()
    db = Store(HOME / "library")
    model = Clip()
    detector = YoloX() if PATH.exists() else None
    inputs = [ROOT / f"{name}.mp4" for name, _ in manifest()] if args.reels else [SAMPLE, STREET]
    for src in inputs:
        existing = next(
            (
                v
                for v in db.library()
                if v["state"] == "ready"
                and v["name"] == src.name
                and db.media(v["id"]).exists()
                and digest(db.media(v["id"])) == digest(src)
            ),
            None,
        )
        if existing:
            if detector and existing["tracks"] is None:
                tracks = track_video(src, detector, model)
                with db.connect() as conn:
                    objects.save(conn, existing["id"], tracks, existing["seconds"])
                print("Indexed objects", src.name, len(tracks))
            continue
        key = uuid4().hex
        shots, meta = analyze(src, model)
        db.begin(key, src.name)
        copyfile(src, db.media(key))
        db.publish(key, shots, meta, track_video(src, detector, model) if detector else None)
        print("Indexed", src.name)


if __name__ == "__main__":
    seed()
