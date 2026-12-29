"""Backfill object tracks on existing local videos while the server is stopped."""

import argparse

from .detector import YoloX
from .model import HOME, Clip
from .objects import save
from .store import Store
from .tracking import track_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", help="Only index the given library ID")
    parser.add_argument(
        "--refresh", action="store_true", help="Also replace existing object indexes"
    )
    args = parser.parse_args()
    db = Store(HOME / "library")
    candidates = [
        row
        for row in db.library()
        if row["state"] == "ready"
        and (not args.video or row["id"] == args.video)
        and (row["tracks"] is None or args.refresh)
    ]
    if not candidates:
        print("No eligible videos.")
        return
    detector = YoloX()
    encoder = Clip()
    for row in candidates:
        tracks = track_video(db.media(row["id"]), detector, encoder)
        with db.connect() as conn:
            save(conn, row["id"], tracks, row["seconds"])
        print(f"Indexed {len(tracks)} tracks for {row['id']}")


if __name__ == "__main__":
    main()
