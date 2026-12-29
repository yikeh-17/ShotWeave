"""One SQLite transaction publishes all segments for a completed asset."""

import sqlite3
from contextlib import contextmanager

import numpy as np

from . import objects
from .search import Segment


class Store:
    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS videos (
              id TEXT PRIMARY KEY, name TEXT, state TEXT, seconds REAL DEFAULT 0,
              frames INTEGER DEFAULT 0, probes INTEGER DEFAULT 0, encoded INTEGER DEFAULT 0,
              shots INTEGER DEFAULT 0, error TEXT);
            CREATE TABLE IF NOT EXISTS shots (
              video TEXT REFERENCES videos(id) ON DELETE CASCADE, position INTEGER,
              start REAL, end REAL, motion REAL, samples INTEGER, vector BLOB, preview BLOB,
              PRIMARY KEY(video, position));
            CREATE INDEX IF NOT EXISTS time_filter ON shots(video,start);
            """)
            objects.initialize(db)
            db.execute(
                "UPDATE videos SET state='failed', error='Indexing interrupted' WHERE state='indexing'"
            )

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.root / "library.sqlite3", timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def media(self, key):
        return self.root / f"{key}.mp4"

    def begin(self, key, name):
        with self.connect() as db:
            db.execute("INSERT INTO videos(id,name,state) VALUES (?,?,'indexing')", (key, name))

    def progress(self, key, t):
        with self.connect() as db:
            db.execute("UPDATE videos SET seconds=? WHERE id=?", (t, key))

    def fail(self, key, message):
        with self.connect() as db:
            db.execute("UPDATE videos SET state='failed',error=? WHERE id=?", (message, key))
        self.media(key).unlink(missing_ok=True)

    def publish(self, key, shots, meta, tracks=None):
        with self.connect() as db:
            if tracks is not None:
                objects.save(db, key, tracks, meta["seconds"])
            db.executemany(
                "INSERT INTO shots VALUES (?,?,?,?,?,?,?,?)",
                (
                    (
                        key,
                        i,
                        s.start,
                        s.end,
                        s.motion,
                        s.samples,
                        s.vector.astype("<f4").tobytes(),
                        s.preview,
                    )
                    for i, s in enumerate(shots)
                ),
            )
            db.execute(
                """UPDATE videos SET state='ready', seconds=?,frames=?,probes=?,encoded=?,shots=?
                          WHERE id=?""",
                (meta["seconds"], meta["frames"], meta["probes"], meta["encoded"], len(shots), key),
            )

    def library(self):
        with self.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT videos.*,object_runs.count AS tracks FROM videos LEFT JOIN object_runs ON object_runs.video=videos.id ORDER BY videos.rowid DESC"
                )
            ]

    def segments(self, video, start, end, motion):
        sql = """SELECT video,name,position,start,end,motion,vector
               FROM shots JOIN videos ON videos.id=shots.video
               WHERE state='ready' AND start>=? AND end<=? AND motion>=?"""
        args = [start, end, motion]
        if video:
            sql += " AND video=?"
            args.append(video)
        with self.connect() as db:
            return [
                Segment(*row[:-1], np.frombuffer(row[-1], dtype="<f4"))
                for row in db.execute(sql + " ORDER BY video,position", args)
            ]

    def timeline(self, key):
        with self.connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT position,start,end,motion,samples FROM shots WHERE video=? ORDER BY position",
                    (key,),
                )
            ]

    def preview(self, key, pos):
        with self.connect() as db:
            row = db.execute(
                "SELECT preview FROM shots WHERE video=? AND position=?", (key, pos)
            ).fetchone()
            return row[0] if row else None

    def remove(self, key):
        with self.connect() as db:
            deleted = db.execute(
                "DELETE FROM videos WHERE id=? AND state!='indexing'", (key,)
            ).rowcount
        if deleted:
            self.media(key).unlink(missing_ok=True)
        return deleted
