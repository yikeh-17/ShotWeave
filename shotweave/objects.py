"""Track and interval persistence with query-time class and behavior filters."""

import json

import numpy as np

from .behavior import events

SCHEMA = """
CREATE TABLE IF NOT EXISTS object_runs(
 video TEXT PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
 count INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS tracks(
 video TEXT REFERENCES videos(id) ON DELETE CASCADE,
 track INTEGER, label TEXT, path TEXT, vector BLOB, preview BLOB, confidence REAL,
 PRIMARY KEY(video,track));
CREATE TABLE IF NOT EXISTS appearances(
 video TEXT, track INTEGER, features BLOB NOT NULL, joins TEXT NOT NULL,
 PRIMARY KEY(video,track),
 FOREIGN KEY(video,track) REFERENCES tracks(video,track) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS events(
 video TEXT, track INTEGER, ordinal INTEGER, kind TEXT, start REAL, end REAL,
 PRIMARY KEY(video,track,ordinal),
 FOREIGN KEY(video,track) REFERENCES tracks(video,track) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS event_lookup ON events(kind,video,start);
CREATE INDEX IF NOT EXISTS track_label ON tracks(label,video);
"""


def initialize(db):
    db.executescript(SCHEMA)
    if "confidence" not in {r[1] for r in db.execute("PRAGMA table_info(tracks)")}:
        db.execute("BEGIN IMMEDIATE")
        db.execute("ALTER TABLE tracks ADD COLUMN confidence REAL")
        for row in db.execute("SELECT video,track,path FROM tracks"):
            samples = json.loads(row[2])
            db.execute(
                "UPDATE tracks SET confidence=? WHERE video=? AND track=?",
                (sum(p[5] for p in samples) / len(samples), row[0], row[1]),
            )


def save(db, key, tracks, duration):
    db.execute("DELETE FROM tracks WHERE video=?", (key,))
    for idx, tr in enumerate(tracks, 1):
        path = [
            [round(p.t, 6), *[round(c, 6) for c in p.box], round(p.score, 4)] for p in tr.points
        ]
        db.execute(
            "INSERT INTO tracks VALUES (?,?,?,?,?,?,?)",
            (
                key,
                idx,
                tr.label,
                json.dumps(path, separators=(",", ":")),
                tr.vector.astype("<f4").tobytes(),
                tr.preview,
                tr.confidence,
            ),
        )
        if tr.features is not None:
            db.execute(
                "INSERT INTO appearances VALUES (?,?,?,?)",
                (key, idx, tr.features.astype("<f4").tobytes(), json.dumps(tr.joins)),
            )
        db.executemany(
            "INSERT INTO events VALUES (?,?,?,?,?,?)",
            (
                (key, idx, i, e.kind, e.start, e.end)
                for i, e in enumerate(events(tr, duration))
                if e.end > e.start
            ),
        )
    db.execute("INSERT OR REPLACE INTO object_runs VALUES (?,?)", (key, len(tracks)))


def find(
    store,
    query=None,
    video="",
    label="",
    kind="visible",
    start=0,
    end=1801,
    seconds=0,
    limit=24,
    exclude=None,
    appearance=False,
    min_confidence=0,
):
    sql = """SELECT e.video,e.track,e.ordinal,t.label,e.kind,e.start,e.end,v.name,t.confidence
           FROM events e JOIN tracks t USING(video,track)
           JOIN videos v ON v.id=e.video
           WHERE e.kind=? AND e.start>=? AND e.end<=? AND e.end-e.start>=? AND v.state='ready'"""
    args = [kind, start, end, seconds - 1e-6]
    if min_confidence:
        sql += " AND t.confidence>=?"
        args.append(min_confidence)
    if appearance:
        if not label or query is None:
            raise ValueError("Appearance queries require a class and reference")
        sql += " AND EXISTS(SELECT 1 FROM appearances a WHERE a.video=t.video AND a.track=t.track)"
    if exclude:
        sql += " AND NOT (e.video=? AND e.track=?)"
        args.extend(exclude)
    if video:
        sql += " AND e.video=?"
        args.append(video)
    if label:
        sql += " AND t.label=?"
        args.append(label)
    order = "t.confidence DESC," if query is None and label else ""
    sql += " ORDER BY " + order + "v.rowid DESC,e.start,e.track,e.ordinal"
    with store.connect() as db:
        if query is None:
            return [dict(row, score=None) for row in db.execute(sql + " LIMIT ?", [*args, limit])]
        # Read one vector per qualifying identity even if it generated many events.
        db.execute("BEGIN")
        hits = [dict(row) for row in db.execute(sql, args)]
        if not hits:
            return []
        source = "appearances" if appearance else "tracks"
        column = "features" if appearance else "vector"
        vectors = db.execute(
            "WITH eligible AS ("
            + sql
            + f") SELECT t.video,t.track,t.{column} FROM {source} t JOIN (SELECT DISTINCT video,track FROM eligible) USING(video,track)",
            args,
        ).fetchall()
        matrix = np.stack([np.frombuffer(r[2], dtype="<f4") for r in vectors])
        scores = {(r[0], r[1]): float(score) for r, score in zip(vectors, matrix @ query)}
    for hit in hits:
        hit["ranker"] = "reid" if appearance else "clip"
        hit["score"] = scores[hit["video"], hit["track"]]
    return sorted(hits, key=lambda h: -h["score"])[:limit]


def detail(store, video, track):
    with store.connect() as db:
        row = db.execute(
            "SELECT label,path,joins FROM tracks LEFT JOIN appearances USING(video,track) WHERE video=? AND track=?",
            (video, track),
        ).fetchone()
        if not row:
            return None
        intervals = [
            dict(r)
            for r in db.execute(
                "SELECT ordinal,kind,start,end FROM events WHERE video=? AND track=? ORDER BY start,ordinal",
                (video, track),
            )
        ]
        return {
            "reid": row[2] is not None,
            "joins": json.loads(row[2] or "[]"),
            "label": row[0],
            "path": json.loads(row[1]),
            "events": intervals,
        }
