import os
from io import BytesIO

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from bench.mot import Totals, counts, identity, retrieval
from bench.street import STREET
from shotweave.api import create_app
from shotweave.behavior import events
from shotweave.objects import detail, find, save
from shotweave.store import Store
from shotweave.tracking import Point, Track, associate


def trajectory(xs, times=None):
    times = times or [i / 5 for i in range(len(xs))]
    return Track(
        "car",
        [Point(t, (x - 0.06, 0.2, x + 0.06, 0.6), 0.9) for x, t in zip(xs, times)],
        np.array([1.0, 0.0]),
        b"jpeg",
    )


def test_complete_visit_and_direction():
    tr = trajectory([0.1, 0.4, 0.49, 0.51, 0.55, 0.72])
    found = {e.kind: e for e in events(tr, 1.15)}
    assert set(found) == {"visible", "center", "visit", "right"}
    assert found["center"].start == 0.2 and found["visit"].end == 1.0
    assert found["right"].start == 0.2 and found["right"].end == 1.0
    assert found["visible"].end == 1.15
    assert len(tr.anchors()) == 3


def test_no_bridging_line_or_dwell_across_occlusion():
    tr = trajectory([0.45, 0.45, 0.45, 0.55, 0.55, 0.55], [0, 0.2, 0.4, 1, 1.2, 1.4])
    hits = list(events(tr, 2))
    assert [x.kind for x in hits] == ["visible", "center", "center"]
    assert max(x.end - x.start for x in hits[1:]) < 0.61


def test_hysteresis_and_stationarity():
    assert {e.kind for e in events(trajectory([0.491, 0.5, 0.501, 0.502, 0.49, 0.499]), 2)} == {
        "visible",
        "still",
        "center",
    }
    assert "left" in {e.kind for e in events(trajectory([0.8, 0.49, 0.46]), 1)}


def test_real_bytetrack_low_confidence_and_cut_reset():
    frames = [
        (i / 5, 100, 100, [[2, 0.2 if i == 3 else 0.92, 25 + i, 10, 65 + i, 80]], i == 7)
        for i in range(14)
    ]
    tracks = associate(frames)
    assert len(tracks) == 2
    assert 0.6 in [p.t for p in tracks[0].points]
    assert 0.6 not in [p.t for tr in associate(frames, low=False) for p in tr.points]
    assert tracks[0].points[-1].t < tracks[1].points[0].t


def test_tracks_and_events_are_atomic_and_searchable(tmp_path):
    db = Store(tmp_path)
    db.begin("a", "sample")
    tr = trajectory([0.2, 0.4, 0.6, 0.8, 0.9])
    with db.connect() as conn:
        save(conn, "a", [tr], 1)
    assert not find(db)
    with db.connect() as conn:
        conn.execute("UPDATE videos SET state='ready'")
    assert find(db, tr.vector, kind="right", label="car")[0]["score"] == 1
    assert find(db, kind="visit", seconds=0.5) == []
    assert find(db, kind="visit", seconds=0.4)[0]["start"] == 0.2
    assert find(db, kind="visit", start=0.4) == []
    assert find(db, tr.vector, exclude=("a", 1)) == []
    assert find(db, label="person") == []
    assert len(detail(db, "a", 1)["path"]) == 5
    db.remove("a")
    assert not detail(db, "a", 1)
    with db.connect() as conn:
        for table in ["events", "tracks", "object_runs"]:
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_assignment_penalizes_duplicates_and_empty_predictions():
    tr = trajectory([0.2, 0.4, 0.6, 0.8])
    duplicate = [tr, tr]
    matrix = counts(duplicate, [tr])
    stats = Totals()
    identity(duplicate, [tr], matrix, stats)
    assert stats.summary()["f1"] == pytest.approx(2 / 3)
    assert retrieval(np.array([0.9, 0.8]), duplicate, [tr], matrix, "car") == 1
    assert retrieval(np.array([]), [], [tr], counts([], [tr]), "car") == 0
    identity([], [], counts([], []), Totals())


@pytest.mark.skipif(
    os.getenv("SHOTWEAVE_TEST_OBJECTS") != "1", reason="Requires local YOLOX and CLIP"
)
def test_real_object_api(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        headers = {"content-type": "video/mp4", "x-shotweave": "1"}
        key = c.post(
            "/api/videos?name=street.mp4", headers=headers, content=STREET.read_bytes()
        ).json()["id"]
        assert c.get("/api/videos").json()[0]["tracks"] > 0
        assert "car" in c.get("/api/categories").json()["labels"]
        hits = c.get(
            "/api/objects", params={"q": "a white car", "label": "car", "video": key}
        ).json()
        assert hits and hits[0]["score"] >= hits[-1]["score"]
        hit = c.get("/api/objects?kind=left&label=car").json()[0]
        track = hit["track"]
        path = f"/api/objects/{key}/{track}"
        assert c.get(path + "/thumb").content.startswith(b"\xff\xd8")
        assert c.get(path).json()["path"]
        similar = c.get(
            "/api/objects", params={"example_video": key, "example_track": track}
        ).json()
        assert similar and all(h["track"] != track for h in similar)
        if c.get(path).json()["reid"]:
            assert all(h["label"] == "car" and h["ranker"] == "reid" for h in similar)
            for kind in ("stable", "wide", "strict"):
                hits = c.get(f"/api/objects?kind={kind}&label=car").json()
                assert hits and all(hit["kind"] == kind for hit in hits)
        assert c.get("/api/objects?kind=bad").status_code == 400
        assert c.get("/api/objects?example_track=2").status_code == 400
        response = c.get(path + "/clip/" + str(hit["ordinal"]))
        with av.open(BytesIO(response.content)) as clip:
            assert clip.duration / 1e6 == pytest.approx(hit["end"] - hit["start"], abs=0.08)
        assert c.delete("/api/videos/" + key, headers=headers).status_code == 200
        assert c.get(path).status_code == 404


def test_class_only_search_uses_detector_confidence(tmp_path):
    db = Store(tmp_path)
    db.begin("v", "video")
    weak = trajectory([0.1, 0.2, 0.3])
    for point in weak.points:
        point.score = 0.45
    strong = trajectory([0.4, 0.5, 0.6])
    strong.vector = np.array([0.0, 1.0])
    db.publish("v", [], {"seconds": 0.6, "frames": 3, "probes": 3, "encoded": 0}, [weak, strong])
    assert find(db, label="car")[0]["track"] == 2
    assert find(db, weak.vector, label="car")[0]["track"] == 1


def test_weak_track_ends_and_pair_bootstrap():
    from bench.mot import paired_interval, supported

    tr = trajectory([0.1, 0.2, 0.3, 0.4, 0.5])
    for i in [0, 2, 4]:
        tr.points[i].score = 0.2
    assert supported([tr])[0].points == tr.points[1:4]
    assert paired_interval([[0.1], [0.1, 0.1]]) == pytest.approx([0.1, 0.1])
