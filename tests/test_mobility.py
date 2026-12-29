"""Exercise camera compensation, offline association, appearance storage and scoring."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bench.world import poses, transform
from shotweave.api import create_app
from shotweave.behavior import events
from shotweave.motion import Warp, background, correspondences, estimate, intervals, low_motion
from shotweave.recovery import barriers, extend, links, merge
from shotweave.reid import fuse
from shotweave.tracking import Point, Track


def series(start=0, n=3, x=0.4, dx=0, vec=(1.0, 0.0)):
    points = [
        Point((i + start) / 5, (x + i * dx - 0.05, 0.4, x + i * dx + 0.05, 0.7), 0.8)
        for i in range(n)
    ]
    v = np.asarray(vec)
    return Track("car", points, v, b"preview", reid=v, features=fuse(v, v, v))


def test_motion_fit_resists_outliers_and_distinguishes_pan():
    rng = np.random.default_rng(31)
    coords = rng.uniform(0.1, 0.9, (200, 2))
    pairs = np.column_stack([coords, coords + [0.04, 0]])
    pairs[:20, 2:] = rng.random((20, 2))
    warp = estimate(pairs.astype(np.float32))
    assert warp.road is not None and warp.affine is not None
    car = series(n=7, dx=0.04)
    warps = {p.t: warp for p in car.points}
    assert not low_motion(car.points, warps, "raw")
    assert low_motion(car.points, warps)
    assert not low_motion(series(n=7).points, warps)
    car.stable = intervals(car.points, warps)
    assert car.stable == [(0, 1.2)]
    assert [e.kind for e in events(car, 1.4)].count("stable") == 1
    warps[0.6] = Warp()
    assert not intervals(car.points, warps)


def test_blank_frames_and_masked_foreground():
    image = np.zeros((200, 300, 3), np.uint8)
    b = background(image, [[2, 0.9, 40, 40, 110, 100]])
    assert b.mask[50, 60] == 0 and b.mask[80, 220] == 255
    assert estimate(correspondences(b, b)).shift(series().points[0]) is None
    assert not intervals(series().points + series(6).points, {})


def test_real_flow_translation():
    rng = np.random.default_rng(50)
    frame = rng.integers(0, 256, (256, 400, 3), np.uint8)
    warp = estimate(
        correspondences(background(frame, []), background(np.roll(frame, 6, axis=1), []))
    )
    assert warp.shift(series().points[0]) == pytest.approx((0.015, 0), abs=0.002)


def test_gap_stitch_rejects_wrong_identity_and_ties():
    a, b, c = series(), series(5), series(12)
    e = links([a, b, c], [])
    assert e == {0: 1, 1: 2}
    merged = merge([a, b, c], e)[0]
    assert len(merged.points) == 9 and merged.joins == (1, 2.4)
    assert not [event for event in events(merged, 4) if event.kind == "still"]
    assert links([a, b], [1.0]) == {}
    assert links([a, series(11)], []) == {}
    assert links([a, b, series(5)], []) == {}
    assert links([a, series(5, vec=(0.0, 1.0))], []) == {}
    b.label = "truck"
    assert links([a, b], []) == {}


def test_extend_observed_boxes_without_stealing_or_crossing_cuts():
    frames = [(i / 5, 100, 100, [[2, 0.8, 35, 40, 45, 70]], i == 4) for i in range(6)]
    a, b = series(1), series(1)
    x, y = extend([a, b], frames)
    assert barriers(frames) == [0.8]
    assert len(x.points) == 4 and x.points[0].t == 0 and len(y.points) == 3
    assert len(a.points) == 3


def test_world_projection_and_inverse_extrinsics():
    data = np.zeros((2, 6))
    data[1, 1] = np.rad2deg(1 / 6378137)
    data[1, 5] = np.pi / 2
    xyz, r = poses(data)
    assert xyz[1] == pytest.approx([1, 0, 0])
    assert r[1] @ [1, 0, 0] == pytest.approx([0, 1, 0])
    calib = b"R_rect 1 0 0 0 1 0 0 0 1\nTr_velo_cam 1 0 0 0 0 1 0 2 0 0 1 0\nTr_imu_velo 1 0 0 3 0 1 0 0 0 0 1 0"
    assert transform(calib) @ [3, 2, 0, 1] == pytest.approx([0, 0, 0, 1])


def test_api_reid_excludes_other_classes_legacy_and_reference(tmp_path):
    app = create_app(tmp_path, encoder=object())
    with TestClient(app) as c:
        db = app.state.db
        db.begin("v", "example.mp4")
        a, b, d, person, old = [series(n=6) for _ in range(5)]
        person.label = "person"
        person.features = np.ones(8)
        old.features = None
        b.vector = np.array([0.0, 1.0])
        b.stable = ((0, 1),)
        b.joins = (0.4,)
        d.features = -a.features
        for p in d.points:
            p.score = 0.4
        db.publish(
            "v",
            [],
            {"seconds": 1.2, "frames": 6, "probes": 6, "encoded": 0},
            [a, b, d, person, old],
        )
        url = "/api/objects?example_video=v&example_track=1"
        hits = c.get(url).json()
        assert [h["track"] for h in hits] == [2, 3] and hits[0]["ranker"] == "reid"
        assert c.get(url + "&kind=stable").json()[0]["track"] == 2
        assert len(c.get(url + "&min_confidence=.5").json()) == 1
        assert c.get("/api/objects/v/2").json()["joins"] == [0.4]
        assert c.get(url + "&label=person").json()[0]["ranker"] == "clip"
        assert len(c.get("/api/objects?example_video=v&example_track=5").json()) == 4
        db.remove("v")
        with db.connect() as conn:
            assert conn.execute("select count(*) from appearances").fetchone()[0] == 0


def test_calibration_uses_only_other_sequences():
    from bench.mobility import leave_one_out

    # Disjoint perfect thresholds in the two folds. In-sample fitting would score 1.
    data = [
        {m: [(True, positive, 0), (False, negative, 0)] for m in ("raw", "affine", "road")}
        for positive, negative in [(0.01, 0.03), (0.19, 0.3)]
    ]
    result = leave_one_out(data)
    assert result["road"]["tp_fp_tn_fn"] == [1, 1, 1, 1]
    assert result["road"]["balanced_accuracy"] == 0.5


def test_context_stops_at_unsupported_transitions_and_missing_observations():
    from shotweave.motion import context_windows, decisions

    points = series(n=18).points
    warps = {p.t: Warp(affine=np.eye(2, 3)) for p in points}
    warps[1.0] = Warp()
    windows = list(context_windows(points, warps))
    local, support = windows[5]
    assert local[0].t == support[0].t == 1
    assert support[-1].t == 3
    assert all(value is None for value in next(decisions(points, warps))[1].values())
    gap = points[:6] + points[10:]
    after = [(w, s) for w, s in context_windows(gap, warps) if w[0].t >= 2]
    assert all(s[0].t >= 2 for w, s in after) and len(after) == 3


def test_strict_veto_catches_a_reversal_hidden_by_longer_context():
    from shotweave.motion import decisions

    points = series(n=16).points
    for p in points[10:13]:
        p.box = (0.55, 0.4, 0.65, 0.7)
    warps = {p.t: Warp(affine=np.eye(2, 3)) for p in points}
    run, flags = list(decisions(points, warps))[5]
    assert (run[0].t, run[-1].t) == (1, 2)
    assert flags == {"stable": False, "wide": True, "strict": False}


def test_context_exports_only_the_decision_span():
    from shotweave.motion import motion_spans

    tr = series(n=16, dx=0.01)
    warps = {p.t: Warp(affine=np.array([[1, 0, 0.01], [0, 1, 0]])) for p in tr.points}
    spans = motion_spans(tr.points, warps)
    assert spans == {kind: [(0, 3)] for kind in ("stable", "wide", "strict")}
    tr.wide = ((1, 2),)
    tr.strict = ((1.4, 2.4),)
    assert [(e.kind, e.start, e.end) for e in events(tr, 2.2) if e.kind in ("strict", "wide")] == [
        ("wide", 1, 2),
        ("strict", 1.4, 2.2),
    ]
