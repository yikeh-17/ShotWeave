from dataclasses import replace

import numpy as np
import pytest

from bench.evaluate import labels, overlap, pair_match
from shotweave.search import Segment, rank

a, b = np.eye(2, dtype=np.float32)
first = Segment("one", "video", 0, 0, 1, 0, a)
second = Segment("one", "video", 1, 1, 2, 0, b)
third = Segment("one", "video", 2, 2, 3, 0, a)


def test_direction_and_evidence():
    rows = [first, second, third]
    assert rank(rows, a, b)[0]["start"] == 0
    reverse = rank(rows, b, a)[0]
    assert reverse["position"] == 1
    assert reverse["transition"] == 2
    assert reverse["evidence"] == [1.0, 1.0]
    assert rank(rows, b, a, unordered=True)[0]["position"] == 0
    assert rank(rows, b, limit=1)[0]["score"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "candidate",
    [replace(second, video="two"), replace(second, position=3), replace(second, start=1.2)],
)
def test_never_join_across_missing_shots_or_videos(candidate):
    assert rank([first, candidate], a, b) == []


def test_metrics_need_both_halves():
    single, pairs = labels()
    assert len(single) == 10 and len(pairs) == 27
    hit = {"video": "v", "start": 0, "end": 8, "transition": 1}
    assert overlap(hit, ("v", 0, 8)) == 1
    assert overlap(hit, ("other", 0, 8)) == 0
    assert not pair_match(hit, [("v", 0, 4, 8)])
    assert pair_match(hit, [("v", 0, 1, 8)])
