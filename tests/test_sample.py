"""Verify the bundled example offline. Enable learned-model checks explicitly."""

import os

import pytest
from fastapi.testclient import TestClient

from bench.sample import SAMPLE
from shotweave.api import create_app


@pytest.mark.skipif(
    os.getenv("SHOTWEAVE_TEST_CLIP") != "1", reason="Requires verified local CLIP files"
)
def test_real_semantic_retrieval(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        response = client.post(
            "/api/videos?name=sample.mp4",
            headers={"content-type": "video/mp4", "x-shotweave": "1"},
            content=SAMPLE.read_bytes(),
        )
        assert response.status_code == 202
        assert client.get("/api/videos").json()[0]["shots"] == 5
        hits = client.get("/api/search", params={"q": "an orange and black butterfly"}).json()
        assert hits[0]["position"] == 0
        pair = client.get(
            "/api/search",
            params={"q": "burning logs in a fireplace", "then": "a white bird with a long neck"},
        ).json()[0]
        assert (pair["start"], pair["transition"], pair["end"]) == (3, 6, 9)
