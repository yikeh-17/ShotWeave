from fractions import Fraction
from io import BytesIO

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from shotweave.api import create_app
from shotweave.index import analyze
from shotweave.model import normalized
from shotweave.store import Store


class ColorEncoder:
    def images(self, images):
        return normalized(np.array([img.getpixel((0, 0)) for img in images], dtype=np.float32))

    def text(self, query):
        return np.array([1, 0, 0] if query == "red" else [0, 0, 1], dtype=np.float32)


def make_movie(path, timestamps):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=12)
        stream.width, stream.height = 96, 64
        stream.pix_fmt = "yuv420p"
        for t in timestamps:
            img = Image.new("RGB", (96, 64), "red" if t < 12 else "blue")
            frame = av.VideoFrame.from_image(img)
            frame.pts = t
            frame.time_base = Fraction(1, 12)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


@pytest.fixture
def movie(tmp_path):
    path = tmp_path / "sample.mp4"
    make_movie(path, range(48))
    return path


def test_pts_not_frame_count(tmp_path):
    path = tmp_path / "vfr.mp4"
    make_movie(path, [0, 3, 6, 9, 12, 13, 14, 15, 18])
    shots, _ = analyze(path, ColorEncoder())
    assert shots[1].start == pytest.approx(1.0)


def test_sampling_and_forced_cut(movie):
    shots, meta = analyze(movie, ColorEncoder())
    assert [s.samples for s in shots] == [1, 2]
    assert meta == {"seconds": 4, "frames": 48, "encoded": 3, "probes": 16}
    assert analyze(movie, ColorEncoder(), "dense")[1]["encoded"] == 16
    assert analyze(movie, ColorEncoder(), "uniform")[0][0].end == 2
    make_movie(movie, range(126))
    assert [s.start for s in analyze(movie, ColorEncoder())[0]] == [0, 1, 9]


headers = {"content-type": "video/mp4", "x-shotweave": "1"}


def test_upload_search_play_clip_delete(tmp_path, movie):
    with TestClient(create_app(tmp_path / "db", ColorEncoder())) as c:
        assert c.get("/").status_code == 200
        resp = c.post("/api/videos?name=../sample.mp4", headers=headers, content=movie.read_bytes())
        assert resp.status_code == 202
        key = resp.json()["id"]
        path = "/api/videos/" + key
        assert c.get("/api/videos").json()[0]["state"] == "ready"
        match = c.get("/api/search?q=red&then=blue").json()[0]
        assert match["name"] == "sample.mp4" and match["end"] == 4
        assert c.get("/api/search?start=1&q=red&then=blue").json() == []
        assert c.get("/api/search?video=other").json() == []
        assert c.get("/api/search?motion=1").json() == []
        assert c.get("/api/search?end=1").json()[0]["position"] == 0
        assert c.get(path + "/thumb/0").content.startswith(b"\xff\xd8")
        assert c.get(path + "/media", headers={"range": "bytes=0-15"}).status_code == 206
        assert len(c.get(path + "/timeline").json()) == 2
        response = c.get(path + "/clip/1")
        with av.open(BytesIO(response.content)) as out:
            frames = list(out.decode(video=0))
            assert len(frames) == 36 and frames[0].time == 0
            assert frames[0].to_image().getpixel((0, 0))[2] > 240
        assert c.delete(path, headers=headers).status_code == 200
        assert not (tmp_path / "db" / (key + ".mp4")).exists()
        assert c.get(path + "/media").status_code == 404
        assert c.get("/api/search").json() == []


def test_invalid_media_and_requests(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path, ColorEncoder())) as c:
        assert c.post("/api/videos?name=x").status_code == 403
        assert c.get("/api/search?then=x").status_code == 400
        assert c.get("/api/search?end=1&start=2").status_code == 400
        assert c.get("/api/videos/no/media").status_code == 422
        assert c.post("/api/videos?name=x", headers=headers, content=b"bad").status_code == 202
        assert c.get("/api/videos").json()[0]["state"] == "failed"
        monkeypatch.setattr("shotweave.api.MAX_BYTES", 1)
        assert (
            c.post("/api/videos?name=y", headers=headers, content=b"too large").status_code == 413
        )
        assert c.post("/api/videos?name=z", headers=headers, content=b"").status_code == 400
        assert not list(tmp_path.glob("*.mp4"))


def test_interrupted_index_never_visible(tmp_path, movie):
    store = Store(tmp_path)
    store.begin("id", "demo")
    shots, _ = analyze(movie, ColorEncoder())
    with pytest.raises(KeyError):
        store.publish("id", shots, {})
    assert not store.timeline("id")
    assert Store(tmp_path).library()[0]["state"] == "failed"
