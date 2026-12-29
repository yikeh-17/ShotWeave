"""Single-user loopback service. Upload raw MP4 bytes to avoid multipart spooling."""

from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated
from uuid import uuid4

import av
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .detector import PATH, YoloX
from .index import analyze, excerpt
from .model import HOME, Clip
from .object_api import router
from .search import rank
from .store import Store
from .tracking import track_video

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 512 * 1024 * 1024
Key = Annotated[str, PathParam(pattern="^[0-9a-f]{32}$")]


def create_app(root=HOME / "library", encoder=None, detector=None):
    slot = BoundedSemaphore(1)
    exports = BoundedSemaphore(1)

    @asynccontextmanager
    async def lifespan(app):
        app.state.db = Store(root)
        app.state.model = encoder or Clip()
        app.state.exports = exports
        app.state.detector = detector or (YoloX() if encoder is None and PATH.exists() else None)
        yield

    app = FastAPI(title="ShotWeave", lifespan=lifespan)
    app.include_router(router)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def local_only(request, call_next):
        if request.method in ("POST", "DELETE") and request.headers.get("X-ShotWeave") != "1":
            return Response(status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/videos")
    def library():
        return app.state.db.library()

    def process(key):
        db = app.state.db
        try:
            shots, meta = analyze(
                db.media(key), app.state.model, progress=lambda t: db.progress(key, t)
            )
            tracks = None
            if app.state.detector is not None:
                db.progress(key, meta["seconds"])
                tracks = track_video(db.media(key), app.state.detector, app.state.model)
            db.publish(key, shots, meta, tracks)
        except (ValueError, av.FFmpegError):
            db.fail(key, "Use a valid H.264 MP4 up to 4K and 30 minutes.")
        except Exception:  # noqa: BLE001 - avoid returning internal paths in job errors
            db.fail(key, "Indexing failed. Check storage and model installation.")
        finally:
            slot.release()

    @app.post("/api/videos", status_code=202)
    async def upload(
        request: Request, tasks: BackgroundTasks, name: str = Query(min_length=1, max_length=150)
    ):
        if request.headers.get("content-type") != "video/mp4":
            raise HTTPException(415, "Expected video/mp4")
        if not slot.acquire(blocking=False):
            raise HTTPException(409, "Wait for indexing to finish")
        key = uuid4().hex
        db = app.state.db
        path = db.media(key)
        queued = False
        try:
            size = 0
            with path.open("xb") as dest:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, "Maximum size is 512 MiB")
                    dest.write(chunk)
            if not size:
                raise HTTPException(400, "Empty upload")
            db.begin(key, Path(name).name[:150] or "Untitled")
            tasks.add_task(process, key)
            queued = True
            return {"id": key}
        finally:
            if not queued:
                slot.release()
                path.unlink(missing_ok=True)

    @app.delete("/api/videos/{key}")
    def remove(key: Key):
        if not app.state.db.remove(key):
            raise HTTPException(409, "Missing or still indexing")
        return {"removed": True}

    @app.get("/api/search")
    def search(
        q: str = Query("", max_length=400),
        then: str = Query("", max_length=400),
        video: str = "",
        start: float = Query(0, ge=0, le=1801),
        end: float = Query(1801, gt=0, le=1801),
        motion: float = Query(0, ge=0, le=1),
        limit: int = Query(24, ge=1, le=100),
    ):
        if end <= start or (then.strip() and not q.strip()):
            raise HTTPException(400, "Check time bounds and first phrase")
        rows = app.state.db.segments(video, start, end, motion)
        try:
            encode = app.state.model.text
            return rank(
                rows,
                encode(q) if q.strip() else None,
                encode(then) if then.strip() else None,
                limit,
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/videos/{key}/timeline")
    def timeline(key: Key):
        return app.state.db.timeline(key)

    @app.get("/api/videos/{key}/thumb/{position}")
    def preview(key: Key, position: int):
        data = app.state.db.preview(key, position)
        if not data:
            raise HTTPException(404)
        return Response(data, media_type="image/jpeg")

    @app.get("/api/videos/{key}/media")
    def media(key: Key):
        path = app.state.db.media(key)
        if not path.exists() or not app.state.db.preview(key, 0):
            raise HTTPException(404)
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/videos/{key}/clip/{position}")
    def export(key: Key, position: int, pair: bool = False):
        timeline = app.state.db.timeline(key)
        last = position + int(pair)
        if position < 0 or last >= len(timeline):
            raise HTTPException(404)
        if not exports.acquire(blocking=False):
            raise HTTPException(409, "Another export is running")
        try:
            data = excerpt(
                app.state.db.media(key), timeline[position]["start"], timeline[last]["end"]
            )
            return Response(
                data,
                media_type="video/mp4",
                headers={"Content-Disposition": f'attachment; filename="shot-{position}.mp4"'},
            )
        finally:
            exports.release()

    return app


app = create_app()
