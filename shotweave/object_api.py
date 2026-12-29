"""Object search and evidence endpoints."""

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from . import objects
from .behavior import KINDS
from .detector import LABELS
from .index import excerpt

router = APIRouter(prefix="/api")


@router.get("/objects")
def search_objects(
    request: Request,
    q: str = Query("", max_length=400),
    video: str = "",
    example_video: str = "",
    example_track: int = Query(0, ge=0),
    label: str = "",
    kind: str = "visible",
    start: float = Query(0, ge=0, le=1801),
    end: float = Query(1801, gt=0, le=1801),
    seconds: float = Query(0, ge=0, le=1801),
    min_confidence: float = Query(0, ge=0, le=1),
    limit: int = Query(24, ge=1, le=100),
):
    if kind not in KINDS or (label and label not in LABELS) or start >= end:
        raise HTTPException(400, "Invalid class, behavior or time bounds")
    try:
        vector = request.app.state.model.text(q) if q.strip() else None
    except ValueError as ex:
        raise HTTPException(400, str(ex)) from ex
    appearance = False
    if example_video or example_track:
        if q.strip() or not example_video or not example_track:
            raise HTTPException(400, "Choose one text or example query")
        with request.app.state.db.connect() as db:
            row = db.execute(
                "SELECT vector,label,features FROM tracks LEFT JOIN appearances USING(video,track) WHERE video=? AND track=?",
                (example_video, example_track),
            ).fetchone()
            if not row:
                raise HTTPException(404, "Reference track missing")
            appearance = row[2] is not None and (not label or label == row[1])
            if appearance:
                label = row[1]
            vector = np.frombuffer(row[2] if appearance else row[0], dtype="<f4")
    return objects.find(
        request.app.state.db,
        vector,
        video,
        label,
        kind,
        start,
        end,
        seconds,
        limit,
        (example_video, example_track) if example_video else None,
        appearance=appearance,
        min_confidence=min_confidence,
    )


@router.get("/categories")
def categories(request: Request):
    with request.app.state.db.connect() as db:
        return {
            "enabled": request.app.state.detector is not None,
            "labels": [
                r[0] for r in db.execute("SELECT DISTINCT label FROM tracks ORDER BY label")
            ],
        }


@router.get("/objects/{key}/{track}")
def track_detail(request: Request, key: str, track: int):
    info = objects.detail(request.app.state.db, key, track)
    if info is None:
        raise HTTPException(404)
    return info


@router.get("/objects/{key}/{track}/thumb")
def track_thumb(request: Request, key: str, track: int):
    with request.app.state.db.connect() as db:
        data = db.execute(
            "SELECT preview FROM tracks WHERE video=? AND track=?", (key, track)
        ).fetchone()
    if not data:
        raise HTTPException(404)
    return Response(data[0], media_type="image/jpeg")


@router.get("/objects/{key}/{track}/clip/{ordinal}")
def track_clip(request: Request, key: str, track: int, ordinal: int):
    store = request.app.state.db
    with store.connect() as db:
        interval = db.execute(
            "SELECT start,end FROM events WHERE video=? AND track=? AND ordinal=?",
            (key, track, ordinal),
        ).fetchone()
    if not interval:
        raise HTTPException(404)
    if interval[1] - interval[0] > 30:
        raise HTTPException(413, "Export supports at most 30 seconds")
    lock = request.app.state.exports
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "Another export is running")
    try:
        data = excerpt(store.media(key), *interval)
        return Response(
            data,
            media_type="video/mp4",
            headers={"Content-Disposition": f'attachment; filename="track-{track}-{ordinal}.mp4"'},
        )
    finally:
        lock.release()
