"""Streaming visual probes and bounded batches of semantic keyframes."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import av
import numpy as np

from .model import normalized


@dataclass
class Shot:
    start: float
    end: float
    vector: np.ndarray
    motion: float
    samples: int
    preview: bytes


def open_video(path: Path):
    # Restrict the demuxer and disable external MOV data references.
    return av.open(
        str(path), format="mov", options={"enable_drefs": "0", "protocol_whitelist": "file"}
    )


def signature(frame):
    rgb = frame.reformat(width=48, height=27, format="rgb24").to_ndarray().astype(np.float32)
    r, g, b = (rgb.astype(np.int32) // 32).transpose(2, 0, 1)
    hist = np.bincount((r * 64 + g * 8 + b).ravel(), minlength=512) / r.size
    return rgb, hist


def difference(current, previous):
    return float(np.abs(current - previous).mean() / 255)


def analyze(path, model, mode="sparse", progress=None):
    """Use presentation time relative to the first displayed video frame."""
    if mode not in {"dense", "uniform", "adaptive", "sparse"}:
        raise ValueError("Unknown sampling mode")
    shots = []
    pending = []
    embeddings = []
    changes = []
    last = last_hist = anchor = None
    origin = None
    start = due = 0.0
    encoded = -100.0
    preview = b""
    probes = frames = 0

    def flush():
        if pending:
            embeddings.extend(model.images(pending))
            pending.clear()

    def close(end):
        flush()
        shots.append(
            Shot(
                start,
                end,
                normalized(np.mean(embeddings, axis=0)),
                float(np.mean(changes)) if changes else 0.0,
                len(embeddings),
                preview,
            )
        )
        embeddings.clear()
        changes.clear()

    with open_video(path) as movie:
        if not movie.streams.video:
            raise ValueError("Missing video stream")
        stream = movie.streams.video[0]
        if stream.codec_context.name != "h264" or stream.width * stream.height > 4096 * 2160:
            raise ValueError("Use H.264 MP4 up to 4K")
        step = 1 / float(stream.average_rate or 25)
        end = 0.0
        for frame in movie.decode(stream):
            if frame.time is None:
                raise ValueError("Missing frame timestamp")
            if origin is None:
                origin = frame.time
            t = frame.time - origin
            frames += 1
            if t > 1800 or frames > 216000 or t < 0:
                raise ValueError("Use clips under 30 minutes and 216000 frames")
            end = t + (float(frame.duration * frame.time_base) if frame.duration else step)
            if t + 1e-6 < due:
                continue
            due = (int((t + 1e-6) * 4) + 1) / 4
            probes += 1
            if progress and probes % 8 == 0:
                progress(t)
            rgb, hist = signature(frame)
            cut = False
            if last is not None:
                delta = difference(rgb, last)
                drift = 0.5 * np.abs(hist - last_hist).sum()
                if mode == "uniform":
                    cut = t - start >= 2 - 1e-6
                else:
                    cut = (delta > 0.13 and drift > 0.53) or t - start >= 8 - 1e-6
                if cut:
                    close(t)
                    start = t
                else:
                    changes.append(delta)
            first = last is None or cut
            if (
                first
                or mode in {"dense", "uniform"}
                or t - encoded >= 2 - 1e-6
                or (mode == "adaptive" and difference(rgb, anchor) > 0.09)
            ):
                img = frame.to_image()
                if first:
                    buf = BytesIO()
                    thumbnail = img.copy()
                    thumbnail.thumbnail((480, 320))
                    thumbnail.save(buf, format="JPEG", quality=82)
                    preview = buf.getvalue()
                pending.append(img)
                encoded = t
                anchor = rgb
                if len(pending) == 8:
                    flush()
            last, last_hist = rgb, hist
        if last is None:
            raise ValueError("No decodable frames")
        close(end)
    return shots, {
        "frames": frames,
        "probes": probes,
        "encoded": sum(s.samples for s in shots),
        "seconds": end,
    }


def excerpt(path, start, end):
    """Decode from the preceding sync sample. Return a silent, time-rebased MP4."""
    output = BytesIO()
    with open_video(path) as source, av.open(output, "w", format="mp4") as dest:
        stream = source.streams.video[0]
        base = next(source.decode(stream)).pts
        source.seek(base + int(start / stream.time_base), stream=stream)
        out = dest.add_stream("libx264", rate=stream.average_rate or 25)
        out.width = stream.width // 2 * 2
        out.height = stream.height // 2 * 2
        out.pix_fmt = "yuv420p"
        out.time_base = stream.time_base
        out.codec_context.time_base = stream.time_base
        out.options = {"preset": "veryfast", "crf": "22"}
        first = None
        for frame in source.decode(stream):
            t = float((frame.pts - base) * stream.time_base)
            if t + 1e-6 < start:
                continue
            if t >= end - 1e-6:
                break
            if first is None:
                first = frame.pts
            frame.pts -= first
            frame.pict_type = 0
            dest.mux(out.encode(frame))
        if first is None:
            raise ValueError("No frames in selection")
        dest.mux(out.encode())
    return output.getvalue()
