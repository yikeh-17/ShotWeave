"""Fetch only the training prefix and the directory of the official KITTI ZIP."""

import hashlib
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import httpx

ROOT = Path(os.environ.get("SHOTWEAVE_HOME", Path.home() / ".shotweave")) / "kitti"
BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_"
SIZE = 15813146295
TRAIN = 6523215620
BLOCK = 64 * 1024**2
LABEL_SHA = "6ad1fa0125e3cddcbe4d182e41cd12a854a11b0c733b26c706595f6db5c254e0"
TAIL_SHA = "de0754ce2aad937256236b9498353ffb95b5b55c5a3165aa33d751627acd079d"
TRAIN_SHA = "bf2cfb07502536d89b8a1c6ff6f93aaae8c423781b4df81bb76b4f8fbe93c45f"


def checksum(path, n=None):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while n is None or n > 0:
            b = f.read(min(n or BLOCK, 4 * 1024**2))
            if not b:
                break
            sha.update(b)
            if n is not None:
                n -= len(b)
    return sha.hexdigest()


def verified(path):
    if not path.exists() or path.stat().st_size != SIZE:
        return False
    with path.open("rb") as source:
        source.seek(-4194304, 2)
        if hashlib.sha256(source.read()).hexdigest() != TAIL_SHA:
            return False
    return checksum(path, TRAIN) == TRAIN_SHA


def part(start):
    end = min(start + BLOCK, TRAIN) - 1
    path = ROOT / f"part-{start}"
    if path.exists() and path.stat().st_size == end - start + 1:
        return
    for attempt in range(4):
        try:
            with httpx.stream(
                "GET", BASE + "image_2.zip", headers={"Range": f"bytes={start}-{end}"}, timeout=90
            ) as r:
                r.raise_for_status()
                if r.headers.get("content-range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("Unexpected byte range")
                with path.open("wb") as out:
                    for chunk in r.iter_bytes():
                        out.write(chunk)
            if path.stat().st_size != end - start + 1:
                raise ValueError("Short download")
            print(f"Downloaded block {start // BLOCK + 1}", flush=True)
            return
        except httpx.HTTPError:
            if attempt == 3:
                raise
            sleep(2**attempt)


def download():
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, key, headers, sha in [
        ("labels.zip", "label_2", {}, LABEL_SHA),
        ("tail.bin", "image_2", {"Range": "bytes=-4194304"}, TAIL_SHA),
    ]:
        p = ROOT / name
        if not p.exists() or checksum(p) != sha:
            res = httpx.get(BASE + key + ".zip", headers=headers, timeout=90)
            res.raise_for_status()
            if hashlib.sha256(res.content).hexdigest() != sha:
                raise ValueError("Source changed")
            p.write_bytes(res.content)
    target = ROOT / "train.zip"
    if verified(target):
        return
    starts = range(0, TRAIN, BLOCK)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(part, starts))
    with target.open("wb") as out:
        tail = (ROOT / "tail.bin").read_bytes()
        out.seek(SIZE - len(tail))
        out.write(tail)
        out.seek(0)
        for start in starts:
            out.write((ROOT / f"part-{start}").read_bytes())
    sha = checksum(target, TRAIN)
    print("Training prefix SHA256", sha, flush=True)
    if TRAIN_SHA and sha != TRAIN_SHA:
        raise ValueError("Training prefix checksum mismatch")
    with zipfile.ZipFile(target) as z:
        if (
            len([x for x in z.namelist() if x.startswith("training/") and x.endswith(".png")])
            != 8008
        ):
            raise ValueError("Unexpected frame count")
    for start in starts:
        (ROOT / f"part-{start}").unlink()


if __name__ == "__main__":
    download()
