"""Local, non-distributable inference cache for repeatable ablations."""

import itertools
import json
import zipfile

import cv2
import numpy as np

from shotweave.detector import YoloX
from shotweave.motion import background, correspondences

from .kitti_data import ROOT, verified

CACHE = ROOT / "motion-v1"


def build():
    if not verified(ROOT / "train.zip"):
        raise ValueError("Verify KITTI training frames first")
    CACHE.mkdir(exist_ok=True)
    detector = YoloX()
    cv2.setNumThreads(2)
    with zipfile.ZipFile(ROOT / "train.zip") as z:
        for seq in range(21):
            target = CACHE / f"{seq:04d}.npz"
            if target.exists():
                continue
            files = sorted(
                f
                for f in z.namelist()
                if f.startswith(f"training/image_02/{seq:04d}/") and f.endswith(".png")
            )
            last = None
            data = []
            pairs = []
            offsets = [0]
            for i in range(0, len(files), 2):
                rgb = cv2.imdecode(np.frombuffer(z.read(files[i]), np.uint8), cv2.IMREAD_COLOR_RGB)
                h, w = rgb.shape[:2]
                rows = [row for row in detector(rgb) if row[0] in (0, 2) and row[5] - row[3] >= 25]
                current = background(rgb, rows)
                flow = correspondences(last, current)
                pairs.append(flow)
                offsets.append(offsets[-1] + len(flow))
                data.append([i / 10, w, h, rows, False])
                last = current
            tmp = target.with_suffix(".partial.npz")
            np.savez(tmp, frames=json.dumps(data), flow=np.vstack(pairs), offsets=offsets)
            tmp.replace(target)
            print(seq, len(data), offsets[-1], flush=True)


def read(seq):
    with np.load(CACHE / f"{seq:04d}.npz", allow_pickle=False) as archive:
        data = json.loads(archive["frames"].item())
        flow = archive["flow"]
        offsets = archive["offsets"]
    return data, [flow[a:b] for a, b in itertools.pairwise(offsets)]


if __name__ == "__main__":
    build()
