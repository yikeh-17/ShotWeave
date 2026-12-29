"""Extract comparable CLIP and Re-ID features at exactly the same anchor times."""

import hashlib
import zipfile

import cv2
import numpy as np
from PIL import Image

from shotweave.model import Clip
from shotweave.reid import ReID
from shotweave.tracking import associate, encode_tracks

from .cache_motion import CACHE, ROOT, read


def fingerprint(tracks):
    features = [(tr.label, [(p.t, p.box) for p in tr.anchors()]) for tr in tracks]
    return hashlib.sha256(repr(features).encode()).hexdigest()


def path_for(seq):
    return CACHE / f"views-v2-{seq:04d}.npz"


class Recorder:
    """Capture the production encoder calls before time pooling."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.samples = {}

    def encode(self, label, image, p):
        result = self.encoder.encode(label, image, p)
        self.samples[id(p)] = result
        return result


def extract():
    model = Clip()
    reid = ReID()
    with zipfile.ZipFile(ROOT / "train.zip") as z:
        for seq in range(21):
            target = path_for(seq)
            frames, _ = read(seq)
            pred = associate(frames)
            key = fingerprint(pred)
            if target.exists():
                with np.load(target, allow_pickle=False) as old:
                    if old["anchors"].item() == key:
                        continue
            recorder = Recorder(reid)

            def images(times):
                for t in sorted(times):
                    path = f"training/image_02/{seq:04d}/{round(t * 10):06d}.png"
                    yield (
                        t,
                        Image.fromarray(
                            cv2.imdecode(
                                np.frombuffer(z.read(path), np.uint8), cv2.IMREAD_COLOR_RGB
                            )
                        ),
                    )

            clip, _ = encode_tracks(pred, images, model, encoder=recorder)
            ids = np.zeros_like(clip)
            colors = np.zeros((len(pred), 3, 768), np.float32)
            for i, tr in enumerate(pred):
                for j, p in enumerate(tr.anchors()):
                    vec, colors[i, j] = recorder.samples[id(p)]
                    ids[i, j, : len(vec)] = vec
            tmp = target.with_suffix(".partial.npz")
            np.savez(tmp, clip=clip, ids=ids, colors=colors, anchors=key)
            tmp.replace(target)
            print(seq, len(pred), flush=True)


if __name__ == "__main__":
    extract()
