"""Local body and vehicle appearance encoders from Open Model Zoo."""

from functools import lru_cache

import cv2
import numpy as np
import onnxruntime as ort

from .model import HOME, digest, fetch, normalized

BASE = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/"
BODY = "2023.0/models_bin/1/person-reidentification-retail-0288/FP32/person-reidentification-retail-0288."
WEIGHTS = {
    "vehicle.onnx": (
        "public/2022.1/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx",
        "4aaad3e5db648618b0df3d2ff21c61323985ff9e50194c3d2edd4fb87c92d91f",
    ),
    "person.xml": (
        BODY + "xml",
        "30f452b2ed2763f7bf429eea23f8f243ad0e7f3cdd7226db6888f1660efb3424",
    ),
    "person.bin": (
        BODY + "bin",
        "6496b8d51741703c9e9c7f6474cb96c60de1856d7b4fd77235e48cea146066a5",
    ),
}
ROOT = HOME / "models"
CLASSES = {"car", "truck", "bus", "person"}


class ReID:
    def __init__(self):
        from openvino import Core

        core = Core()
        for name, (_, sha) in WEIGHTS.items():
            if not (ROOT / name).is_file() or digest(ROOT / name) != sha:
                raise RuntimeError(
                    "Run python -m shotweave.reid to install the complete model pair"
                )
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 3
        self.vehicle = ort.InferenceSession(
            str(ROOT / "vehicle.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.person = core.compile_model(ROOT / "person.xml", "CPU", {"INFERENCE_NUM_THREADS": "2"})

    def encode(self, label, image, p):
        w, h = image.size
        xyxy = tuple(round(v * length) for v, length in zip(p.box, (w, h, w, h)))
        patch = np.asarray(image.crop(xyxy).convert("RGB"))
        person = label == "person"
        size = (128, 256) if person else (208, 208)
        resized = cv2.resize(patch, size)
        tensor = resized[:, :, ::-1] if person else resized
        data = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None], dtype=np.float32)
        result = self.person([data])[0] if person else self.vehicle.run(None, {"input": data})[0]
        vec = normalized(result.reshape(-1))
        # Square-root histogram gives a bounded color affinity for same-class ties.
        lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
        hist = cv2.calcHist([lab], [0, 1, 2], None, [12, 8, 8], [0, 256, 0, 256, 0, 256])
        return vec, normalized(np.sqrt(hist.ravel()))


@lru_cache(maxsize=1)
def installed():
    if not any((ROOT / k).exists() for k in WEIGHTS):
        return None
    return ReID()


def fuse(clip, ids, colors):
    """Equal cosine weights. Keep class-specific representations isolated by label."""
    return normalized(np.concatenate([normalized(part) for part in (clip, ids, colors)], axis=-1))


if __name__ == "__main__":
    for name, (key, sha) in WEIGHTS.items():
        fetch(BASE + key, ROOT / name, sha)
    print("Verified vehicle and person Re-ID weights.")
