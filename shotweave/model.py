"""Pinned, local-only CLIP inference. Network access is explicit."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import httpx
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from tokenizers import Tokenizer

ort.disable_telemetry_events()
HOME = Path(os.environ.get("SHOTWEAVE_HOME", Path.home() / ".shotweave"))
REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
FILES = {
    "onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path, sha):
    for attempt in range(4):
        try:
            return _fetch(url, path, sha)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise
        except httpx.TransportError:
            if attempt == 3:
                raise
        sleep(5 * 2**attempt)


def _fetch(url, path, sha):
    if path.exists() and digest(path) == sha:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            with httpx.stream(
                "GET",
                url,
                follow_redirects=True,
                timeout=90,
                headers={"User-Agent": "ShotWeave/0.1 (video retrieval benchmark)"},
            ) as response:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    tmp.write(chunk)
            tmp.close()
            if digest(Path(tmp.name)) != sha:
                raise ValueError(f"Checksum mismatch for {path.name}")
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def weights(download=False):
    root = HOME / "models"
    for key, sha in FILES.items():
        path = root / Path(key).name
        if download:
            fetch(
                f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{REVISION}/{key}",
                path,
                sha,
            )
        if not path.exists() or digest(path) != sha:
            raise RuntimeError("Run python -m shotweave.model to install verified weights")
    return root


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


class Clip:
    def __init__(self):
        root = weights()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4

        def load(kind):
            return ort.InferenceSession(
                str(root / f"{kind}_model_quantized.onnx"),
                options,
                providers=["CPUExecutionProvider"],
            )

        self.visual = load("vision")
        self.language = load("text")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

    def text(self, query):
        ids = self.tokenizer.encode(query.strip()).ids
        if len(ids) > 77 or len(ids) <= 2:
            raise ValueError("Enter 1 to 75 CLIP tokens per phrase")
        return normalized(
            self.language.run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0]
        )[0]

    def images(self, images):
        cropped = [
            np.asarray(ImageOps.fit(img, (224, 224), method=Image.Resampling.BICUBIC))
            for img in images
        ]
        x = np.stack(cropped).astype(np.float32) / 255
        x -= np.float32([0.48145466, 0.4578275, 0.40821073])
        x /= np.float32([0.26862954, 0.26130258, 0.27577711])
        return normalized(self.visual.run(None, {"pixel_values": x.transpose(0, 3, 1, 2)})[0])


if __name__ == "__main__":
    weights(download=True)
    print("Verified CLIP files.")
