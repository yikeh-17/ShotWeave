"""YOLOX-Tiny ONNX decoding and class-aware suppression."""

import cv2
import numpy as np
import onnxruntime as ort

from .model import HOME, digest, fetch

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
SHA = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
PATH = HOME / "models" / "yolox_tiny.onnx"
LABELS = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush"
).split()


class YoloX:
    def __init__(self):
        if not PATH.is_file() or digest(PATH) != SHA:
            raise RuntimeError("Run python -m shotweave.detector to install verified YOLOX weights")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(PATH), options, providers=["CPUExecutionProvider"])
        grids = []
        for stride in (8, 16, 32):
            side = 416 // stride
            y, x = np.indices((side, side))
            grids.append(np.stack([x, y, np.full_like(x, stride)], axis=-1).reshape(-1, 3))
        self.grid = np.vstack(grids).astype(np.float32)

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        scale = min(416 / w, 416 / h)
        resized = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))))
        padded = np.full((416, 416, 3), 114, dtype=np.float32)
        padded[: resized.shape[0], : resized.shape[1]] = resized[:, :, ::-1]
        pred = self.session.run(None, {"images": padded.transpose(2, 0, 1)[None]})[0][0]
        classes = pred[:, 5:].argmax(1)
        scores = pred[:, 4] * pred[:, 5:].max(1)
        mask = scores >= 0.1
        data = pred[mask]
        grid = self.grid[mask]
        stride = grid[:, 2:3] / scale
        center = (data[:, :2] + grid[:, :2]) * stride
        half = np.exp(data[:, 2:4]) * stride * 0.5
        xyxy = np.column_stack((center - half, center + half))
        xyxy = np.clip(xyxy, 0, [w, h, w, h])
        result = []
        for label in np.unique(classes[mask]):
            subset = classes[mask] == label
            boxes = xyxy[subset]
            conf = scores[mask][subset]
            rects = boxes.copy()
            rects[:, 2:] -= rects[:, :2]
            for i in cv2.dnn.NMSBoxes(rects.tolist(), conf.tolist(), 0.099, 0.45):
                if min(rects[i, 2:]) >= 3:
                    result.append([int(label), float(conf[i]), *boxes[i].tolist()])
        return sorted(result, key=lambda row: -row[1])[:100]


if __name__ == "__main__":
    fetch(URL, PATH, SHA)
    print("Verified YOLOX-Tiny.")
