"""Independent motion proxy using KITTI rectified 3-D labels and inertial poses."""

import io
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

from shotweave.model import fetch

from .kitti_data import BASE, ROOT
from .mot import MAPPING, iou

FILES = {
    "oxts": "0b93e47a01d9479b7aeffcad50c0a08566f723119b6dfb7a11da3466acaf02de",
    "calib": "281b8824e82a0710685d0ab641d3f243cffb7af05aebfda550ecfa225742c463",
}


def poses(oxts):
    lat, lon = np.deg2rad(oxts[:, :2]).T
    radius = 6378137 * np.cos(lat[0])
    xyz = np.column_stack([radius * lon, radius * np.log(np.tan(np.pi / 4 + lat / 2)), oxts[:, 2]])
    return xyz - xyz[0], Rotation.from_euler("xyz", oxts[:, 3:6]).as_matrix()


def transform(calib):
    matrices = {}
    for line in calib.decode().splitlines():
        key, *values = line.split()
        a = np.asarray(values, float).reshape(3, -1)
        m = np.eye(4)
        m[:3, : a.shape[1]] = a
        matrices[key.rstrip(":")] = m
    return np.linalg.inv(matrices["R_rect"] @ matrices["Tr_velo_cam"] @ matrices["Tr_imu_velo"])


def world(seq, labels):
    def read(key):
        with zipfile.ZipFile(ROOT / f"{key}.zip") as z:
            return z.read(f"training/{key}/{seq:04d}.txt")

    imu = transform(read("calib"))
    pos, rot = poses(np.loadtxt(io.BytesIO(read("oxts"))))
    locations = {}
    for line in labels.decode().splitlines():
        row = line.split()
        i = int(row[0])
        if row[2] not in MAPPING or int(row[1]) < 0 or i % 2:
            continue
        if float(row[9]) - float(row[7]) < 25:
            continue
        p = imu @ np.array([*row[13:16], 1], float)
        if p[0] > 0:
            locations.setdefault((MAPPING[row[2]], int(row[1])), {})[i / 10] = (
                rot[i] @ p[:3] + pos[i]
            )[:2]
    return pos[:, :2], locations


def targets(seq, labels, gt, keys):
    pos, locations = world(seq, labels)
    refs = {}
    for tr, key in zip(gt, keys, strict=True):
        assert tr.label == key[0]
        for p in tr.points:
            refs.setdefault((tr.label, p.t), []).append((key, p))

    def classify(label, run):
        matches = []
        for p in run:
            overlap, k = max(
                ((iou(p, q), key) for key, q in refs.get((label, p.t), [])), default=(0, None)
            )
            matches.append(k if overlap >= 0.5 else None)
        k = matches[0]
        if k is None or matches[-1] != k or matches.count(k) < 4:
            return None
        a, b = run[0].t, run[-1].t
        coords = locations.get(k, {})
        if a not in coords or b not in coords:
            return None
        dist = np.linalg.norm(coords[b] - coords[a])
        if 0.5 < dist < 1:
            return None
        ego = np.linalg.norm(pos[round(b * 10)] - pos[round(a * 10)])
        return bool(dist <= 0.5), bool(ego >= 1)

    return classify


if __name__ == "__main__":
    for key, sha in FILES.items():
        fetch(BASE + key + ".zip", ROOT / (key + ".zip"), sha)
