"""Rebuild SRCF-UAV R50 indexes from velocity-v2 tables, labels and radar BINs.

Adapted from the October 2025 camera converter, split_trainval.py,
gen_sweep_info_ming.py and readpcd.py. Assumes identity ego poses.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import random
import zipfile

import numpy as np
from nuscenes import NuScenes
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion


def calibration(nu, row):
    return nu.get("calibrated_sensor", row["calibrated_sensor_token"])


def camera(nu, row, key=False):
    cs = calibration(nu, row)
    rot = Quaternion(cs["rotation"]).rotation_matrix
    trans = np.asarray(cs["translation"])
    cam = dict(data_path="data/nuscenes/" + row["filename"],
               sensor2global_rotation=rot.T, sensor2global_translation=trans,
               cam_intrinsic=np.asarray(cs["camera_intrinsic"]), timestamp=row["timestamp"])
    if key:
        cam.update(type="CAM_FRONT", sensor2lidar_rotation=rot.astype(np.float32),
                   sensor2lidar_translation=trans.astype(np.float32))
    return {"CAM_FRONT": cam}


def radar(nu, sample, min_distance):
    row = nu.get("sample_data", sample["data"]["RADAR_FRONT"])
    ref = calibration(nu, row)
    t0 = 1e-6 * row["timestamp"]
    local = transform_matrix(ref["translation"], Quaternion(ref["rotation"]))
    inverse = transform_matrix(ref["translation"], Quaternion(ref["rotation"]), inverse=True)
    paths, rotations, translations, gaps, points = [], [], [], [], []
    for _ in range(5):
        cs = calibration(nu, row)
        path = Path(nu.dataroot) / row["filename"]
        if path.stat().st_size % 32:
            raise ValueError(f"Truncated record in {path}")
        raw = np.fromfile(path, dtype="<f4").reshape(-1, 8).astype(float)
        # The archived remove_close uses a square in radar XY.
        raw = raw[~(np.abs(raw[:, :2]) < min_distance).all(axis=1)]
        to_ref = inverse @ transform_matrix(cs["translation"], Quaternion(cs["rotation"]))
        xyz = to_ref @ np.vstack([raw[:, :3].T, np.ones(len(raw))])
        points.append(np.vstack([xyz[:3], raw[:, 4], np.zeros(len(raw)), raw[:, 5]]))
        paths.append("data/nuscenes/" + row["filename"])
        rotations.append(cs["rotation"])
        translations.append(cs["translation"])
        gaps.append(t0 - 1e-6 * row["timestamp"])
        if not row["prev"]:
            break
        row = nu.get("sample_data", row["prev"])

    cloud = np.hstack(points)
    ones = np.ones(cloud.shape[1])
    cloud[:3] = (local @ np.vstack([cloud[:3], ones]))[:3]
    # Legacy feature convention: rotate [0, scalar, 0], then keep XY.
    cloud[4:6] = (local[:3, :3] @ np.vstack([cloud[4:6], np.zeros_like(ones)]))[:2]
    meta = dict(radar_sweeps_path=paths, radar_sweeps_r2l_rot=rotations,
                radar_sweeps_r2l_trans=translations, radar_sweeps_time_gap=gaps)
    return cloud.T, meta


def candidates(nu):
    tokens = []
    for sample in nu.sample:
        a = nu.get("sample_annotation", sample["anns"][0])
        pts, _ = radar(nu, sample, 1.0)
        if (np.abs(pts[:, :2] - a["translation"][:2]) <= 0.7).all(axis=1).any():
            tokens.append(sample["token"])
    random.Random(123).shuffle(tokens)
    cut = int(len(tokens) * 0.8)
    return {"train": tokens[:cut], "val": tokens[cut:]}


def make_info(nu, token, labels, rng):
    sample = nu.get("sample", token)
    row = nu.get("sample_data", sample["data"]["CAM_FRONT"])
    cam = camera(nu, row, key=True)
    name = Path(row["filename"]).stem
    sweeps = []
    if sample["prev"]:
        for _ in range(5):
            if row["prev"]:
                row = nu.get("sample_data", row["prev"])
            sweeps.append(camera(nu, row))

    pts, meta = radar(nu, sample, 0.05)
    n = len(pts)
    if not n:
        return None
    # Sample before the 2D check. The RNG advances even for empty labels.
    if n >= 64:
        idx = rng.permutation(n)[:64]
    else:
        idx = rng.permutation(np.r_[np.arange(n), rng.randint(n, size=64-n)])
    if not labels.read(f"labels/{name}.txt").strip():
        return None
    moving = np.linalg.norm(pts[:, 4:6], axis=1) > 1e-6
    valid = moving & (pts[:, 2] >= -5) & (pts[:, 2] <= 10)
    meta.update(radar_ms_pts=pts[idx].astype(np.float32),
                valid_height=pts[valid][:, [0, 1, 2, 4, 5]])
    a = nu.get("sample_annotation", sample["anns"][0])
    yaw = np.array([Quaternion(a["rotation"]).yaw_pitch_roll[0]], dtype=np.float32)
    box = np.r_[np.asarray(a["translation"] + a["size"], np.float32), -yaw - np.pi / 2]
    rot = np.array([1, 0, 0, 0], dtype=np.float32)
    trans = np.zeros(3, dtype=np.float32)
    return dict(
        lidar_path="", token=token, timestamp=sample["timestamp"], cams=cam, sweeps=sweeps,
        lidar2ego_translation=trans, lidar2ego_rotation=rot,
        ego2global_translation=trans.copy(), ego2global_rotation=rot.copy(),
        gt_boxes=box[None], gt_velocity=np.array([a["velocity"][:2]], np.float32),
        gt_names=np.array(["uav.drone"]), valid_flag=np.array([True]),
        # Legacy nonzero placeholders for the dataset reader.
        num_lidar_pts=np.array([5], np.int32), num_radar_pts=np.array([5], np.int32),
        radar_sweeps=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted velocity-v2 root with radar files")
    parser.add_argument("labels", type=Path, help="SRCF-UAV-2D-labels.zip")
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--check-candidates", action="store_true")
    args = parser.parse_args()
    expected_sha = "b25a35738b8e7182c20541ad29308d4347b506e90bd0b98eaad1737ee40869d8"
    table = args.root / "full" / "sample_annotation.json"
    if hashlib.sha256(table.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("Expected the velocity-v2 annotation table. Check the data root.")
    nu = NuScenes(version="full", dataroot=str(args.root), verbose=False)
    if any(p["translation"] != [0, 0, 0] or p["rotation"] != [1, 0, 0, 0]
           for p in nu.ego_pose):
        raise ValueError("Expected the fixed SRCF-UAV sensor platform")
    split = json.loads((args.root / "candidates.json").read_bytes())
    if args.check_candidates and candidates(nu) != split:
        raise ValueError("Radar selection differs from the release")
    expected = json.loads((args.root / "srcf_uav_trainval.json").read_bytes())
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.RandomState(42)
    with zipfile.ZipFile(args.labels) as labels:
        for part in ("train", "val"):
            infos = [make_info(nu, t, labels, rng) for t in split[part]]
            infos = [i for i in infos if i is not None]
            if [i["token"] for i in infos] != expected[part]:
                raise ValueError(f"Unexpected {part} split")
            data = dict(infos=infos, metadata=dict(version="full", velocity_convention="utm_grid_xy_mps_v2"))
            with (args.out / f"nuscenes_infos_{part}_mingfusion_sweep.pkl").open("wb") as f:
                pickle.dump(data, f, protocol=4)
            print(part, len(infos))


if __name__ == "__main__":
    main()
