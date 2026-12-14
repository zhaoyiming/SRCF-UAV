"""Compare projected local 3D box centers to the released 2D label centers."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation


def audit(root, labels, output):
    def read(name):
        return json.loads((root / "full" / f"{name}.json").read_bytes())

    def by_token(name):
        return {r["token"]: r for r in read(name)}

    samples, scenes, calib = map(by_token, ("sample", "scene", "calibrated_sensor"))
    cameras = {r["sample_token"]: r for r in read("sample_data")
               if r["is_key_frame"] and r["fileformat"] == "jpg"}
    groups = defaultdict(list)
    with zipfile.ZipFile(labels) as z:
        for a in read("sample_annotation"):
            token = a["sample_token"]
            cam, sample = cameras[token], samples[token]
            recording = scenes[sample["scene_token"]]["name"]
            setup = a["custom"]["coordinate_type"]
            label = z.read("labels/" + Path(cam["filename"]).stem + ".txt").split()
            values = None
            if label:
                _, x, y, _, _ = map(float, label)
                cs = calib[cam["calibrated_sensor_token"]]
                rot = Rotation.from_quat(np.roll(cs["rotation"], -1)).as_matrix()
                xyz = rot.T @ (np.array(a["translation"]) - cs["translation"])
                u, v, depth = np.asarray(cs["camera_intrinsic"]) @ xyz
                dt = abs(cam["timestamp"] - sample["timestamp"]) / 1000
                values = (depth, u, v, cam["width"] * x, cam["height"] * y, dt)
            for name in ("", recording):
                groups[setup, name].append(values)

    with output.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "recording", "coordinate_type", "keyframes",
                         "nonempty_2d_labels", "positive_depth_with_2d_label",
                         "median_center_error_px", "p90_center_error_px",
                         "median_projected_minus_label_u_px", "median_projected_minus_label_v_px",
                         "median_abs_camera_gt_dt_ms"])
        for (setup, name), rows in sorted(groups.items()):
            valid = np.asarray([r for r in rows if r is not None])
            z, u, v, x, y, _ = valid[valid[:, 0] > 0].T
            du, dv = u / z - x, v / z - y
            dist = np.hypot(du, dv)
            writer.writerow(["recording" if name else "configuration", name, setup,
                             len(rows), len(valid), len(z), round(float(np.median(dist)), 2),
                             round(float(np.percentile(dist, 90)), 2), round(float(np.median(du)), 2),
                             round(float(np.median(dv)), 2), round(float(np.median(valid[:, 5])), 3)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.root, args.labels, args.output)
