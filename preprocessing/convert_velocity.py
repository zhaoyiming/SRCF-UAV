"""Build velocity-v2 tables and R50 indexes from the archived SRCF-UAV ZIP."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import zipfile

import numpy as np


# Pin the complete ZIP before unpickling. This also rejects repeat conversion.
V1_SHA256 = "33a75140f3c277cefb81f32acf7a83d35bbc4eb55d43fa5d08b187af71307cee"
MPH_TO_MPS = 0.44704
# Rounded local WGS84 / UTM 49N differential, specific to these recordings.
ANGLE = math.radians(0.965)
SCALE = 1.0004


def grid_velocity(raw):
    """Approximate grid east, grid north, up in m/s from DJI N/E/D in mph."""
    north, east, down = (x * MPH_TO_MPS for x in raw)
    c, s = math.cos(ANGLE), math.sin(ANGLE)
    return [SCALE * (c * east - s * north),
            SCALE * (s * east + c * north), -down]


def write_json(path, obj):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def convert(source, dest):
    if hashlib.sha256(source.read_bytes()).hexdigest() != V1_SHA256:
        raise ValueError("Expected the original ed58f4f R50 annotation ZIP")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "full").mkdir()
    with zipfile.ZipFile(source) as z:
        for name in z.namelist():
            if name.startswith("full/") or name.endswith(".tsv") or name in (
                    "srcf_uav_trainval.json", "LICENSE"):
                if name not in ("FILES.tsv", "full/nuscense_scene.json",
                                "full/sample_annotation.json"):
                    (dest / name).write_bytes(z.read(name))

        table = "full/sample_annotation.json"
        merged = "full/nuscense_scene.json"
        rows = json.loads(z.read(table))
        scene = json.loads(z.read(merged))
        if rows != scene["sample_annotation"]:
            raise ValueError("Conflicting annotation tables")
        before = {a["sample_token"]: a["velocity"] for a in rows}
        after = {}
        for a in rows:
            a["velocity"] = grid_velocity(a["velocity"])
            after[a["sample_token"]] = a["velocity"]
        scene["sample_annotation"] = rows
        write_json(dest / table, rows)
        write_json(dest / merged, scene)
        del scene
        preview = json.loads(z.read("annotation-preview.json"))
        for example in preview:
            a = example["annotation"]
            a["velocity"] = after[a["sample_token"]]
        write_json(dest / "annotation-preview.json", preview)

        split = json.loads(z.read("srcf_uav_trainval.json"))
        for part in ("train", "val"):
            name = f"nuscenes_infos_{part}_mingfusion_sweep.pkl"
            data = pickle.loads(z.read(name))
            if [r["token"] for r in data["infos"]] != split[part]:
                raise ValueError(f"Unexpected {part} token order")
            for record in data["infos"]:
                token = record["token"]
                velocity = record["gt_velocity"]
                expected = np.asarray([before[token][:2]], dtype=np.float32)
                if not np.array_equal(velocity, expected):
                    raise ValueError(f"Unexpected legacy target for {token}")
                record["gt_velocity"] = np.asarray([after[token][:2]], dtype=np.float32)
            data["metadata"]["velocity_convention"] = "utm_grid_xy_mps_v2"
            with (dest / name).open("wb") as f:
                pickle.dump(data, f, protocol=4)
            print(part, len(data["infos"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original R50 annotation ZIP")
    parser.add_argument("dest", type=Path, help="New data root to create")
    args = parser.parse_args()
    convert(args.source, args.dest)
