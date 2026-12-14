"""Rebuild SRCF-UAV nuScenes tables from the public velocity-v2 frame pairings.

Adapted from conver_nuscenes_scene.py and split_trainval.py. The public input
retains assigned UUIDs and frame order so references stay valid across releases.
"""
import argparse
import gzip
import json
import math
from pathlib import Path


SIZES = {"Mavic3E": [0.3475, 0.283, 0.107], "M350": [0.81, 0.67, 0.43]}


def chain(rows):
    for first, second in zip(rows, rows[1:]):
        first["next"] = second["token"]
        second["prev"] = first["token"]


def append_media(tables, frame, channel, calibration, last):
    camera = channel == "CAM_FRONT"
    rows = []
    for i, (token, name) in enumerate(frame[channel]):
        folder = "sweeps" if i else "samples"
        row = dict(token=token, sample_token=frame["token"], ego_pose_token=frame["pose"],
                   calibrated_sensor_token=calibration, timestamp=int(Path(name).stem) // 1000,
                   fileformat="jpg" if camera else "bin", is_key_frame=(i == 0),
                   height=1080 if camera else 0, width=1920 if camera else 0,
                   filename=f"{folder}/{channel}/{name}", prev="", next="")
        rows.append(row)
    tables["sample_data"].extend(rows)
    # The keyframe is stored first. Its preceding sweeps are oldest first.
    chain(([last[channel]] if channel in last else []) + rows[1:] + rows[:1])
    last[channel] = rows[0]


def build(root, output):
    with gzip.open(root / "paired-frames.json.gz", "rt") as f:
        source = json.load(f)
    tables = {k: [] for k in ("log", "scene", "sensor", "calibrated_sensor", "ego_pose",
                              "sample", "sample_data", "instance", "category", "sample_annotation")}
    for key in ("sensor", "calibrated_sensor"):
        tables[key] = json.loads((root / "full" / (key + ".json")).read_bytes())
    category = source["category_token"]
    tables["category"].append(dict(token=category, name="uav.drone"))
    log = source["log_token"]
    for scene in source["recordings"]:
        tables["log"].append(dict(token=log, logfile=scene["name"]))
        samples, last = [], {}
        for r in scene["frames"]:
            token, ts = r["token"], r["timestamp"]
            samples.append(dict(token=token, timestamp=ts, prev="", next="", scene_token=scene["token"]))
            tables["ego_pose"].append(dict(token=r["pose"], timestamp=ts,
                                           translation=[0, 0, 0], rotation=[1, 0, 0, 0]))
            ids = source["calibration_ids"][r["custom"]["coordinate_type"]]
            for channel in ("CAM_FRONT", "RADAR_FRONT"):
                append_media(tables, r, channel, ids[channel], last)
            tables["instance"].append(dict(
                token=r["instance"], category_token=category, nbr_annotations=1,
                first_annotation_token=r["annotation"], last_annotation_token=r["annotation"]))
            # Match archived orientation exactly. It used degrees as radians.
            half = r["yaw_deg"] / 2
            tables["sample_annotation"].append(dict(
                token=r["annotation"], sample_token=token, instance_token=r["instance"],
                translation=r["xyz"], size=SIZES[r["custom"]["uav_type"]],
                rotation=[math.cos(half), 0.0, 0.0, math.sin(half)], velocity=r["velocity_mps"],
                category_name="uav.drone", num_lidar_pts=0, num_radar_pts=0,
                attribute_tokens=[], visibility_token="", custom=r["custom"]))
        chain(samples)
        tables["sample"].extend(samples)
        tables["scene"].append(dict(token=scene["token"], name=scene["name"], log_token=log,
                                    nbr_samples=len(samples), first_sample_token=samples[0]["token"],
                                    last_sample_token=samples[-1]["token"]))
    tables["version"] = "full"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "nuscense_scene.json").open("w") as f:
        json.dump(tables, f, indent=2)
    tables["attribute"], tables["visibility"] = [], []
    tables["map"] = [dict(token=t, log_tokens=[log], filename="", name="") for t in source["map_tokens"]]
    for name, rows in tables.items():
        with (output / (name + ".json")).open("w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted velocity-v2 root")
    parser.add_argument("output", type=Path, help="New directory for the JSON tables")
    args = parser.parse_args()
    build(args.root, args.output)
