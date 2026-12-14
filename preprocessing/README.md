# SRCF-UAV preprocessing and projection checks

These are portable versions of the archived SRCF-UAV converters. They start from **paired frames**. They preserve the released sensor associations, time offsets and UUIDs. The flight logs, geographic reference points and original platform transform files are excluded. The numerical camera and radar extrinsics are in `full/calibrated_sensor.json`.

[Coordinates, calibration and radar field definitions](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/blob/b361858458246d4783b97706931433fe761e2c68/annotations/velocity-v2/ANNOTATIONS.md) · [Projection residuals by recording](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/b361858458246d4783b97706931433fe761e2c68/annotations/velocity-v2/projection-by-recording.csv)

## Get the files

Run these commands from this directory with the [R50 Python environment](../code/README.md). The scripts use NumPy, SciPy, pyquaternion and the nuScenes devkit. They do not require a GPU. Check the hashes before loading any pickle file.

```bash
base=https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/b361858458246d4783b97706931433fe761e2c68/annotations/velocity-v2
labels=SRCF-UAV-2D-labels.zip
archive=SRCF-UAV-nuscenes-velocity-v2.zip
for file in "$archive" "$labels" SHA256SUMS projection-by-recording.csv; do
    curl -fL "$base/$file" -o "$file"
done
sha256sum --check --ignore-missing SHA256SUMS
unzip -q "$archive" -d data-v2
```

The annotation ZIP already contains both PKLs and all 15 JSON files. The label ZIP contains 39,812 timestamped text files, including 2,264 empty ones. A nonempty file holds one YOLO row with class 0 and normalized center X, center Y, width and height. Leave the label ZIP compressed for the scripts.

## Check 3D-to-image alignment

```bash
python audit_projection.py data-v2 "$labels" projection.csv
diff projection-by-recording.csv projection.csv
```

Use the camera row selected by each keyframe's calibration token. With sensor-to-local rotation R, translation t, intrinsic matrix K and local center p, compute `q = K @ R.T @ (p - t)`. Divide the first two entries by the third for positive depth. Compare at 1920 × 1080 with the 2D box center. The script keeps off-image projections. It applies no lens distortion model because the coefficients and rectification status are unverified.

| Configuration | Recordings | Positive-depth pairs | Median center distance |
|---|---:|---:|---:|
| horizontal | 6 | 5,453 | 46.44 px |
| tosky | 10 | 27,496 | 356.98 px |
| tosky_rooftop | 2 | 4,526 | 725.29 px |

These residuals remain unexplained. The separate archived direct radar-to-image matrices disagree with the composition of the published sensor poses under the available conventions. That discrepancy does not explain the camera-only calculation above. For tracking, note that instance tokens cover one frame each and both detection splits contain frames from every recording.

## Rebuild the nuScenes tables

```bash
python build_tables.py data-v2 regenerated/full
diff -qr data-v2/full regenerated/full
```

The input `paired-frames.json.gz` is a compact reconstruction from the released labels, associations and signed headings. Each frame lists the keyframe first for each channel, followed by its preceding sweeps in chronological order. The converter rebuilds timestamps, previous/next links, boxes and scene tables using the two published sensor tables. This reproduces the historical yaw convention (degrees treated as radians) to keep the velocity correction isolated. The original degree values are in `source_yaw.tsv`.

## Rebuild the R50 indexes

Extract the [public media archive](https://huggingface.co/datasets/mingmingmo/SRCF-UAV#download-and-reconstruction) separately. Point `media` to the directory containing `processed_data/`. The linker verifies file sizes and CRC32 before creating symlinks. Add `--radar-only` to the linker if you only want to build indexes. Training also requires camera images.

```bash
media=/path/to/extracted-media
python link_media.py data-v2 "$media"
python build_indexes.py data-v2 "$labels" regenerated/indexes --check-candidates
```

The optional candidate check repeats the archived five-sweep selection. It removes points with both |x| and |y| below 1 m in the radar frame and keeps samples with a local point within 0.7 m of the target on each horizontal axis. Seed 123 shuffles the 19,889 eligible tokens. The 80/20 split is stored in `candidates.json`.

The R50 exporter uses the keyframe and up to four earlier radar sweeps, with the near-origin threshold reduced to 0.05 m. Each 32-byte point contributes little-endian float32 values at offsets 0, 4, 8, 16 and 20 (x, y, z, intensity, scalar velocity). It projects the vector [0, scalar, 0] into local XY as a feature. A single NumPy RandomState with seed 42 samples 64 points per frame, in train then validation order, before filtering empty labels. The final indexes match the 15,527 training and 3,877 validation tokens in `srcf_uav_trainval.json`. Pickle serialization can differ across environments.

## Convert an existing R50 archive

For a smaller migration without the media, use the [original annotation ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ed58f4f90d41a26200b5a461bad4f6f1dbdcbc92/annotations/SRCF-UAV-nuscenes-full-annotations.zip) as input.

```bash
python convert_velocity.py SRCF-UAV-nuscenes-full-annotations.zip migrated-v2
```

The converter checks the original archive SHA-256 and refuses a second conversion. It writes the updated training and evaluation files to a fresh directory. The new pairing and candidate supplements are distributed with the complete velocity-v2 ZIP.

Original DJI speed components were copied in mph and in north/east/down order. With column vectors, the correction uses `[vx, vy] = 1.0004 × R(+0.965°) × [east, north] × 0.44704` and `vz = -down × 0.44704`. This approximates the local differential of UTM zone 49N for these recordings. The sensor radar features, centers, dimensions, yaw and ordered splits are unchanged. Always use the PKLs and `full/sample_annotation.json` from the same release.
