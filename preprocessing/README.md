# SRCF-UAV preprocessing

These are portable versions of the archived SRCF-UAV converters. They start from **paired frames**. They preserve the released sensor associations, time offsets and UUIDs. The flight logs, geographic reference points and original platform transform files are excluded. The numerical camera and radar extrinsics are in `full/calibrated_sensor.json`.

[Coordinates, calibration and radar field definitions](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/blob/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/ANNOTATIONS.md)

## Get the files

Run these commands from this directory with the [R50 Python environment](../code/README.md). The scripts use NumPy, SciPy, pyquaternion and the nuScenes devkit. They do not require a GPU. Check the hashes before loading any pickle file.

```bash
base=https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2
labels=SRCF-UAV-2D-labels.zip
archive=SRCF-UAV-nuscenes-velocity-v2.zip
for file in "$archive" "$labels" SHA256SUMS; do
    curl -fL "$base/$file" -o "$file"
done
sha256sum --check --ignore-missing SHA256SUMS
unzip -q "$archive" -d data-v2
```

The annotation ZIP already contains both PKLs and all 15 JSON files. The label ZIP contains 39,812 timestamped text files, including 2,264 empty ones. A nonempty file holds one YOLO row with class 0 and normalized center X, center Y, width and height. Leave the label ZIP compressed for the scripts.

Extract the [public media archive](https://huggingface.co/datasets/mingmingmo/SRCF-UAV#reconstruct-the-media-archive) separately. Set `media` to the directory containing `processed_data/`. The linker checks file sizes and CRC32 before creating symlinks.

```bash
media=/path/to/extracted-media
python link_media.py data-v2 "$media"
```

## R50 v3.0 indexes

Use the [v3.0 download and evaluation commands](../code/README.md#prepare-r50-v30) with the tables and linked media in `data-v2/`. The two PKLs at the root of the velocity-v2 ZIP are inputs to the v3.0 converter. To regenerate the [published v3.0 indexes](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/srcf_uav_r50_v3_indexes.zip) locally, use an empty destination.

```bash
python build_timegrid.py data-v2 data-v2/r50-v3
```

The converter checks the [source hashes](velocity_v2.sha256) and applies the [fixed camera extrinsics](../code/configs/camera_extrinsics.json). It reserves all 3,877 validation samples and their inputs first. Of the 15,527 original training samples, 2,742 share a validation radar scan, one contains a duplicate scan under a different name and four lack enough eligible images. The remaining 12,780 retain their original labels and radar tensors.

Each sample uses the current image and three distinct earlier images from the same recording. The converter targets one third, two thirds and the full span of the available history. It searches the previous 500 ms and extends to 600 ms for additional non-keyframes only when necessary. Training excludes every image used in validation. The loader reads each four-frame sequence in the stored order.

The output includes both PKLs, `split.json`, `excluded.json` and `audit.json`. The audit covers 41,070 training images, 12,854 validation images, 55,834 training scans and 18,655 validation scans. Both intersections are empty by archive path and by file size paired with CRC32. Both splits still span the same 18 recordings.

## Camera and radar calibration

The dataset uses three sensor configurations across 18 recordings. Six use `horizontal`, ten use `tosky`, and two use `tosky_rooftop`. For each frame, use `sample_data.calibrated_sensor_token` to select the corresponding row in `full/calibrated_sensor.json`. The camera intrinsics were exported using the official Azure Kinect Sensor SDK.

For R50 v3.0 projections, look up the recording in the [camera JSON](../code/configs/camera_extrinsics.json) and use the corresponding `T_camera_from_local` matrix on local XYZ coordinates in metres. The matrix includes the reference offset.

For the original calibration, to project a local 3D center p, use the camera's sensor-to-local rotation R, translation t and intrinsic matrix K. Compute `q = K @ R.T @ (p - t)` and divide the first two entries by the third for positive depth. This pinhole model uses the 1920 × 1080 image coordinates. Verify the projection for your setup before using it for image-based tracking.

Instance tokens cover one frame each and both detection splits contain frames from every recording.

## Rebuild the nuScenes tables

```bash
python build_tables.py data-v2 regenerated/full
diff -qr data-v2/full regenerated/full
```

The input `paired-frames.json.gz` is a compact reconstruction from the released labels, associations and signed headings. Each frame lists the keyframe first for each channel, followed by its preceding sweeps in chronological order. The converter rebuilds timestamps, previous/next links, boxes and scene tables using the two published sensor tables. This reproduces the historical yaw convention (degrees treated as radians) to keep the velocity correction isolated. The original degree values are in `source_yaw.tsv`.

## Rebuild the velocity-v2 source indexes

After linking the media, run the original exporter to recreate the source indexes. If you only need these indexes, you can pass `--radar-only` to the linker.

```bash
python build_indexes.py data-v2 "$labels" regenerated/indexes --check-candidates
```

The optional candidate check repeats the archived five-sweep selection. It removes points with both |x| and |y| below 1 m in the radar frame and keeps samples with a local point within 0.7 m of the target on each horizontal axis. Seed 123 shuffles the 19,889 eligible tokens. The 80/20 split is stored in `candidates.json`.

The R50 exporter uses the keyframe and up to four earlier radar sweeps, with the near-origin threshold reduced to 0.05 m. Each 32-byte point contributes little-endian float32 values at offsets 0, 4, 8, 16 and 20 (x, y, z, intensity, scalar velocity). It projects the vector [0, scalar, 0] into local XY as a feature. A single NumPy RandomState with seed 42 samples 64 points per frame, in train then validation order, before filtering empty labels. The final indexes match the 15,527 training and 3,877 validation tokens in `srcf_uav_trainval.json`. Pickle serialization can differ across environments.

## Convert an original archive to velocity-v2

For a smaller migration without the media, use the [original annotation ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ed58f4f90d41a26200b5a461bad4f6f1dbdcbc92/annotations/SRCF-UAV-nuscenes-full-annotations.zip) as input.

```bash
python convert_velocity.py SRCF-UAV-nuscenes-full-annotations.zip migrated-v2
```

The converter checks the original archive SHA-256 and refuses a second conversion. It writes the updated training and evaluation files to a fresh directory. The new pairing and candidate supplements are distributed with the complete velocity-v2 ZIP.

Original DJI speed components were copied in mph and in north/east/down order. With column vectors, the correction uses `[vx, vy] = 1.0004 × R(+0.965°) × [east, north] × 0.44704` and `vz = -down × 0.44704`. This approximates the local differential of UTM zone 49N for these recordings. The sensor radar features, centers, dimensions, yaw and ordered splits are unchanged. Always use the PKLs and `full/sample_annotation.json` from the same release.
