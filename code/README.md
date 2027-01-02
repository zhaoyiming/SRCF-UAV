# SRCF-UAV R50

The R50 model uses one camera, four frames, 64 radar points and five decoder stages.
It is based on SparseBEV and MMDetection3D. [R50 v3.0](https://github.com/zhaoyiming/SRCF-UAV/releases/tag/r50-v3.0)
uses the current frame and three fixed past frames per sample. The training and
validation splits share no RGB images or radar scans.

## Environment

Use Python 3.8, PyTorch 2.0 and CUDA 11.8. Install a CUDA-enabled build of
`mmcv-full==1.6.0` compatible with your PyTorch installation. For a source build,
use a CUDA toolkit with `nvcc` and set `CUDA_HOME` to the toolkit directory.
Run the following commands from `code/` in a fresh environment.

```bash
python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
MMCV_WITH_OPS=1 FORCE_CUDA=1 python -m pip install --no-build-isolation mmcv-full==1.6.0
python -m pip install --no-deps --no-build-isolation mmdet3d==1.0.0rc6
python -m unittest discover -s tests -v
```

The default image sampler uses PyTorch. To build the optional SparseBEV CUDA
sampler against this environment, run `(cd models/csrc && python setup.py build_ext --inplace)`.

## Prepare R50 v3.0

Follow the [data preparation guide](../preprocessing/README.md#get-the-files)
to extract the velocity-v2 annotation tables and link the camera and radar files.
From `code/`, point `SRCF_DATA_ROOT` at the directory containing `full/`,
`samples/` and `sweeps/`. Keep the v3.0 indexes in their own directory.

```bash
export SRCF_DATA_ROOT="$(realpath ../preprocessing/data-v2)"
export SRCF_INFO_DIR="$SRCF_DATA_ROOT/r50-v3"
release=https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0
mkdir -p pretrain/r50-v3
(
    set -e
    cd pretrain/r50-v3
    for file in SHA256SUMS srcf_uav_r50_v3_indexes.zip srcf_uav_r50_epoch_34.pth; do
        curl -fL "$release/$file" -o "$file"
    done
    sha256sum --check --ignore-missing SHA256SUMS
    unzip -q srcf_uav_r50_v3_indexes.zip -d "$SRCF_INFO_DIR"
)
```

The [v3.0 configuration](configs/srcf_uav_r50_v3.py) expects the two PKLs in
`SRCF_INFO_DIR`. They contain the corrected camera poses, velocity-v2 targets
and three ordered camera sweeps per example. Evaluation also reads
`$SRCF_DATA_ROOT/full/sample_annotation.json`.

## Evaluate R50 v3.0

Use epoch 34 for the best NDS. To reproduce the best mAP, substitute
`srcf_uav_r50_epoch_28.pth` in both the download and evaluation commands.

```bash
python val.py --config configs/srcf_uav_r50_v3.py --weights pretrain/r50-v3/srcf_uav_r50_epoch_34.pth --out-dir submission/r50-v3
```

## Train R50 v3.0

Use the nuImages Cascade Mask R-CNN R50 initialization from the
[MMDetection3D model zoo](https://github.com/open-mmlab/mmdetection3d/tree/v1.0.0rc6/configs/nuimages).
Keep the data variables from the preparation step.

```bash
export SRCF_PRETRAIN=/path/to/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth
torchrun --standalone --nproc_per_node=1 train.py --config configs/srcf_uav_r50_v3.py --work-dir outputs/r50-v3
```

The release run used one H100, batch size 16, eight workers, seed 42 and grouped
AdamW updates. Each epoch covers 12,780 samples in 799 batches with four padding
slots. The learning rate warms up to 0.0002 over 1,000 steps and then follows a
cosine schedule. Training runs for 36 epochs. Every two epochs the runner evaluates
all 3,877 validation examples and updates `best_NDS.pth` and `best_mAP.pth`
independently. [Validation history](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/validation.csv)

Both splits use the same 18 recordings. For 3,572 validation frames, the nearest
training keyframe in that recording is within 0.5 s. Measuring generalization to
new flights requires holding out entire recordings before constructing histories.

## Previous releases

Use the matching code, data and weights for
[R50 v2.0](https://github.com/zhaoyiming/SRCF-UAV/blob/r50-v2.0/code/README.md)
or [R50 v1.0](https://github.com/zhaoyiming/SRCF-UAV/blob/r50-v1.0/code/README.md).
The v1.0 velocity labels used raw flight-log values in mph and a different axis
order. This affects historical mAVE and NDS.

## Evaluation details

Validation writes global-frame predictions to `results_nusc.json` and nuScenes detection metrics to `metrics.json`.
It evaluates the active validation tokens at XY matching distances of 0.5, 1, 2
and 4 m with a 30 m class range. The archive contains no behavioral attributes.
Orientation metrics use the archived quaternions, which were generated using
degree-valued flight-log headings as radians.

## Box and velocity conventions

The legacy info files store width, length, height and legacy LiDAR yaw. The dataset
reader converts these once to the MMDetection3D 1.x LiDAR convention. The exporter
converts back to nuScenes width, length, height. Set `legacy_box_convention=False`
in all three dataset configurations for indexes already in the 1.x convention.

Filtered radar seeds contain `[x, y, z, vx, vy]`. Sampled points include intensity
between `z` and `vx`. Both paths normalize only the spatial coordinates and keep the
two signed velocity features. The exporter assumes the scalar radar speed is in m/s
and rotates `[0, scalar, 0]` into the local frame. Driver units and sign remain
unverified. Ground-truth velocity in velocity-v2 is separately derived from
flight logs in grid east/north m/s. Geometric augmentation rotates and scales
radar observations together with the boxes. The fusion layer reads velocity from the
box velocity channels.

The SparseBEV license is included in [LICENSE-SparseBEV](LICENSE-SparseBEV).
