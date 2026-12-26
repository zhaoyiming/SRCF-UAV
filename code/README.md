# SRCF-UAV R50

The R50 model uses one camera, four frames, 64 radar points and five decoder stages.
It is based on SparseBEV and MMDetection3D. [R50 v2.0](https://github.com/zhaoyiming/SRCF-UAV/releases/tag/r50-v2.0)
uses updated camera extrinsics and velocity-v2 annotations.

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

## Data

For new experiments, extract the [velocity-v2 ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-nuscenes-velocity-v2.zip) into a fresh data root.
It includes all 39,812 keyframes from the 18 recordings. Set `SRCF_DATA_ROOT` and
`SRCF_INFO_DIR` to that directory. Training reads the two PKLs beside `full/`.
Evaluation reads `full/sample_annotation.json`. Keep all three from the same release.

See the [preprocessing guide](../preprocessing/README.md) to link the public media
under `samples/` and `sweeps/`, inspect the 2D labels or reconstruct the indexes.
The two indexes can also be downloaded separately.

[Training PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_train_mingfusion_sweep.pkl) · [Validation PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_val_mingfusion_sweep.pkl)

The indexes were rebuilt with the October 2025 exporter and contain 15,527
training frames and 3,877 validation frames. All validation frames match the
archived evaluation by camera filename and historical sample ID.
[Split and verification details](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/blob/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/ANNOTATIONS.md)

## Evaluate R50 v2.0

Run from `code/` with the velocity-v2 data and linked media described above.

```bash
export SRCF_DATA_ROOT=/path/to/nuscenes
export SRCF_INFO_DIR="$SRCF_DATA_ROOT"
mkdir -p pretrain
curl -fL https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v2.0/srcf_uav_r50_epoch_32.pth -o pretrain/srcf_uav_r50_epoch_32.pth
python val.py --config configs/srcf_uav_r50_v2.py --weights pretrain/srcf_uav_r50_epoch_32.pth --out-dir submission/r50-v2
```

The [v2.0 configuration](configs/srcf_uav_r50_v2.py) loads [camera_extrinsics.json](configs/camera_extrinsics.json)
for keyframes and camera sweeps in memory. The original indexes, intrinsics and frame pairing stay unchanged.
For direct projection, look up the scene name in `recordings`, then use the corresponding
`T_camera_from_local` on local XYZ coordinates in metres. The matrix includes the reference offset.
This recalibration was introduced after the paper.

## Train R50 v2.0

Run from `code/` after linking the media to the velocity-v2 data root. Use the
nuImages Cascade Mask R-CNN R50 initialization from the
[MMDetection3D model zoo](https://github.com/open-mmlab/mmdetection3d/tree/v1.0.0rc6/configs/nuimages).

```bash
export SRCF_DATA_ROOT=/path/to/nuscenes
export SRCF_INFO_DIR="$SRCF_DATA_ROOT"
export SRCF_PRETRAIN=/path/to/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth
python train.py --config configs/srcf_uav_r50_v2.py --work-dir outputs/r50-v2
python val.py --config configs/srcf_uav_r50_v2.py --weights outputs/r50-v2/epoch_32.pth --out-dir submission/r50-v2-local
```

The release run used one H100, batch size 16, eight loader workers, seed 42 and
36 epochs. The learning rate starts with a 1,000-step warmup to 0.0002 and
follows a cosine schedule. Checkpoints and validation run every two epochs.
Epoch 32 was selected by NDS. The public single-GPU entry point uses the
standard sampler and AdamW. The release run used a one-rank distributed group
sampler and grouped AdamW updates. Exact training order and scores may vary.

The v2 indexes split keyframes within recordings. Nearby samples can share
historical camera or radar inputs. For independent flight evaluation, split
whole recordings before collecting history and train on the resulting split.

## Evaluate R50 v1.0

Use the [original dataset ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ed58f4f90d41a26200b5a461bad4f6f1dbdcbc92/annotations/SRCF-UAV-nuscenes-full-annotations.zip) to reproduce the r50-v1.0 results.
The original targets used raw flight-log speed values in mph and their original
axis order. Historical mAVE cannot be read as m/s, and NDS is also affected.
Epoch 34 achieved the highest mAP (91.972%) and epoch 36 the highest historical NDS (0.65240).
Run these commands from `code/` after preparing the matching dataset.

```bash
export SRCF_DATA_ROOT=/path/to/nuscenes
export SRCF_INFO_DIR="$SRCF_DATA_ROOT"
epoch=34
weights="srcf_uav_r50_epoch_${epoch}.pth"
mkdir -p pretrain
curl -fL "https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/$weights" -o "pretrain/$weights"
python val.py --config configs/srcf_uav_r50_release.py --weights "pretrain/$weights" --out-dir "submission/epoch_$epoch"
```

## Train R50 v1.0

The release configuration inherits the original R50 architecture, uses MMDetection's
PyTorch focal loss on GPU and loads data with four workers per GPU. Training used
two GPUs, a total batch size of 16 and the nuImages Cascade Mask R-CNN R50 initialization.
The original r50-v1.0 dataset revision is [ed58f4f](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/ed58f4f90d41a26200b5a461bad4f6f1dbdcbc92/annotations).

```bash
export SRCF_DATA_ROOT=/path/to/nuscenes
export SRCF_INFO_DIR="$SRCF_DATA_ROOT"
export SRCF_PRETRAIN=/path/to/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth
torchrun --standalone --nproc_per_node=2 train.py --config configs/srcf_uav_r50_release.py --work-dir outputs/srcf-r50
python val.py --config configs/srcf_uav_r50_release.py --weights outputs/srcf-r50/epoch_36.pth --out-dir submission
```

Omit `SRCF_PRETRAIN` to initialize from scratch. For a smaller GPU, pass
`--override batch_size=2` to training. Validation writes global-frame predictions
to `results_nusc.json` and nuScenes detection metrics to `metrics.json`.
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
