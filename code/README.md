# SRCF-UAV R50

The R50 model uses one camera, four frames, 64 radar points and five decoder stages.
It is based on SparseBEV and MMDetection3D. The [released checkpoints](https://github.com/zhaoyiming/SRCF-UAV/releases/tag/r50-v1.0)
come from a 36-epoch retraining run with corrected box dimensions and radar velocity.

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

Set `SRCF_DATA_ROOT` to the nuScenes data root. Extract the annotation ZIP there
and use its `media_paths.tsv` to link the public camera and radar files under
`samples/` and `sweeps/`. The ZIP contains the full annotations for 39,812
keyframes in 18 recordings. [Public media and annotations](https://huggingface.co/datasets/mingmingmo/SRCF-UAV)

The annotation ZIP includes the two indexes used by the R50 configuration.
Extract it at `SRCF_DATA_ROOT` so the two PKLs sit beside `full/`. They are
also available separately. Set `SRCF_INFO_DIR` if you store them elsewhere.
[Training PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/annotations/nuscenes_infos_train_mingfusion_sweep.pkl) · [Validation PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/annotations/nuscenes_infos_val_mingfusion_sweep.pkl)

The indexes were rebuilt with the October 2025 exporter and contain 15,527
training frames and 3,877 validation frames. All validation frames match the
archived evaluation by camera filename and historical sample ID.
[Split and verification details](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/blob/main/annotations/ANNOTATIONS.md)

## Evaluate the released weights

Run these commands from `code/` after preparing the data. Epoch 34 achieved the
highest validation mAP (91.972%). Set `epoch=36` for the highest NDS (0.65240).

```bash
export SRCF_DATA_ROOT=/path/to/nuscenes
epoch=34
weights="srcf_uav_r50_epoch_${epoch}.pth"
mkdir -p pretrain
curl -fL "https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/$weights" -o "pretrain/$weights"
python val.py --config configs/srcf_uav_r50_release.py --weights "pretrain/$weights" --out-dir "submission/epoch_$epoch"
```

## Reproduce training

The release configuration inherits the original R50 architecture, uses MMDetection's
PyTorch focal loss on GPU and loads data with four workers per GPU. Training used
two GPUs, a total batch size of 16 and the nuImages Cascade Mask R-CNN R50 initialization.
The dataset revision is [ed58f4f](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/ed58f4f90d41a26200b5a461bad4f6f1dbdcbc92/annotations).

```bash
export SRCF_DATA_ROOT=/path/to/nuscenes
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
two signed velocity components in m/s. Geometric augmentation rotates and scales
radar observations together with the boxes. The fusion layer reads velocity from the
box velocity channels.

The SparseBEV license is included in [LICENSE-SparseBEV](LICENSE-SparseBEV).
