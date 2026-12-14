This site presents the dataset associated with the ICRA 2026 paper **“SRCF-UAV: Sparse Radar-Camera Fusion for 3D UAV Detection”** ([paper](https://doi.org/10.1109/ICRA57385.2026.11696672)), collected from our research platform and featuring the following sensors:

- One mmWave Radar
- One time-synchronized camera

## Annotations and preprocessing

For new experiments use the [velocity-v2 annotation ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/b361858458246d4783b97706931433fe761e2c68/annotations/velocity-v2/SRCF-UAV-nuscenes-velocity-v2.zip) with its matching train and validation PKLs. It corrects the units and axes of the ground-truth velocities. The 39,812 box centers and the R50 split are unchanged.

[2D labels](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/b361858458246d4783b97706931433fe761e2c68/annotations/velocity-v2/SRCF-UAV-2D-labels.zip) · [Coordinates, calibration and radar fields](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/blob/b361858458246d4783b97706931433fe761e2c68/annotations/velocity-v2/ANNOTATIONS.md) · [Preprocessing scripts](preprocessing/README.md) · [Projection audit by recording](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/b361858458246d4783b97706931433fe761e2c68/annotations/velocity-v2/projection-by-recording.csv)

**ToSky alignment remains unresolved.** The median distances between projected 3D centers and 2D box centers are 46.44 px for horizontal, 356.98 px for tosky and 725.29 px for tosky_rooftop. Distortion coefficients and rectification status remain unverified.

## R50 code and checkpoints

The r50-v1.0 checkpoints used the [original R50 annotations](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ed58f4f90d41a26200b5a461bad4f6f1dbdcbc92/annotations/SRCF-UAV-nuscenes-full-annotations.zip) after fixes to box dimensions and signed radar input features. That run used 36 epochs and 3,877 validation frames, with evaluations every two epochs.

**Metric correction (2026-12-14).** The original ground-truth speed values retained their flight-log units (mph) and axis order. The historical mAVE below cannot be interpreted as m/s. NDS also includes this error. These numbers apply only to the original release.

| Checkpoint | mAP ↑ | NDS (historical) ↑ | mATE (m) ↓ | mASE ↓ | mAVE (historical) ↓ |
|---|---:|---:|---:|---:|---:|
| [Epoch 34](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/srcf_uav_r50_epoch_34.pth) | **91.972%** | 0.65115 | 0.21394 | 0.02789 | 0.95306 |
| [Epoch 36](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/srcf_uav_r50_epoch_36.pth) | 91.912% | **0.65240** | 0.21375 | 0.02463 | 0.95199 |

Epoch 34 had the highest validation mAP. The final checkpoint had the highest NDS. Both downloads contain model weights and the epoch number. See the [training and evaluation instructions](code/README.md) and [release checksums](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/SHA256SUMS).

## Citation

If you use some resource from this data suite, please cite it as

```bibtex
@INPROCEEDINGS{zhao2026SRCFUAV,
  author={Yiming Zhao and Zijun Gong and Yang Yang and Ying Cui},
  booktitle={2026 IEEE International Conference on Robotics and Automation (ICRA)},
  title={SRCF-UAV: Sparse Radar-Camera Fusion for 3D UAV Detection},
  year={2026},
  doi={10.1109/ICRA57385.2026.11696672}
}
```

## Download

The synchronized camera and radar recordings are available on [Hugging Face](https://huggingface.co/datasets/mingmingmo/SRCF-UAV).

## License
The dataset is released under the CC BY 4.0 License.
