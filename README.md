# SRCF-UAV

[Sparse Radar-Camera Fusion for 3D UAV Detection](https://doi.org/10.1109/ICRA57385.2026.11696672) · ICRA 2026

## Dataset and annotations

| Resource | Download | Contents |
|---|---|---|
| Camera and radar data | [Hugging Face](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/main) · [Extraction guide](https://huggingface.co/datasets/mingmingmo/SRCF-UAV#download-and-reconstruction) | 18 synchronized recordings, `part_aa` through `part_aj` |
| 3D annotations | [nuScenes ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-nuscenes-velocity-v2.zip) | 39,812 keyframes, calibration and both PKLs |
| 2D annotations | [YOLO ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-2D-labels.zip) | One label file per camera keyframe |
| R50 indexes | [Train PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_train_mingfusion_sweep.pkl) · [Validation PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_val_mingfusion_sweep.pkl) | 15,527 training frames and 3,877 validation frames |

For new experiments, use the camera and radar data with the **velocity-v2** nuScenes ZIP. [Annotation guide](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/blob/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/ANNOTATIONS.md)

## Code

- [R50 source code](code/) · [Setup, training and evaluation](code/README.md)
- [Preprocessing](preprocessing/) · [Link media](preprocessing/link_media.py) · [Build indexes](preprocessing/build_indexes.py)

## R50 checkpoints

| Download | Validation mAP | Selection |
|---|---:|---|
| [Epoch 34 (.pth)](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/srcf_uav_r50_epoch_34.pth) | **91.972%** | Best mAP |
| [Epoch 36 (.pth)](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/srcf_uav_r50_epoch_36.pth) | 91.912% | Final epoch |

To reproduce [r50-v1.0](https://github.com/zhaoyiming/SRCF-UAV/releases/tag/r50-v1.0), use the [original annotations](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ed58f4f90d41a26200b5a461bad4f6f1dbdcbc92/annotations/SRCF-UAV-nuscenes-full-annotations.zip). [SHA-256 checksums](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/SHA256SUMS)

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@INPROCEEDINGS{zhao2026SRCFUAV,
  author={Yiming Zhao and Zijun Gong and Yang Yang and Ying Cui},
  booktitle={2026 IEEE International Conference on Robotics and Automation (ICRA)},
  title={SRCF-UAV: Sparse Radar-Camera Fusion for 3D UAV Detection},
  year={2026},
  doi={10.1109/ICRA57385.2026.11696672}
}
```

</details>

Dataset license · [CC BY 4.0](LICENSE)
