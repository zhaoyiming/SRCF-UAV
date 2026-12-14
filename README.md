# SRCF-UAV

[Sparse Radar-Camera Fusion for 3D UAV Detection](https://doi.org/10.1109/ICRA57385.2026.11696672) · ICRA 2026

## Dataset and annotations

| Resource | Download |
|---|---|
| Camera and radar data | [Hugging Face](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/main) |
| 3D annotations | [nuScenes ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-nuscenes-velocity-v2.zip) |
| 2D annotations | [YOLO ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-2D-labels.zip) |
| R50 indexes | [Train PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_train_mingfusion_sweep.pkl) · [Validation PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_val_mingfusion_sweep.pkl) |

## Code

[R50](code/) · [Training and evaluation](code/README.md) · [Preprocessing](preprocessing/)

## R50 results and checkpoints

| Checkpoint | mAP ↑ | NDS (v1.0) ↑ | mATE (m) ↓ | mASE ↓ |
|---|---:|---:|---:|---:|
| [Epoch 34](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/srcf_uav_r50_epoch_34.pth) | **91.972%** | 0.65115 | 0.21394 | 0.02789 |
| [Epoch 36](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v1.0/srcf_uav_r50_epoch_36.pth) | 91.912% | **0.65240** | **0.21375** | **0.02463** |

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
