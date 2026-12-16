# SRCF-UAV

[Sparse Radar-Camera Fusion for 3D UAV Detection](https://doi.org/10.1109/ICRA57385.2026.11696672) · ICRA 2026

## Dataset and annotations

| Resource | Download |
|---|---|
| Camera and radar data | [Hugging Face](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/main) |
| 3D annotations | [nuScenes ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-nuscenes-velocity-v2.zip) |
| 2D annotations | [YOLO ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-2D-labels.zip) |
| R50 indexes | [Train PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_train_mingfusion_sweep.pkl) · [Validation PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_val_mingfusion_sweep.pkl) |
| Camera extrinsics | [R50 v2.0 JSON](code/configs/camera_extrinsics.json) |

## Code

[R50](code/) · [Training and evaluation](code/README.md) · [Preprocessing](preprocessing/)

## R50 results and checkpoints

| Checkpoint | mAP ↑ | NDS ↑ | mATE (m) ↓ | mASE ↓ | mAOE (rad) ↓ | mAVE (m/s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| [R50 v2.0 · Epoch 32](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v2.0/srcf_uav_r50_epoch_32.pth) | **93.870%** | **0.73171** | 0.16103 | 0.03022 | 0.81041 | 0.37468 |

The [v2.0 configuration](code/configs/srcf_uav_r50_v2.py) applies the updated camera extrinsics to the velocity-v2 indexes above. Epoch 32 had the highest validation NDS.

[Evaluation instructions](code/README.md#evaluate-r50-v20) · [Earlier checkpoints](https://github.com/zhaoyiming/SRCF-UAV/releases/tag/r50-v1.0)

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
