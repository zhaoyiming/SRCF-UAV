This site presents the dataset associated with the ICRA 2026 paper **“SRCF-UAV: Sparse Radar-Camera Fusion for 3D UAV Detection”** ([paper](https://doi.org/10.1109/ICRA57385.2026.11696672)), collected from our research platform and featuring the following sensors:

- One mmWave Radar
- One time-synchronized camera

## R50 code and checkpoints

We retrained SRCF-UAV R50 for 36 epochs after correcting box dimensions and signed radar velocity. The results below use the 3,877-frame validation split. We evaluated every two epochs.

| Checkpoint | mAP ↑ | NDS ↑ | mATE (m) ↓ | mASE ↓ | mAVE (m/s) ↓ |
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
