# SRCF-UAV

**English** · [简体中文](README_zh.md)

**Sparse Radar-Camera Fusion for 3D UAV Detection** · [ICRA 2026](https://doi.org/10.1109/ICRA57385.2026.11696672)

[Dataset](https://huggingface.co/datasets/mingmingmo/SRCF-UAV)　·　[R50 code](code/)　·　[Train and evaluate](code/README.md)　·　[Checkpoint](https://github.com/zhaoyiming/SRCF-UAV/releases/tag/r50-v2.0)　·　[Offline demo](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/SRCF-UAV-demo.zip?download=true)

[![RGB frame with its 2D label and two projected radar returns](docs/radar-preview.png)](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/SRCF-UAV-demo.zip?download=true)

[Download the demo](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/SRCF-UAV-demo.zip?download=true) and open the extracted HTML file in a browser. Toggle the 2D label and radar points on a real frame. The points have no target IDs. [Projection script](https://gist.github.com/6937acc6529376e1021a599e67df62d3)

## Dataset and annotations

| Resource | Download |
|---|---|
| Camera and radar data | [Hugging Face](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/main) |
| 3D annotations | [nuScenes ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-nuscenes-velocity-v2.zip) |
| 2D annotations | [YOLO ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-2D-labels.zip) |
| R50 indexes | [Train PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_train_mingfusion_sweep.pkl) · [Validation PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_val_mingfusion_sweep.pkl) |
| Camera extrinsics | [R50 v2.0 JSON](code/configs/camera_extrinsics.json) |

The velocity-v2 ZIP includes both R50 indexes. Use the individual PKLs only if you already have the matching tables. [Data preparation](preprocessing/README.md)

## R50 validation

| Checkpoint | mAP ↑ | NDS ↑ | mATE (m) ↓ | mASE ↓ | mAOE (rad) ↓ | mAVE (m/s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| [R50 v2.0 · Epoch 32](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v2.0/srcf_uav_r50_epoch_32.pth) | **93.870%** | **0.73171** | 0.16103 | 0.03022 | 0.81041 | 0.37468 |

The [v2.0 configuration](code/configs/srcf_uav_r50_v2.py) applies updated camera extrinsics in memory. We selected epoch 32 by NDS on 3,877 validation frames. [Run evaluation](code/README.md#evaluate-r50-v20)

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

[Dataset license · CC BY 4.0](LICENSE)
