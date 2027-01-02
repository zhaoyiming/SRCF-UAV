<h1 align="center">SRCF-UAV</h1>

<p align="center"><strong>Sparse Radar-Camera Fusion for 3D UAV Detection</strong><br>Yiming Zhao &nbsp; · &nbsp; Zijun Gong &nbsp; · &nbsp; Yang Yang &nbsp; · &nbsp; Ying Cui</p>

<p align="center">
  <a href="https://doi.org/10.1109/ICRA57385.2026.11696672"><img alt="Paper · ICRA 2026" src="https://img.shields.io/badge/Paper-ICRA%202026-ad3847?style=flat-square" height="22"></a>
  <a href="https://huggingface.co/datasets/mingmingmo/SRCF-UAV"><img alt="Data · Hugging Face" src="https://img.shields.io/badge/Data-Hugging%20Face-ab5b18?style=flat-square" height="22"></a>
  <a href="https://github.com/zhaoyiming/SRCF-UAV/releases/tag/r50-v3.0"><img alt="Weights · R50 v3.0" src="https://img.shields.io/badge/Weights-R50%20v3.0-1f6596?style=flat-square" height="22"></a>
  <a href="https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/SRCF-UAV-demo.zip?download=true"><img alt="Demo · Radar + RGB" src="https://img.shields.io/badge/Demo-Radar%20%2B%20RGB-087e75?style=flat-square" height="22"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">简体中文</a> &nbsp; &nbsp; <a href="code/">Code</a> &nbsp;·&nbsp; <a href="code/README.md">Training &amp; evaluation</a> &nbsp;·&nbsp; <a href="preprocessing/README.md">Data preparation</a></p>

<p align="center">
  <a href="docs/figure-1.png"><img src="docs/figure-1.png" alt="SRCF-UAV system architecture from the journal manuscript" width="100%"></a>
</p>

<p align="center"><em>Figure 1 · SRCF-UAV architecture from the journal manuscript.</em></p>

## Dataset and annotations

| Resource | Download |
|---|---|
| Camera and radar data | [Hugging Face](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/main) |
| 3D annotations | [nuScenes ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-nuscenes-velocity-v2.zip) |
| 2D annotations | [YOLO ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-2D-labels.zip) |
| R50 v3.0 indexes | [Train and validation PKLs, split and audit](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/srcf_uav_r50_v3_indexes.zip) |
| Camera extrinsics | [JSON](code/configs/camera_extrinsics.json) · included in the v3.0 indexes |

Use the velocity-v2 annotation tables with the v3.0 indexes. [Data preparation](preprocessing/README.md)

## R50 v3.0 validation

The 12,780 training and 3,877 validation samples come from the same 18 recordings. The splits share no RGB images or radar scans. Each sample uses the current frame and three earlier frames at approximately equal time intervals.

| Checkpoint | mAP ↑ | NDS ↑ | mATE (m) ↓ | mASE ↓ | mAOE (rad) ↓ | mAVE (m/s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| [Epoch 34 · best NDS](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/srcf_uav_r50_epoch_34.pth) | 93.016% | **0.69570** | 0.17725 | 0.02981 | 0.95753 | 0.52926 |
| [Epoch 28 · best mAP](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/srcf_uav_r50_epoch_28.pth) | **93.360%** | 0.69200 | 0.17857 | 0.03131 | 0.99510 | 0.54307 |

[Training and evaluation](code/README.md) · [All 18 evaluations during training](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/validation.csv) · [Checksums](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/SHA256SUMS)

## Radar projection demo

[![RGB frame with its 2D label and two projected radar returns](docs/radar-preview.png)](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/SRCF-UAV-demo.zip?download=true)

[Download the demo](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/SRCF-UAV-demo.zip?download=true) and open the extracted HTML file in a browser. Toggle the 2D label and radar points on a real frame. The points have no target IDs. [Projection script](https://gist.github.com/6937acc6529376e1021a599e67df62d3)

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
