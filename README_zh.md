<h1 align="center">SRCF-UAV</h1>

<p align="center"><strong>面向无人机三维检测的稀疏雷达与相机融合</strong><br>Yiming Zhao &nbsp; · &nbsp; Zijun Gong &nbsp; · &nbsp; Yang Yang &nbsp; · &nbsp; Ying Cui</p>

<p align="center">
  <a href="https://doi.org/10.1109/ICRA57385.2026.11696672"><img alt="Paper · ICRA 2026" src="https://img.shields.io/badge/Paper-ICRA%202026-ad3847?style=flat-square" height="22"></a>
  <a href="https://huggingface.co/datasets/mingmingmo/SRCF-UAV"><img alt="Data · Hugging Face" src="https://img.shields.io/badge/Data-Hugging%20Face-ab5b18?style=flat-square" height="22"></a>
  <a href="https://github.com/zhaoyiming/SRCF-UAV/releases/tag/r50-v3.0"><img alt="Weights · R50 v3.0" src="https://img.shields.io/badge/Weights-R50%20v3.0-1f6596?style=flat-square" height="22"></a>
  <a href="https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/SRCF-UAV-demo.zip?download=true"><img alt="Demo · Radar + RGB" src="https://img.shields.io/badge/Demo-Radar%20%2B%20RGB-087e75?style=flat-square" height="22"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong> &nbsp; &nbsp; <a href="code/">模型代码</a> &nbsp;·&nbsp; <a href="code/README.md">训练与评估</a> &nbsp;·&nbsp; <a href="preprocessing/README.md">数据准备</a></p>

<p align="center">
  <a href="docs/figure-1.png"><img src="docs/figure-1.png" alt="SRCF-UAV 期刊稿的系统架构图" width="100%"></a>
</p>

<p align="center"><em>图 1 · SRCF-UAV 系统架构，取自期刊稿。</em></p>

## 数据与标注

| 资源 | 下载 |
|---|---|
| 相机与雷达数据 | [Hugging Face](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/main) |
| 三维标注 | [nuScenes ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-nuscenes-velocity-v2.zip) |
| 二维标注 | [YOLO ZIP](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/SRCF-UAV-2D-labels.zip) |
| R50 v3.0 索引 | [训练与验证 PKL、划分与核查记录](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/srcf_uav_r50_v3_indexes.zip) |
| 相机外参 | [JSON](code/configs/camera_extrinsics.json)（已写入 v3.0 索引） |

将 velocity-v2 三维标注表与 v3.0 索引配套使用。[数据准备](preprocessing/README.md)

## R50 v3.0 验证结果

训练集 12,780 条，验证集 3,877 条。两者来自同一批 18 段录制，原始图像和雷达扫描的跨集交集均为 0。每条样本使用当前帧和按近似等时距选取的三张历史帧。

| 权重 | mAP ↑ | NDS ↑ | mATE (m) ↓ | mASE ↓ | mAOE (rad) ↓ | mAVE (m/s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| [第 34 轮 · NDS 最高](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/srcf_uav_r50_epoch_34.pth) | 93.016% | **0.69570** | 0.17725 | 0.02981 | 0.95753 | 0.52926 |
| [第 28 轮 · mAP 最高](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/srcf_uav_r50_epoch_28.pth) | **93.360%** | 0.69200 | 0.17857 | 0.03131 | 0.99510 | 0.54307 |

[训练与评估](code/README.md) · [训练期间的 18 次验证](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/validation.csv) · [文件校验值](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v3.0/SHA256SUMS)

## 雷达投影演示

[![真实相机帧、二维标注框和投影到画面内的两个雷达点](docs/radar-preview.png)](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/SRCF-UAV-demo.zip?download=true)

[下载演示](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/main/SRCF-UAV-demo.zip?download=true)，解压后用浏览器打开 HTML 文件即可在真实画面上切换二维标注框和雷达点。雷达点没有目标身份标注。[投影脚本](https://gist.github.com/6937acc6529376e1021a599e67df62d3)

## 引用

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

[数据集许可协议 · CC BY 4.0](LICENSE)
