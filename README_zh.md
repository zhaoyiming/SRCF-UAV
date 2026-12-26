<h1 align="center">SRCF-UAV</h1>

<p align="center"><strong>面向无人机三维检测的稀疏雷达与相机融合</strong><br>Yiming Zhao &nbsp; · &nbsp; Zijun Gong &nbsp; · &nbsp; Yang Yang &nbsp; · &nbsp; Ying Cui</p>

<p align="center">
  <a href="https://doi.org/10.1109/ICRA57385.2026.11696672"><img alt="Paper · ICRA 2026" src="https://img.shields.io/badge/Paper-ICRA%202026-ad3847?style=flat-square" height="22"></a>
  <a href="https://huggingface.co/datasets/mingmingmo/SRCF-UAV"><img alt="Data · Hugging Face" src="https://img.shields.io/badge/Data-Hugging%20Face-ab5b18?style=flat-square" height="22"></a>
  <a href="https://github.com/zhaoyiming/SRCF-UAV/releases/tag/r50-v2.0"><img alt="Weights · R50 v2.0" src="https://img.shields.io/badge/Weights-R50%20v2.0-1f6596?style=flat-square" height="22"></a>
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
| R50 索引 | [训练集 PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_train_mingfusion_sweep.pkl) · [验证集 PKL](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/resolve/ffb6791b9bd496ee508ba77fd8330aa77398b003/annotations/velocity-v2/nuscenes_infos_val_mingfusion_sweep.pkl) |
| 相机外参 | [R50 v2.0 JSON](code/configs/camera_extrinsics.json) |

velocity-v2 压缩包已包含两份 R50 索引。已有配套标注表时，可单独下载 PKL。[数据准备](preprocessing/README.md)

## R50 验证结果

| 权重 | mAP ↑ | NDS ↑ | mATE (m) ↓ | mASE ↓ | mAOE (rad) ↓ | mAVE (m/s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| [R50 v2.0 · 第 32 轮](https://github.com/zhaoyiming/SRCF-UAV/releases/download/r50-v2.0/srcf_uav_r50_epoch_32.pth) | **93.870%** | **0.73171** | 0.16103 | 0.03022 | 0.81041 | 0.37468 |

[v2.0 配置](code/configs/srcf_uav_r50_v2.py)在内存中应用更新后的相机外参。第 32 轮在 3,877 帧验证集上的 NDS 最高。[运行评估](code/README.md#evaluate-r50-v20)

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
