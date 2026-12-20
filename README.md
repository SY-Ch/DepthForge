<div align="center">

<h2>Stronger, Steadier & Superior: Geometric Consistency in Depth VFM Forges<br>Domain Generalized Semantic Segmentation</h2>

**Siyu Chen**, **Ting Han**, **Changshe Zhang**, **Xin Luo**, **Meiliu Wu**, **Guorong Cai**, **Jinhe Su**

***IEEE/CVF International Conference on Computer Vision (ICCV), 2025***

[![ICCV 2025](https://img.shields.io/badge/ICCV-2025-4b44ce.svg)](https://openaccess.thecvf.com/content/ICCV2025/html/Chen_Stronger_Steadier__Superior_Geometric_Consistency_in_Depth_VFM_Forges_ICCV_2025_paper.html)
[![Paper PDF](https://img.shields.io/badge/CVF-Paper%20PDF-b31b1b.svg)](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_Stronger_Steadier__Superior_Geometric_Consistency_in_Depth_VFM_Forges_ICCV_2025_paper.pdf)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-Google%20Drive-4285F4.svg)](https://drive.google.com/drive/folders/1s3o3ZHi5jEZggDze8KX2g0G96CD8H8p5?usp=sharing)
[![Release](https://img.shields.io/badge/Checkpoints-GitHub%20Release-181717.svg)](https://github.com/SY-Ch/DepthForge/releases/tag/v1.0.0)

</div>

---

## News
- **[2026-12]** Released the complete self-contained implementation (built-in `Depth-Anything-V2`), evaluation/visualization tools, and verified `Cityscapes` / `GTA5` checkpoints on [Google Drive](https://drive.google.com/drive/folders/1s3o3ZHi5jEZggDze8KX2g0G96CD8H8p5?usp=sharing) and [GitHub Releases](https://github.com/SY-Ch/DepthForge/releases/tag/v1.0.0).
- **[2025-06]** **DepthForge** is accepted to **ICCV 2025**.

<p align="center">
  <img src="assets/framework.png" alt="DepthForge Framework" width="95%"/>
</p>

---

## Highlights

- **Zero Submodule Hassle**: Built-in `Depth-Anything-V2` integration with automatic patch/positional embedding adaptation (`512x512` and `1024x1024` out-of-the-box).
- **Lightweight PEFT Checkpoints**: Only `2.99M` trainable parameters in the backbone (`27.91M` total trainable parameters with the `DQCM` Mask2Former head; `~107 MB` per checkpoint).
- **Unified Evaluation**: Single commands reproduce both `Cityscapes -> ACDC + BDD100K + Mapillary + GTA5` (Tables 1 & 2) and `GTA5 -> Cityscapes + BDD100K + Mapillary` (Table 3).

---

## Model Zoo & Benchmark Results

All released checkpoints use **DINOv2-Large + Depth Anything V2-Large** (`512x512` training crop) and store only the trainable PEFT adapter (`backbone.depthforge.*`) and segmentation head (`decode_head.*`) weights (`~107 MB` each).

### 1. Cityscapes Source (`Cityscapes -> ACDC + BDD100K + Mapillary + GTA5`, Tables 1 & 2)

| Checkpoint | Protocol | Snow | Night | Fog | Rain | ACDC Mean | BDD100K | Mapillary | GTA5 | 7-Domain Mean | Download |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ICCV'25 Paper | Paper Reference | 75.40 | 60.40 | 81.20 | 75.40 | 73.10 | 66.19 | 75.93 | 67.24 | 71.68 | Reference |
| `depthforge_cityscapes.pth` | Single-Scale | 74.80 | 60.17 | 81.46 | 74.92 | 72.84 | 66.05 | 71.92 | 65.50 | 70.69 | [Google Drive](https://drive.google.com/drive/folders/1s3o3ZHi5jEZggDze8KX2g0G96CD8H8p5?usp=sharing) / [Release](https://github.com/SY-Ch/DepthForge/releases/download/v1.0.0/depthforge_cityscapes.pth) |
| `depthforge_cityscapes.pth` | Multi-Scale (`--tta`) | **76.19** | **61.56** | **82.76** | **76.26** | **74.19** | **66.51** | **74.83** | **65.54** | **71.95** | [Google Drive](https://drive.google.com/drive/folders/1s3o3ZHi5jEZggDze8KX2g0G96CD8H8p5?usp=sharing) / [Release](https://github.com/SY-Ch/DepthForge/releases/download/v1.0.0/depthforge_cityscapes.pth) |

### 2. GTA5 Source (`GTA5 -> Cityscapes + BDD100K + Mapillary`, Table 3)

| Checkpoint | Protocol | Cityscapes | BDD100K | Mapillary | 3-Domain Mean | Download |
| --- | --- | --- | --- | --- | --- | --- |
| ICCV'25 Paper | Paper Reference | 69.04 | 62.82 | 69.22 | 67.03 | Reference |
| `depthforge_gta5.pth` | Single-Scale | 67.30 | 61.20 | 65.74 | 64.75 | [Google Drive](https://drive.google.com/drive/folders/1s3o3ZHi5jEZggDze8KX2g0G96CD8H8p5?usp=sharing) / [Release](https://github.com/SY-Ch/DepthForge/releases/download/v1.0.0/depthforge_gta5.pth) |
| `depthforge_gta5.pth` | Multi-Scale (`--tta`) | **70.48** | **62.45** | **69.51** | **67.48** | [Google Drive](https://drive.google.com/drive/folders/1s3o3ZHi5jEZggDze8KX2g0G96CD8H8p5?usp=sharing) / [Release](https://github.com/SY-Ch/DepthForge/releases/download/v1.0.0/depthforge_gta5.pth) |

<details>
<summary><b>SHA-256 Checksums (click to expand)</b></summary>

- `depthforge_cityscapes.pth`: `1ecd8c9e0f17c2c592c43a348d0c98525fe1e33ac574b50d96377b88f49e9bfe`
- `depthforge_gta5.pth`: `b94b1fa60691a8c7ce8037be8f5c0c9f8dec91cc25a8ffab600c4ed38115caf3`

</details>

---

## Installation & Environment Setup

Clone the repository:

```bash
git clone https://github.com/SY-Ch/DepthForge.git
cd DepthForge
```

Create the environment and install dependencies:

```bash
conda create -n depthforge python=3.11 -y
conda activate depthforge

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.1.0"
pip install mmsegmentation mmdet
pip install xformers  # optional for DINOv2 memory-efficient attention
pip install -r requirements.txt
pip install future tensorboard
```

---

## Dataset Preparation

Convert the datasets to Cityscapes `labelTrainIds` format:

```bash
mkdir -p data
# Convert GTA5 dataset (also generates rare-class statistics for RCS)
python tools/convert_datasets/gta.py data/gta
# Prepare Cityscapes dataset
python tools/convert_datasets/cityscapes.py data/cityscapes
# Convert Mapillary Vistas labels to Cityscapes 19-class trainIds
python tools/convert_datasets/mapillary2cityscape.py data/mapillary data/mapillary/cityscapes_trainIdLabel --train_id
# Resize Mapillary validation images (half resolution)
python tools/convert_datasets/mapillary_resize.py data/mapillary/validation/images data/mapillary/cityscapes_trainIdLabel/val/label data/mapillary/half/val_img data/mapillary/half/val_label
```

Expected directory layout:

```text
DepthForge
├── checkpoints
│   ├── dinov2_vitl14_pretrain.pth
│   ├── depth_anything_v2_vitl.pth
│   ├── dinov2_converted_depth.pth
│   ├── depthforge_cityscapes.pth
│   └── depthforge_gta5.pth
├── data
│   ├── cityscapes
│   │   ├── leftImg8bit/{train,val}
│   │   └── gtFine/{train,val}
│   ├── bdd100k
│   │   ├── images/10k/{train,val}
│   │   └── labels/sem_seg/masks/{train,val}
│   ├── mapillary
│   │   ├── training
│   │   ├── cityscapes_trainIdLabel
│   │   └── half/{val_img,val_label}
│   ├── gta
│   │   ├── images
│   │   ├── labels
│   │   ├── sample_class_stats.json
│   │   └── samples_with_class.json
│   └── acdc
│       ├── gt/{fog,night,rain,snow}
│       └── rgb_anon/{fog,night,rain,snow}
└── ...
```

---

## Foundation Backbone Preparation

1. Download **DINOv2 ViT-L/14** (`dinov2_vitl14_pretrain.pth`) from [Meta DINOv2](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth).
2. Download **Depth Anything V2 ViT-L** (`depth_anything_v2_vitl.pth`) from [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2).
3. Place both files under `checkpoints/` and convert them to `16x16` patch size (`512x512` default):

```bash
python tools/convert_models/convert_dinov2_depth.py \
  checkpoints/dinov2_vitl14_pretrain.pth \
  checkpoints/depth_anything_v2_vitl.pth \
  checkpoints/dinov2_converted_depth.pth
```

Optional (`1024x1024` resolution):

```bash
python tools/convert_models/convert_dinov2_depth.py \
  checkpoints/dinov2_vitl14_pretrain.pth \
  checkpoints/depth_anything_v2_vitl.pth \
  checkpoints/dinov2_converted_depth_1024x1024.pth \
  --height 1024 --width 1024
```

---

## Evaluation

Evaluate trained checkpoints (the frozen backbone `checkpoints/dinov2_converted_depth.pth` is loaded automatically):

- **Cityscapes -> ACDC (Snow, Night, Fog, Rain) + BDD100K + Mapillary + GTA5 (Tables 1 & 2):**

```bash
# Multi-GPU evaluation (with multi-scale + flip TTA)
bash tools/dist_test.sh \
  configs/dinov2/depthforge_dinov2_mask2former_512x512_bs1x4_citys.py \
  checkpoints/depthforge_cityscapes.pth 4 --tta

# Single-GPU single-scale evaluation
python tools/test.py \
  configs/dinov2/depthforge_dinov2_mask2former_512x512_bs1x4_citys.py \
  checkpoints/depthforge_cityscapes.pth
```

- **GTA5 -> Cityscapes + BDD100K + Mapillary (Table 3):**

```bash
# Multi-GPU evaluation (with multi-scale + flip TTA)
bash tools/dist_test.sh \
  configs/dinov2/depthforge_dinov2_mask2former_512x512_bs1x4.py \
  checkpoints/depthforge_gta5.pth 4 --tta

# Single-GPU single-scale evaluation
python tools/test.py \
  configs/dinov2/depthforge_dinov2_mask2former_512x512_bs1x4.py \
  checkpoints/depthforge_gta5.pth
```

---

## Training

- **Train on Cityscapes (2 GPUs, effective batch size 8):**

```bash
bash tools/dist_train.sh \
  configs/dinov2/depthforge_dinov2_mask2former_512x512_bs1x4_citys.py 2
```

- **Train on GTA5 (2 GPUs, effective batch size 8, with Rare-Class Sampling):**

```bash
bash tools/dist_train.sh \
  configs/dinov2/depthforge_dinov2_mask2former_512x512_bs1x4.py 2
```

For single-GPU training:

```bash
python tools/train.py configs/dinov2/depthforge_dinov2_mask2former_512x512_bs1x4_citys.py
```

---

## Visualization & Video Inference

```bash
# Image / directory visualization
python tools/visualize.py \
  configs/dinov2/depthforge_dinov2_mask2former_512x512_bs1x4_citys.py \
  checkpoints/depthforge_cityscapes.pth \
  data/acdc/rgb_anon/night/val \
  --save_dir work_dirs/vis_night

# Video inference
python tools/inference_video.py \
  demo.mp4 \
  configs/dinov2/depthforge_dinov2_mask2former_512x512_bs1x4_citys.py \
  checkpoints/depthforge_cityscapes.pth \
  --output-file work_dirs/demo_fusion.mp4
```

---

## Citation

```bibtex
@inproceedings{chen2025depthforge,
  title={Stronger, Steadier \& Superior: Geometric Consistency in Depth VFM Forges Domain Generalized Semantic Segmentation},
  author={Chen, Siyu and Han, Ting and Zhang, Changshe and Luo, Xin and Wu, Meiliu and Cai, Guorong and Su, Jinhe},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={8285--8295},
  year={2025}
}
```

## Acknowledgment

Our implementation builds upon [MMSegmentation](https://github.com/open-mmlab/mmsegmentation), [Rein](https://github.com/w1oves/Rein), [DINOv2](https://github.com/facebookresearch/dinov2), and [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). We thank the authors for their open-source contributions.
