# 🧠 ML-AGCN: Multi-Label Adaptive Graph Convolutional Networks

[![Python 3.8](https://img.shields.io/badge/python-3.8-blue.svg)](#environment)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)](https://pytorch.org/)

> Official PyTorch implementation of our paper:  
> **[MULTI LABEL IMAGE CLASSIFICATION USING ADAPTIVE GRAPH CONVOLUTIONAL NETWORKS (ML-AGCN)](https://orbilu.uni.lu/bitstream/10993/51776/1/ML_AGCN_Camera_Ready_ICIP_2022_InderPalSingh.pdf)**  
> Inder Pal Singh, Oyebade Oyedotun, Enjie Ghorbel and Djamila Aouada  
> *IEEE ICIP 2022*  

<p align="center">
  <!-- Architecture diagram placeholder -->
  <img src="docs/arch.png" width="800" ><br>
   <em> Overall training architecture of our proposed ML-AGCN.</em>  
</p>

## 📚 Citation
- 📘 **ML‑AGCN (ICIP 2022)**
```bash
@inproceedings{singh2022multi,
  title={Multi label image classification using adaptive graph convolutional networks (ML-AGCN)},
  author={Singh, Inder Pal and Ghorbel, Enjie and Oyedotun, Oyebade and Aouada, Djamila},
  booktitle={2022 IEEE International Conference on Image Processing (ICIP)},
  pages={1806--1810},
  year={2022},
  organization={IEEE}
}
```
---

## ✨ Overview  

Most existing CNN–GCN approaches for multi-label image classification rely on a **fixed label graph** built from dataset-wide co-occurrences. This introduces three limitations:  
1. The graph is built with an **empirical threshold** that discards rare but potentially meaningful label relations.  
2. The **pre-computed adjacency matrix** is static and independent of the learning process.  
3. The GCN aggregation procedure can lead to a **loss of node feature similarity**, reducing discriminative power.  

👉 **ML-AGCN (Multi-Label Adaptive Graph Convolutional Network)** overcomes these issues by introducing **learnable, adaptive graphs**:  
- An **attention-based graph** that learns edge importance dynamically.  
- A **similarity-preserving graph** that conserves relationships between node features.  
- The original co-occurrence graph is retained but complemented with these adaptive components.  

This design enables **end-to-end learning of graph topology**, providing flexibility and robustness. Notably, **ML-AGCN achieves superior performance even with a 1-layer GCN**, outperforming deeper fixed-graph counterparts while reducing model complexity.  

<p align="center">  
  <img src="docs/graphs.png" width="500"><br>
  <em>Fig. 1: (a) Traditional fixed graph discards edges via thresholding (0.1); (b) ML-AGCN introduces adaptive, learnable graphs without thresholding.</em>  
</p>  

---

## 📦 Repository Structure

```
├── train.py                  # training file for COCO or VG
├── validate.py               # inference file for COCO or VG
├── src/                      # (Required) helper functions, models, losses, dataloaders
│   ├── helper_functions/
│   ├── models/
│   └── loss_functions/
├── data/                     # Graph files + node features (PCA) per dataset
│   ├── coco/
│   │   ├── coco_adj.pkl
│   │   └── node_features_COCO_PCA.pkl
│   └── vg/
│       ├── vg_adj.pkl
│       └── node_features_VG_PCA.pkl
└── docs/
    └── figs/                 # Figures for README
```

## 🧰 Environment / Setup

Use a lightweight Python venv:

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
```

Install PyTorch that matches your CUDA (pick one):

```bash
# CUDA 12.1
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.3.1 torchvision==0.18.1
# CUDA 11.8
# pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.3.1 torchvision==0.18.1
# CPU only
# pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1 torchvision==0.18.1
```

Then the rest (Python 3.8-friendly pins):

```bash
pip install numpy==1.24.4 pandas==2.0.3 scikit-learn==1.3.2 \
            pillow==10.4.0 matplotlib==3.7.5 tqdm==4.66.4 \
            opencv-python==4.10.0.84 cython>=0.29.36 \
            "pycocotools>=2.0.7; sys_platform != 'win32'" \
            "pycocotools-windows>=2.0.0.2; sys_platform == 'win32'"
```

> **InPlaceABN** (optional, for TResNet variants using it) compiles a CUDA extension and needs a CUDA toolkit (`nvcc`):
>
> ```bash
> export TORCH_CUDA_ARCH_LIST="8.6"   # e.g., 7.5=T4/2080Ti, 8.0=A100, 8.6=RTX30xx, 8.9=RTX40xx
> pip install -vvv git+https://github.com/mapillary/inplace_abn.git
> ```

---

## 🗂️ Datasets

### MS-COCO 2014

```bash
bash scripts/get_coco2014.sh /path/to/datasets
```

---

### VG Images (for VG-500)

```bash
bash scripts/get_vg_images.sh /path/to/datasets
```


---

### Expected Layout

```
/data/
├─ MSCOCO_2014/
│  └─ coco/
│     ├─ train2014/
│     ├─ val2014/
│     └─ annotations/
└─ VG/
   └─ VG_100K/
```

## 🗂️ Data Format

ML‑AGCN expects **three types of inputs per dataset**:

1. **Graph files** (label graph / adjacency):
   - `data/coco/coco_adj.pkl`
   - `data/vg/vg_adj.pkl`

2. **Node features** (label embeddings, typically PCA‑reduced):
   - `data/coco/node_features_COCO_PCA.pkl`
   - `data/vg/node_features_VG_PCA.pkl`

> 📌 **Embeddings**: When using image‑based embeddings derived from **IML‑GCN**, please **cite IML‑GCN**.

3. **No. of AGCN layers** (choose between the two using `model-name`):
   - `tresnet_m_2agcn`
   - `tresnet_m_1agcn`
---

## 🎯 Training & Validation

This section covers **ready-to-use pretrained checkpoints** for COCO and VG-500, and how to **train your own models** starting from **ImageNet-21K TResNet** weights.
We provide a **single entry‑point** to run **train/val** for **COCO** or **VG**.
---

### ✅ Pretrained Checkpoints (ours)

| Dataset | #Classes | # AGCN layers | mAP (val) | Checkpoint |
|--------:|---------:|------------|:---------:|:-----------|
| **MS-COCO 2014** | 80  | 2-layers | **86.9** | [Download COCO ckpt](https://drive.google.com/file/d/1TRF5-_RHna4NKr0JcPwwKRUAv0cgqRNj/view?usp=sharing) |
| **MS-COCO 2014** | 80  | 1-layer | **86.6** | [Download COCO ckpt](https://drive.google.com/file/d/1Y5yn1gyjsROv31cKbDQreON2XJwmJlHT/view?usp=sharing) |
| **VG-500**       | 500 | 2-layers | **37.1** | [Download VG ckpt](https://drive.google.com/file/d/1bAfezAoDnmkbMSevVAIjeCsKp8GNGmuU/view?usp=sharing)     |
| **VG-500**       | 500 | 1-layer | **37.9** | [Download VG ckpt](https://drive.google.com/file/d/1e_KtOmXyELMDPNLeH3PO7Z_hQF747N2h/view?usp=sharing)     |

### 🔍 Evaluate the pretrained models


```cash
# Validate on COCO
python validate.py --dataset coco --data /path/to/mscoco   --graph-path data/coco/coco_adj.pkl   --feature-path data/coco/node_features_COCO_PCA.pkl   --model-path ./models/coco/COCO_trained.ckpt


# Validate on VG
python validate.py --dataset vg --data /path/to/visual_genome   --graph-path data/vg/vg_adj.pkl   --feature-path data/vg/node_features_VG_PCA.pkl   --model-path ./models/vg/VG_trained.ckpt
```
## 🚀 Train Your Own (from TResNet ImageNet-21K)

1) **⬇️Download TResNet ImageNet-21K weights** from the official TResNet repository:  
   - Repo: <https://github.com/Alibaba-MIIL/TResNet>  
   - Example file name used in our scripts: `tresnet_m_miil_21k.pth`  
   - Place it somewhere accessible, e.g. `./data/pre_trained/tresnet_m_miil_21k.pth`.

2) **🧩Prepare ML-AGCN artifacts** (as in the paper):  
   - Label co-occurrence graph (`*_adj.pkl`)  
   - PCA-reduced image-feature node embeddings (`node_features_*.pkl`)
   - No of layers in the AGCN setting (`tresnet_m_2agcn` or `tresnet_m_1agcn`)

3) **🏋️Train**


```bash
# Train on COCO
python train.py --dataset coco  --data /path/to/mscoco   --graph-path data/coco/coco_adj.pkl   --feature-path data/coco/node_features_COCO_PCA.pkl  --model-name tresnet_m_2agcn --save-path ./models/coco/

# Train on VG
python train.py --dataset vg  --data /path/to/visual_genome   --graph-path data/vg/vg_adj.pkl   --feature-path data/vg/node_features_VG_PCA.pkl  --model-name tresnet_m_2agcn  --save-path ./models/vg/

```


## 🧪 Training & Evaluation Details

- **Backbone**: TResNet (or your customized feature extractor in `tresnet.py`)
- **Head**: Adaptive GCN-based (with either one `(tresnetm_m_1agcn)` or two `(tresnetm_m_2agcn)` layers in `tresnet.py`)
- **Loss**: [Asymmetric Loss (ASL)](https://openaccess.thecvf.com/content/ICCV2021/papers/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.pdf) for multi‑label classification
- **EMA**: Model EMA used during training
- **Mixed precision**: Enabled via `torch.cuda.amp`

<p align="center">
  <!-- Results table placeholder -->
  <img src="docs/results_coco.png" width="650" alt="Results table placeholder">
</p>

<p align="center">
  <!-- Qualitative results placeholder -->
  <img src="docs/results_vg.png" width="400" alt="Qualitative results placeholder">
</p>

---

## 🙌 Acknowledgement & Resources
>This work was funded by the **Luxembourg National Research Fund (FNR)**, under the project reference **BRIDGES2020/IS/14755859/MEETA/Aouada**.  

We thank the authors of the following works that inspired and supported our research:  

- **ASL (ICCV 2021, Ridnik et al.):** 📄 [Paper](https://openaccess.thecvf.com/content/ICCV2021/html/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.html) · 💻 [Code](https://github.com/Alibaba-MIIL/ASL)  
- **ML-GCN (CVPR 2019, Chen et al.):** 📄 [Paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Chen_Multi-Label_Image_Recognition_With_Graph_Convolutional_Networks_CVPR_2019_paper.pdf) · 💻 [Code](https://github.com/chenzhao-zju/ML-GCN)  
- **TResNet (WACV 2021, Ridnik et al.):** 📄 [Paper](https://openaccess.thecvf.com/content/WACV2021/html/Ridnik_TResNet_High_Performance_GPU-Dedicated_Architecture_WACV_2021_paper.html)  


### 📝 Our Related Work
We also build upon our previous contributions in multi-label image classification:  

- **IML-GCN (AAAI 2022, Singh et al.):** 📄 [Paper](https://orbilu.uni.lu/bitstream/10993/49421/1/AAAI_IML_GCN__Camera_ready_.pdf) · 💻 [Code](https://gitlab.com/uniluxembourg/snt/cvi2/phd/inder/iml-gcn)  


## License
This software is ©University of Luxembourg and is licensed under the Apache 2.0 license. See LICENSE.txt

---
