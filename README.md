# CAMP-Net
Crown Asymmetric Masking Self-Supervised Learning for Aboveground Carbon Stock Estimation Using UAV-based Multimodal Data
## Introduction

CAMP-Net is a self-supervised learning framework for aboveground carbon stock estimation in Chinese fir plantations, leveraging UAV multimodal data including RGB imagery and LiDAR-derived canopy height models (CHM). A crown-aware asymmetric masking module is proposed to learn complementary representations from visual appearance and canopy structure under scarce labeled samples. Following self-supervised pre-training, the shared encoder is fine-tuned for carbon stock regression. Experimental results demonstrate that CAMP-Net surpasses conventional machine learning approaches and existing self-supervised baselines, enabling accurate carbon stock estimation and spatial mapping for small forest plots.

## Requirements

```
python == 3.12
torch == 2.3.0
torchvision
numpy
opencv-python
scikit-learn
rasterio
pyyaml
tqdm
lightning
```

Install dependencies:

```
pip install -r requirements.t
```
