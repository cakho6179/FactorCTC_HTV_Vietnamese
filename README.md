# FactorCTC: Morphological Decomposition with Multi-Scale Gated Semantic Fusion for Vietnamese Handwritten Text Recognition

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://www.python.org/)

Official open-source PyTorch implementation of **FactorCTC-GSF**, an end-to-end architecture for Vietnamese Handwritten Text Recognition (HTR) that tackles long-tail class imbalance and tiny diacritic erasure through parallel morphological decomposition and Gated Semantic Fusion.

---

## 📌 Architecture Overview

```
Input Line Image (1 × 64 × W)
        │
        ▼
   ResNet-18 Backbone (Preserves vertical spatial dimensions)
        │
        ├──► Shallow Features (F_shallow, H/4, W/4) ────────────┐ (Multi-Scale Routing)
        │                                                        │
        ▼                                                        ▼
Conformer Encoder (Deep Context, S_conf) ───────────► Concat [S_conf; S_shallow]
        │                                                        │
        ├──► Base Head (P_base)                                  ├──► Tone Head (P_tone)
        │                                                        └──► Modifier Head (P_mod)
        │                                                                 │
        └───────────────────────────────┬─────────────────────────────────┘
                                        ▼
                        Gated Semantic Fusion (GSF) Gate (Forward Pass Only)
                                        │
                                        ▼
                        Full-Character CTC Head (P_full)
```

### Key Technical Contributions:
1. **Morphological Decomposition**: Collapses full character vocabulary (~160 classes) into 3 orthogonal component vocabularies: Base ($\le 76$), Tone ($6$), and Modifier ($5$).
2. **Multi-Scale Feature Routing**: Routes shallow, high-resolution CNN feature maps directly to Tone and Modifier heads to prevent sub-pixel diacritic erasure.
3. **Gated Semantic Fusion (GSF)**: Projects factored probability distributions into a soft channel-attention gate on the forward pass only, resolving multi-task gradient interference.

---

## 🛠️ Repository Structure

```
FactorCTC_HTV_Vietnamese/
├── config.py             # Centralized hyperparameter & path configurations
├── train.py              # Full production training pipeline
├── evaluate.py           # Standalone benchmark evaluation script
├── predict.py            # Single-image inference pipeline
├── requirements.txt      # Required dependencies
├── data/
│   ├── decomposer.py     # Vietnamese Unicode decomposer & recomposer
│   ├── label_converter.py# Multi-head CTC label converter
│   └── dataset.py        # HTRDataset & dynamic padding DataLoaders
├── models/
│   ├── backbone.py       # ResNet-18 feature extractor
│   ├── conformer.py      # Conformer temporal encoder blocks
│   ├── gsf_module.py     # Gated Semantic Fusion (GSF) module
│   └── factor_ctc.py     # End-to-end FactorCTC-GSF model
└── utils/
    ├── losses.py         # MultiTaskFactorLoss (CTC + Alignment)
    └── metrics.py        # CER, WER, and D-CER evaluation metrics
```

---

## 🚀 Quick Start

### 1. Installation
```bash
git clone https://github.com/your-username/FactorCTC_HTV_Vietnamese.git
cd FactorCTC_HTV_Vietnamese
pip install -r requirements.txt
```

### 2. Training
To train FactorCTC-GSF on your dataset (e.g. VNOnDB or Viet-Handwriting-OCR-v2):
```bash
python train.py \
    --train_csv /path/to/train.csv \
    --val_csv /path/to/val.csv \
    --test_csv /path/to/test.csv \
    --img_dir /path/to/images/ \
    --epochs 100 \
    --batch_size 32 \
    --lr 1e-3
```

### 3. Evaluation
Evaluate a trained model checkpoint on the test set:
```bash
python evaluate.py \
    --checkpoint ./outputs/best_factorctc_gsf_vnondb.pth \
    --test_csv /path/to/test.csv \
    --img_dir /path/to/images/
```

### 4. Single Line Inference
Predict text from a line image:
```bash
python predict.py \
    --image /path/to/sample_line.png \
    --checkpoint ./outputs/best_factorctc_gsf_vnondb.pth
```

---

## 📊 Performance Benchmark (VNOnDB Test Set)

| Method | Parameters | CER (%) $\downarrow$ | WER (%) $\downarrow$ | D-CER (%) $\downarrow$ |
|---|---:|---:|---:|---:|
| CNN + BLSTM + CTC (Baseline) | 8.3M | 10.53 | 29.10 | 18.20 |
| GFCN (Kang et al., 2021) | 1.4M | 8.40 | 24.20 | -- |
| OrigamiNet (Yousef et al., 2020) | 39.1M | 7.60 | 22.60 | -- |
| ResNet-18 + Conformer (Flat CTC) | 16.6M | 6.72 | 19.59 | 13.67 |
| **FactorCTC-GSF (Ours)** | **16.6M** | **6.27** | **18.67** | **22.95** |

---

## 📜 Citation
If you find this codebase or research useful in your work, please cite:
```bibtex
@inproceedings{factorctc2026,
  title={FactorCTC: Morphological Decomposition with Multi-Scale Gated Semantic Fusion for Vietnamese Handwritten Text Recognition},
  author={Nguyen, Van Son and Luc, The Duong and Nguyen, Quang Minh and Lam, Ng and Duong, Anh Vu},
  booktitle={Proceedings of the International Conference on Artificial Intelligence and Applications (ICAIIA)},
  year={2026}
}
```

---

## 📄 License
This project is released under the [MIT License](LICENSE).
