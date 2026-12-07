# MFP-TDA: Pure Topological 2D Image Classification via Multi-Filtration Cubical Persistent Homology

[![CI](https://img.shields.io/badge/tests-15%20passed-brightgreen)](#quick-setup)
[![Target Venue](https://img.shields.io/badge/target-Elsevier%20Pattern%20Recognition-blue)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A mathematically grounded, **100% box-free and convolution-free** 2D image classification framework built over cubical complexes $\mathcal{K}(\Omega_h)$ without CNN, Vision Transformer, or Superpixel GNN backbones.

---

## Core Architecture

1. **Bidirectional Intensity Filtration ($F_{\text{int}}^\pm$):** Sublevel and superlevel cubical filtrations capturing dark cavities and bright foreground masses (plus opponent chromatic channels for RGB).
2. **Soft-Masked Directional PHT ($F_{\text{dir}}$):** $K$-angle height sweeps with smooth sigmoid support ($L_s = \beta/4$) and 1D DFT angular magnitude pooling for discrete $SO(2)$ rotation invariance.
3. **Regularized Structure-Tensor Coherence ($F_{\text{curv}}$):** Smoothed differential coherence $\kappa_{\rho,\varepsilon}(x)$ isolating spiculations, fibers, and micro-defects independently of brightness.
4. **Radon-Sliced Coupled Filtrations ($F_{\text{coupled},\lambda}$):** Affine rays $\lambda \in \{0.25, 0.50, 0.75\}$ binding local intensity to curvature in $O(N \log N)$ per slice.
5. **Lightweight Topological Heads:** Zero-backpropagation Fréchet prototypes (**TPMC**), calibrated prototype memory (**TPMC++**), and a `<50K`-parameter **Sparse Topological MLP** (`SparseMLP`).

---

## Empirical Benchmark Summary (7 Cross-Domain Datasets)

All experiments use leakage-verified SHA-256 deduplication and 5-fold stratified cross-validation across 5 seeds (`n=800` max samples per dataset, resized to $64\times 64$).

### Regime A: Full-Data 5-Fold Stratified CV (Macro-AUROC $\pm$ std)

| Method | Breast | Derma | EuroSAT | F-MNIST | Path | Pneumo | Retina | Avg Params | Friedman Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MFP-TDA (RBF-SVM)** | 0.833±0.052 | **0.820**±0.030 | 0.942±0.009 | 0.925±0.009 | **0.945**±0.010 | 0.956±0.015 | **0.731**±0.019 | 2,432,468 | **2.00 (#1)** |
| **ResNet-18** | 0.815±0.065 | 0.724±0.048 | **0.945**±0.004 | 0.972±0.006 | 0.903±0.013 | **0.982**±0.011 | 0.705±0.039 | 11,179,810 | 3.14 (#2) |
| **ViT-Tiny** | 0.692±0.063 | 0.759±0.015 | 0.905±0.016 | 0.900±0.014 | 0.904±0.015 | 0.928±0.018 | 0.727±0.013 | 2,720,537 | 4.57 (#3) |
| **HOG-SVM** | **0.840**±0.036 | 0.649±0.046 | 0.899±0.010 | **0.986**±0.004 | 0.787±0.016 | **0.982**±0.008 | 0.710±0.021 | 1,007,032 | 4.71 (#4) |
| **MFP-TDA (SparseMLP)** | 0.826±0.041 | 0.659±0.049 | 0.927±0.008 | 0.908±0.013 | 0.904±0.008 | 0.960±0.013 | 0.628±0.022 | **33,378** | 4.71 (#4) |
| **LBP-RF** | 0.731±0.046 | 0.697±0.042 | 0.931±0.009 | 0.889±0.013 | 0.886±0.013 | 0.897±0.025 | 0.646±0.022 | 58,162 | 6.29 (#6) |
| **MFP-TDA (TPMC)** | 0.752±0.044 | 0.750±0.024 | 0.916±0.011 | 0.734±0.026 | 0.869±0.017 | 0.908±0.029 | 0.661±0.025 | 121,691 | 6.29 (#6) |
| **MFP-TDA (TPMC++)** | 0.764±0.045 | 0.737±0.037 | 0.896±0.010 | 0.759±0.022 | 0.850±0.020 | 0.955±0.017 | 0.627±0.024 | 121,691 | 7.00 (#8) |
| **SLIC-GAT** | 0.667±0.043 | 0.725±0.034 | 0.847±0.019 | 0.830±0.016 | 0.785±0.032 | 0.880±0.036 | 0.682±0.029 | 1,858 | 8.43 (#9) |
| **Single-TDA** | 0.725±0.058 | 0.558±0.060 | 0.901±0.011 | 0.694±0.019 | 0.851±0.018 | 0.863±0.020 | 0.575±0.032 | 3,078 | 9.29 (#10) |
| **WECT** | 0.681±0.045 | 0.586±0.037 | 0.806±0.016 | 0.836±0.021 | 0.771±0.015 | 0.908±0.022 | 0.574±0.033 | 1,775 | 9.57 (#11) |
| **MobileNetV3** | 0.509±0.009 | 0.537±0.083 | 0.506±0.023 | 0.583±0.098 | 0.526±0.074 | 0.499±0.029 | 0.485±0.045 | 1,524,445 | 12.00 (#12) |

*Global Friedman test across 7 datasets: $\chi_F^2 = 50.143$, $p = 5.9 \times 10^{-7}$, Nemenyi $\text{CD} = 6.298$.*

### Regime B: Few-Shot Label Scarcity (Mean AUROC Across 7 Datasets)

| Method | $k=5$ shots/class | $k=10$ shots/class | $k=20$ shots/class | $k=50$ shots/class |
| :--- | :---: | :---: | :---: | :---: |
| **MFP-TDA (TPMC)** | **0.730** | 0.746 | 0.777 | 0.791 |
| **MFP-TDA (SparseMLP)** | 0.726 | **0.765** | **0.778** | 0.796 |
| **MFP-TDA (TPMC++)** | 0.724 | 0.747 | 0.764 | 0.779 |
| **WECT** | 0.692 | 0.720 | 0.731 | 0.739 |
| **ResNet-18** | 0.665 | 0.694 | 0.727 | 0.788 |
| **ViT-Tiny** | 0.664 | 0.686 | 0.729 | 0.764 |
| **Single-TDA** | 0.654 | 0.699 | 0.721 | 0.727 |
| **HOG-SVM** | 0.439 | 0.663 | 0.638 | **0.810** |

### Regime C: Zero-Shot Distribution-Shift Robustness (Mean AURC Across 7 Datasets)

| Method | Gaussian | Rician | Speckle | Elastic | Rotation | Salt&Pepper | Mean AURC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ViT-Tiny** | **0.823** | **0.821** | **0.825** | 0.835 | 0.821 | **0.820** | **0.824** |
| **ResNet-18** | 0.770 | 0.797 | 0.767 | **0.858** | **0.831** | 0.720 | 0.790 |
| **MFP-TDA (TPMC)** | 0.758 | 0.769 | 0.758 | 0.804 | 0.799 | 0.726 | 0.769 |
| **MFP-TDA (TPMC++)** | 0.738 | 0.756 | 0.744 | 0.792 | 0.777 | 0.674 | 0.747 |
| **MFP-TDA (SparseMLP)** | 0.698 | 0.724 | 0.706 | 0.821 | 0.791 | 0.599 | 0.723 |
| **HOG-SVM** | 0.656 | 0.666 | 0.707 | 0.839 | 0.742 | 0.700 | 0.718 |
| **WECT** | 0.569 | 0.577 | 0.572 | 0.744 | 0.719 | 0.564 | 0.624 |
| **Single-TDA** | 0.550 | 0.570 | 0.565 | 0.735 | 0.726 | 0.515 | 0.610 |

### Regime D: Efficiency, Runtime & Zero-Shot $H_0/H_1$ Localization

- **CPU Runtime (mean across 7 datasets, 10-core CPU):**
  - Cubical multi-filtration feature extraction (800 images): **12.93s** (~16.2 ms/image).
  - Classifier fit & inference: **TPMC** trains in **0.166s** (`0.140 ms/img`), **RBF-SVM** in **2.454s** (`0.187 ms/img`), and **SparseMLP** in **3.033s** (`0.627 ms/img`) — compared to **47.400s** (`1.630 ms/img`) for **ResNet-18** and **64.526s** (`2.407 ms/img`) for **ViT-Tiny**.
- **Unsupervised Lesion Localization (`results/localization.json`, 80 phantoms, `top_k=3`, mask area `13.48%`):**
  - `int_super` combined top-$k$ hit rate: **1.000** ($H_0$ top-$k$: `1.000`, $H_1$ ring top-$k$: `0.950`)
  - `coupled_super_01` combined top-$k$ hit rate: **1.000** ($H_0$ top-$k$: `0.988`, $H_1$ ring top-$k$: `0.888`)
  - `curv_super` combined top-$k$ hit rate: **0.925**
  - Baselines: Random uniform **0.325**, Center spatial prior **0.288**

### Supplementary: SWK-SVM & ImageNet-Pretrained Hybrid (5-Fold AUROC / Acc)

| Method | Breast | Derma | Pneumo | Retina |
| :--- | :---: | :---: | :---: | :---: |
| **SWK-SVM** | 0.808 / 0.783 | 0.747 / 0.680 | 0.958 / 0.895 | 0.654 / 0.480 |
| **MFP-TDA (TPMC++)** | 0.764 / 0.674 | 0.737 / 0.437 | 0.955 / 0.880 | 0.627 / 0.433 |
| **Pretrained-ResNet18** | 0.895 / 0.842 | 0.803 / 0.601 | 0.987 / 0.944 | 0.718 / 0.449 |
| **Hybrid (ResNet18+TDA)** | **0.909 / 0.865** | **0.861 / 0.624** | **0.989 / 0.948** | **0.743 / 0.509** |

### Honest Strengths & Limitations

- **Where Pure MFP-TDA Wins:**
  - Ranks **#1 overall** across all 7 datasets (Friedman rank `2.00`), beating both `ResNet-18` and `ViT-Tiny` on `DermaMNIST` (`0.820`), `PathMNIST` (`0.945`), and `RetinaMNIST` (`0.731`), and decisively outperforming `Single-TDA` (`0.558`–`0.901`) and `WECT` (`0.574`–`0.908`).
  - Dominates **extreme few-shot regimes** ($k=5, 10, 20$), outperforming `ResNet-18` and `ViT-Tiny` by **+6.5% AUROC** at $k=5$.
  - **SparseMLP** uses **33,378 parameters** (**338× fewer** than `ResNet-18`) while exceeding `ResNet-18` on `BreastMNIST` (`0.826` vs `0.815`) and matching it on `PathMNIST` (`0.904` vs `0.903`).
  - Provides **1.000** zero-shot lesion localization without bounding boxes and improves ImageNet-pretrained `ResNet-18` across every evaluated medical benchmark (`Hybrid ResNet18+TDA`).
- **Where Deep Backbones or Gradient Histograms Still Lead:**
  - On clean full-data natural/grayscale or high-contrast X-ray benchmarks, **HOG-SVM** leads on `Fashion-MNIST` (`0.986`) and `BreastMNIST` (`0.840`), while **ResNet-18** leads on `EuroSAT` (`0.945`) and `PneumoniaMNIST` (`0.982`).
  - Under high-severity synthetic corruptions (especially Salt&Pepper impulse noise), **ViT-Tiny** (`0.824` mean AURC) and **ResNet-18** (`0.790`) retain higher aggregate AURC than pure **MFP-TDA (TPMC)** (`0.769`), because unmitigated impulse spikes create short-lived cubical persistence bursts.

---

## Project Layout

- `docs/`: [related_work_matrix.md](docs/related_work_matrix.md) & formal proofs for Theorems 1–6 in [math_spec.tex](docs/math_spec.tex) ([math_spec.pdf](docs/math_spec.pdf))
- `configs/`: YAML experiment and ablation configurations
- `mfptda/`: Core cubical filtration, persistence, vectorization, caching, and prototype classifiers
- `baselines/`: CNN, ViT, SLIC-GNN, and classical/single-filtration TDA baselines
- `experiments/`: Dataset preparation (SHA-256 deduplicated), Regimes A–D, ablations, and statistical testing
- `visualization/`: $H_0/H_1$ back-projection overlays, 300-DPI vector plots, and automated `booktabs` LaTeX tables
- `paper/`: Elsevier *Pattern Recognition* manuscript ([main.tex](paper/main.tex), [main.pdf](paper/main.pdf)) and submission bundle ([paper/submission/](paper/submission/))
- `tests/`: Automated `pytest` suite verifying Theorems 1–6, split integrity, baselines, and statistical tests

---

## Quick Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Compile formal mathematical proofs & Elsevier Pattern Recognition manuscript
make math-pdf
make paper

# Run linting and full test suite (including Theorem 1-6 checks)
make lint
make test
```
