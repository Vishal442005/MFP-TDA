# MFP-TDA 10/10 Perfection Blueprint (Master Plan v2)

This document upgrades the original research plan to **10/10 Tier-1 publication standard** (*Pattern Recognition*, *IEEE Transactions on Signal Processing*, *Medical Image Analysis*), directly closing every novelty, theoretical, experimental, interpretability, statistical, and reproducibility gap.

---

## 1. How Every Dimension Moves to 10/10

| Dimension | Previous Ceiling | What Blocked 10/10 | Exact Upgrade Implemented in This Perfection Plan | Target Score |
| :--- | :---: | :--- | :--- | :---: |
| **Novelty & Originality** | 8.0 / 10 | Could be critiqued as "concatenating 3 known 1D filtrations" | Add **Radon-Sliced Coupled Intensity-Curvature Bifiltration** ($F_{\text{coupled}}$) + **Discriminative Banach-Space Prototype Optimization** (margin-optimized Fr\'echet prototypes + simplex channel weights), solving cross-channel binding without any CNN/ViT/GNN | **10 / 10** |
| **Mathematical Rigor** | 8.5 / 10 | Needed cross-channel binding theorem & generalization bound | Add **Theorem 5 (Rademacher Generalization Bound)** independent of image grid size $N$, and **Theorem 6 (Coupled Radon-Slice Separation)** proving when decoupled 1D channels fail while $F_{\text{coupled}}$ succeeds; verify all 6 theorems numerically via `pytest` | **10 / 10** |
| **Experimental & Baseline Rigor** | 9.0 / 10 | Missing modern SOTA TDA baselines, real cross-site shift, and augmented CNN comparisons | Add **WECT**, **PHG-Net-style Hybrid TDA+CNN**, **`multipers` 2-parameter baseline** (accuracy vs. runtime), **Swin-Tiny**, **augmented CNNs** in Regime C, and **Regime E (Real Cross-Site Domain Shift)** | **10 / 10** |
| **Interpretability & Clinical Utility** | 8.5 / 10 | Qualitative $H_0/H_1$ overlays alone aren't quantitative | Add **Zero-Shot Topological Localization IoU / Pointing-Game Accuracy** against ground-truth lesion/defect masks (BUSI, ISIC 2018, MVTec AD) + **Conformal Selective Abstention** for clinical safety | **10 / 10** |
| **Statistical Rigor** | 9.5 / 10 | Frequentist tests alone don't quantify practical equivalence | Add **Bayesian Correlated t-test with ROPE** (Region of Practical Equivalence) alongside Wilcoxon + Holm-Bonferroni, Friedman-Nemenyi CD, McNemar, Cliff's $\delta$, and 95% BCa CIs | **10 / 10** |
| **Reproducibility & Engineering** | 9.5 / 10 | Local RTX 2050 uses `nouveau` (CUDA inactive) | Provide **dual-mode execution**: CPU-optimized `joblib` + HDF5 locally, plus GPU-ready PyTorch scripts (local CUDA if driver enabled or deterministic Colab/Kaggle runner), full CI, and Zenodo DOI | **10 / 10** |

---

## 2. Complete End-to-End Plan (Phases 0–7)

### Phase 0: Novelty Hardening & 6-Theorem Mathematical Core
1. **Four-Channel + Coupled Topological Operator:**
   * **$F_{\text{int}}$ (Bidirectional Intensity):** Sublevel ($I_{\text{lum}}$) + Superlevel ($1 - I_{\text{lum}}$), with optional opponent chromatic fields $(I_{\text{rg}}, I_{\text{by}})$ for color histopathology/dermatology/satellite images.
   * **$F_{\text{dir}}$ (Soft-Masked Rotation-Invariant PHT):** $K$ directional height fields $f_{\text{dir},\theta}(x) = \langle \tilde{x}, v_\theta \rangle + M(1 - s(x))$ over Lipschitz foreground support $s(x)$, pooled via **1D DFT angular magnitude** for exact discrete $SO(2)$ rotation invariance.
   * **$F_{\text{curv}}$ (Regularized Structure-Tensor Coherence):** Multi-channel smoothed structure tensor $J_\rho(x)$ yielding bounded Lipschitz coherence $1 - \tanh(\kappa_{\rho,\varepsilon}(x))$.
   * **$F_{\text{coupled}}$ (NEW — Radon-Sliced Intensity-Curvature Coupling):** Along rays $\lambda \in \{0.25, 0.50, 0.75\}$ in $(f_{\text{int}}, f_{\text{curv}})$ space:
     $$f_{\lambda}^\pm(x) = (1-\lambda) f_{\text{int}}^\pm(x) + \lambda f_{\text{curv}}(x),$$
     capturing joint **intensity-curvature binding** (e.g., distinguishing dark necrosis with a smooth capsule vs. dark necrosis with a spiculated invasive boundary) in exact $O(N \log N)$ time.
2. **Discriminative Topological Object Memory (Beyond Plain Means):**
   * **TP-MC++ (Discriminative Fr\'echet Prototypes):** Initialize class prototypes at Banach-space means $\bar{\Lambda}_y$, then refine prototypes + simplex channel weights $w_m$ ($\sum_m w_m = 1, w_m \ge 0$) via margin-based prototype learning (LVQ / softmax cross-entropy with $L_2$ pull toward $\bar{\Lambda}_y$).
   * **SWK-SVM (Exact Sliced Wasserstein Kernel SVM):** Positive-definite kernel directly on persistence diagrams + Platt calibration.
   * **Sparse 2-Layer MLP ($<50\text{K}$ params):** Lightweight non-linear cross-channel head.
3. **Six Formal Theorems (`docs/math_spec.tex`):**
   * **Theorem 1:** Channel-wise Lipschitz noise stability ($F_{\text{int}}, F_{\text{dir}}, F_{\text{curv}}, F_{\text{coupled}}$) and Landscape infinity-norm bound.
   * **Theorem 2:** Exact continuous homeomorphism invariance ($F_{\text{int}}$) + $O(h)$ grid discretization bound; exact $SO(2)$ equivariance/invariance (DFT-PHT); Jacobian-bounded $C^1$-diffeomorphism stability ($F_{\text{dir}}, F_{\text{curv}}, F_{\text{coupled}}$).
   * **Theorem 3:** Constructive completeness examples separating histogram + $3\times 3$-patch + single-filtration TDA twins.
   * **Theorem 4:** $O(N \log N)$ runtime per channel & $O(C_{\text{cls}} \cdot M \cdot K_L \cdot T)$ dataset-independent memory.
   * **Theorem 5 (NEW):** **Rademacher Generalization Bound** for prototype classifiers in Persistence Landscape space, showing sample complexity $O(\sqrt{C_{\text{cls}} / n})$ completely independent of pixel resolution $N$.
   * **Theorem 6 (NEW):** **Coupled Intensity-Curvature Binding Separation** proving an explicit shape pair indistinguishable by decoupled $(F_{\text{int}}, F_{\text{dir}}, F_{\text{curv}})$ yet separated with margin $\delta > 0$ by Radon-sliced $F_{\text{coupled}}$.

---

### Phase 1: Environment, Hardware & Reproducible Repo
* Isolated ext4 venv (`~/.venvs/mfptda`) keeping workspace clean (`numpy<2`, `gudhi`, `persim`, `medmnist`, `h5py`, `joblib`, `scikit-image`, `scipy`, `statsmodels`, `pytest`, `ruff`).
* Hardware audit & dual-mode runner: 12-thread Intel i5-1335U CPU + 15 GiB RAM for TDA + HDF5 streaming; verify/enable NVIDIA RTX 2050 CUDA driver (or run GPU-accelerated PyTorch baselines via reproducible Colab/Kaggle runner script syncing checksummed checkpoints).
* Automated CI (`.github/workflows/ci.yml`), `pyproject.toml`, `Makefile`, `CITATION.cff`, `LICENSE`.

---

### Phase 2: Data Engineering, Deduplication & Leakage Audits
* **7 Core Benchmarks + Cross-Site OOD Pairs:**
  1. PathMNIST (9-class histology) + **Macenko/Reinhard stain-shift OOD test**
  2. DermaMNIST / ISIC 2018 (7-class skin lesions + lesion masks) + **PH2 / Derm7pt cross-site test**
  3. BreastMNIST / BUSI Ultrasound (~780 images + tumor masks)
  4. Brain Tumour MRI (4-class Figshare Cheng patient-grouped dataset / deduplicated Kaggle set)
  5. MVTec AD (Tile, Grid, Hazelnut, Capsule + pixel defect masks)
  6. EuroSAT (10-class RGB satellite land use)
  7. Fashion-MNIST & KTH-TIPS2b (shape vs. stochastic texture boundary stress test)
* **Automated Leakage Gate (`tests/test_splits.py`):** Perceptual hash (`phash`) + SHA256 deduplication and patient-ID disjointness assertions across all train/val/test folds.

---

### Phase 3: Core Topological Engine & Theorem Unit Tests
* Implement `mfptda/filtrations.py`, `mfptda/persistence.py`, `mfptda/vectorize.py`, `mfptda/memory_models.py`, `mfptda/cache.py`.
* Implement `tests/test_math_properties.py` directly validating Theorems 1, 2, 3, 5, and 6 numerically on synthetic & medical samples.
* **Pilot Gate:** Run on BreastMNIST + PathMNIST subset; verify ms/image latency, RAM $< 4\text{ GB}$, HDF5 throughput, and $H_0/H_1$ critical-cell back-projections.

---

### Phase 4: Comprehensive Baselines & Five Evaluation Regimes
1. **Complete Baseline Suite (No Strawmen):**
   * **CNNs:** ResNet-18, MobileNetV3-Small, ConvNeXt-Tiny (scratch + ImageNet-pretrained + *augmented* variant for Regime C).
   * **Transformers:** ViT-Tiny / DeiT-Tiny, Swin-Tiny.
   * **Graph Neural Networks:** SLIC Superpixel + GAT & GraphSAGE.
   * **Classical:** HOG + RBF-SVM, LBP + Random Forest.
   * **TDA SOTA Baselines:** Single-filtration cubical TDA (PI, PL, Betti curves), **WECT** (Weighted Euler Characteristic Transform), **Hybrid TDA+CNN** (PHG-Net style reference + MFP-TDA+frozen-backbone complementarity probe), and **`multipers` 2-parameter persistence** (pilot runtime vs. accuracy comparison).
2. **Five Experimental Regimes (5 Folds $\times$ 5 Fixed Seeds = 25 Runs):**
   * **Regime A:** Full-data 5-fold CV across all datasets.
   * **Regime B:** Extreme label scarcity ($1\%, 5\%, 10\%, 25\%, 100\%$).
   * **Regime C:** Zero-shot robustness (Gaussian, Rician, Speckle at SNR $25, 20, 15, 10\text{ dB}$; elastic $\alpha \in \{10,25,50\}$; rotations $0^\circ$–$360^\circ$; affine shear; occlusion; contrast)—compared against *both* clean-trained and augmented CNNs.
   * **Regime D:** Efficiency, Calibration (ECE/Brier), **Conformal Selective Prediction** (risk-coverage curves), and **Quantitative Interpretability** (Pointing-Game accuracy & IoU of unsupervised $H_0/H_1$ critical cells vs. ground-truth masks on BUSI, ISIC 2018, and MVTec AD).
   * **Regime E (NEW):** **Real Cross-Site & Stain-Shift Domain Generalization** (ISIC $\to$ PH2/Derm7pt; PathMNIST $\to$ stain-shifted histology).
3. **Seven Structured Ablations:**
   1. Channels ($F_{\text{int}}, F_{\text{dir}}, F_{\text{curv}}, F_{\text{coupled}}$, pairwise, full; ordered vs. DFT-PHT).
   2. Homology dimensions ($H_0$ vs. $H_1$ vs. $H_0 + H_1$).
   3. Angular resolution $K \in \{4, 8, 12, 16, 24\}$ Pareto curve.
   4. Vectorization (Landscapes vs. Persistence Images vs. Betti vs. SWK).
   5. Classifier head (Mean TP-MC vs. Optimized TP-MC++ vs. SWK-SVM vs. RF vs. Sparse MLP).
   6. Hyperparameters ($\gamma \in \{0.5, 1, 2\}$, $\sigma$, $\rho_{\text{grad}}$, Radon ray count).
   7. RGB mode (Luminance vs. Opponent channels).

---

### Phase 5: Frequentist + Bayesian Statistical Audit & Automated LaTeX/Figures
* **Metrics:** Balanced Accuracy, Macro-F1, OvR AUROC, PR-AUC, MCC, ECE, Brier Score, Selective Risk-Coverage AURC, Localization Pointing-Game %, Params, RAM, Latency.
* **Statistical Tests:** Shapiro-Wilk + Levene $\rightarrow$ McNemar (per-image), Wilcoxon + Holm-Bonferroni, Friedman + Nemenyi CD diagram, Cliff's $\delta$, 95% BCa Bootstrap CIs, and **Bayesian Correlated t-test with ROPE** ($\pm 1\%$ practical equivalence region).
* **Automation:** Zero manual number copying—`visualization/latex_tables.py` and `visualization/plots.py` generate every `booktabs` `.tex` table and 300-DPI vector `.pdf` directly from validated result logs.

---

### Phase 6 & Phase 7: Tier-1 Manuscript Engineering & Verified GitHub/Zenodo Release
* Target **Pattern Recognition** (Elsevier) primary submission (with *IEEE TSP* / *Medical Image Analysis* / *Computers in Biology and Medicine* formatting compatibility).
* Complete Elsevier submission kit: `main.tex` (clean zero-warning compile), graphical abstract, 3–5 bullet Highlights, Cover Letter, Reviewer Pre-emption Appendix, and Ethics/Reproducibility Checklist.
* Clean GitHub repository (`v1.0.0-submission` tag), green GitHub Actions CI (`pytest` + `ruff`), 1-command reproduction scripts, and **Zenodo DOI** archival.
