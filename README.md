# MFP-TDA: Pure Topological 2D Image Classification via Multi-Filtration Persistent Homology

A mathematically grounded, **100% box-free and kernel-free** 2D image classification framework built over cubical complexes $\mathcal{K}(\Omega_h)$ without CNN, Vision Transformer, or Superpixel GNN backbones.

## Core Architecture
1. **Bidirectional Intensity Filtration ($F_{\text{int}}$):** Sublevel and superlevel cubical filtrations capturing dark cavities and bright foreground masses.
2. **Soft-Masked Directional PHT ($F_{\text{dir}}$):** $K$-angle height sweeps with 1D DFT angular magnitude pooling for discrete $SO(2)$ rotation invariance.
3. **Regularized Structure-Tensor Coherence ($F_{\text{curv}}$):** Smoothed differential coherence $\kappa_{\rho,\varepsilon}(x)$ isolating spiculations, fibers, and micro-defects independently of brightness.
4. **Topological Prototype Memory:** Class-level Persistence Landscape Fr\'echet means ($\bar{\Lambda}_y$), Weighted Persistence Images, Sliced Wasserstein Kernel SVM (SWK-SVM), and $<50\text{K}$-parameter Sparse MLPs.

## Project Layout
- `docs/`: [related_work_matrix.md](docs/related_work_matrix.md) & formal proofs in [math_spec.tex](docs/math_spec.tex)
- `configs/`: YAML experiment and ablation configurations
- `mfptda/`: Core cubical filtration, persistence, vectorization, caching, and prototype classifiers
- `baselines/`: CNN, ViT, SLIC-GNN, and classical/single-filtration TDA baselines
- `experiments/`: Dataset preparation (leakage-checked), Regimes A–D, ablations, and statistical testing
- `visualization/`: $H_0/H_1$ back-projection overlays, 300-DPI vector plots, and automated `booktabs` LaTeX tables
- `tests/`: Unit tests for mathematical invariants, counterexamples, split integrity, and stats

## Quick Setup
```bash
# Using the configured isolated environment:
~/.venvs/mfptda/bin/pip install -e ".[dev]"
make math-pdf
make test
```
