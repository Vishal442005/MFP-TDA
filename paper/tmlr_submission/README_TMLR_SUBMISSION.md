# TMLR (Transactions on Machine Learning Research) Submission Bundle

- **Main Manuscript PDF (Double-Blind, 11 pages):** `main_tmlr.pdf`
  - Formatted with official `tmlr.sty` (`\usepackage{tmlr}`, producing the required `"Under review as submission to TMLR"` header and anonymized author block).
  - Main body is 11 pages (under TMLR's 12-page threshold for the fast 2-week review track).
  - Written in formal 3rd-person research prose, including a step-by-step pixel-level walkthrough (`Section 3.3` & `Fig. 1`: `pixel_walkthrough_breastmnist.pdf`) on a real `BreastMNIST` ultrasound scan.
- **Anonymized Supplementary PDF (6 pages):** `supplementary_tmlr.pdf`
  - Contains extended 7-axis ablations (`Table S1`, `Fig. S1`), `SWK-SVM` & ImageNet-pretrained `ResNet-18` comparisons (`Table S2`), and the 5 unreferenced real-world camera capture evaluations (`Tables S3-S4`, `Figs. S2-S6`).
  - Strictly anonymized (no author name, affiliation, or personal repository links) per TMLR OpenReview rules.
- **Source & Assets:** `main_tmlr.tex`, `supplementary_tmlr.tex`, `tmlr.sty`, `tmlr.bst`, `refs.bib`, `figures/`, `tables/`, `real_world_compare_1.pdf`..`real_world_compare_5.pdf`.

## Note on Camera-Ready
- After acceptance, change `\usepackage{tmlr}` to `\usepackage[accepted]{tmlr}` in `main_tmlr.tex` (your full author block is already configured).
