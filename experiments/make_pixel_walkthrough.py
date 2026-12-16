"""Generate a 6-step pixel-level walkthrough figure on a real BreastMNIST sample."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from mfptda.filtrations import FiltrationConfig, extract_all_filtrations
from mfptda.persistence import compute_cubical_diagrams, extract_critical_generators


def main() -> None:
    npz = np.load("data/breastmnist.npz")
    imgs = npz["test_images"]
    labels = npz["test_labels"].ravel()
    # Pick a clear malignant (label 0) BreastMNIST ultrasound scan
    idx = int(np.where(labels == 0)[0][0])
    raw = imgs[idx]
    im64 = np.asarray(
        Image.fromarray(raw).convert("L").resize((64, 64), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )

    cfg = FiltrationConfig(rgb_mode="luminance", sigma_pre=0.85, n_angles=8, kappa_gain=4.0)
    fields = extract_all_filtrations(im64, config=cfg, channels=("int", "dir", "curv", "coupled"))
    d_coup = compute_cubical_diagrams(
        fields["coupled_super_01"], channel_name="coupled_super_01", min_persistence=0.015
    )
    gens = extract_critical_generators(fields["coupled_super_01"], top_k=3, homology_dims=(0, 1))

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.6), dpi=300)

    # Step 1: Input Pixel Lattice + 6x6 numeric patch callout
    ax = axes[0, 0]
    ax.imshow(im64, cmap="gray")
    # Pick center of most persistent H0 or center patch
    pr, pc = (28, 28)
    if gens.get(0):
        pr, pc = gens[0][0]["birth_rc"]
        pr = int(np.clip(pr, 4, 56))
        pc = int(np.clip(pc, 4, 56))
    rect = plt.Rectangle((pc - 3, pr - 3), 6, 6, fill=False, edgecolor="#ff3b30", lw=1.6)
    ax.add_patch(rect)
    patch_vals = im64[pr - 1 : pr + 2, pc - 1 : pc + 2] / 255.0
    ax.text(
        2,
        60,
        f"3x3 patch @({pr},{pc}): [{patch_vals[1,0]:.2f}, {patch_vals[1,1]:.2f}, {patch_vals[1,2]:.2f}]",
        color="white",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.7),
    )
    ax.set_title("Step 1: Input Pixel Lattice $I(r,c)$\n(BreastMNIST $64\\times 64$ Scan)", fontsize=9.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # Step 2: Bidirectional Intensity
    ax = axes[0, 1]
    ax.imshow(fields["int_super"], cmap="viridis")
    ax.set_title("Step 2: Intensity Filtration $F_{\\mathrm{int}}^+(r,c)$\n($1 - I_{\\mathrm{lum}}(r,c)$, level-set heights)", fontsize=9.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # Step 3: Structure-Tensor Curvature
    ax = axes[0, 2]
    ax.imshow(fields["curv_super"], cmap="viridis")
    ax.set_title("Step 3: Structure-Tensor Curvature $F_{\\mathrm{curv}}(r,c)$\n($\\nabla_\\rho I \\to \\kappa \\to 1 - \\tanh(4\\kappa)$)", fontsize=9.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # Step 4: Soft-Masked Directional PHT (slice 0 or 1)
    dir_key = sorted([k for k in fields.keys() if k.startswith("dir_")])[1]
    ax = axes[1, 0]
    ax.imshow(fields[dir_key], cmap="viridis")
    ax.set_title("Step 4: Directional PHT $F_{\\mathrm{dir},\\theta}(r,c)$\n($\\langle \\tilde{x}, v_\\theta \\rangle + M(1 - s(x))$, $\\theta=45^\\circ$)", fontsize=9.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # Step 5: Radon-Coupled Filtration
    ax = axes[1, 1]
    ax.imshow(fields["coupled_super_01"], cmap="viridis")
    ax.set_title("Step 5: Coupled Filtration $F_{\\mathrm{coupled},0.50}(r,c)$\n($0.5 F_{\\mathrm{int}}^+ + 0.5 F_{\\mathrm{curv}}$, binds lesion + edge)", fontsize=9.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # Step 6: Cubical Persistence + Pixel Localization Overlay
    ax = axes[1, 2]
    ax.imshow(im64, cmap="gray")
    for ig, g in enumerate(gens.get(0, [])):
        r, c = g["birth_rc"]
        ax.scatter(c, r, s=60, facecolors="none", edgecolors="#ff3b30", linewidths=1.8, label="$H_0$ Birth" if ig == 0 else None)
    for ig, g in enumerate(gens.get(1, [])):
        if g.get("death_rc") is None:
            continue
        r, c = g["death_rc"]
        ax.scatter(c, r, s=65, marker="^", facecolors="none", edgecolors="#00e5ff", linewidths=1.8, label="$H_1$ Loop" if ig == 0 else None)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.88)
    ax.set_title("Step 6: Cubical Lower-Star $H_0/H_1$\n(Exact Critical Pixels $(r,c)$ Localized)", fontsize=9.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    fig.suptitle(
        "Pixel-Level Walkthrough of MFP-TDA on a Real BreastMNIST Sample",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    out = Path("paper/tmlr_submission/figures/pixel_walkthrough_breastmnist.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
