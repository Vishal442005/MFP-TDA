"""Generate a visually annotated 6-stage pixel-level walkthrough on a real BreastMNIST sample."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from PIL import Image
from scipy.ndimage import gaussian_filter

from mfptda.filtrations import FiltrationConfig, extract_all_filtrations
from mfptda.persistence import compute_cubical_diagrams, extract_critical_generators


def main() -> None:
    npz = np.load("data/breastmnist.npz")
    imgs = npz["test_images"]
    labels = npz["test_labels"].ravel()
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

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), dpi=300)
    plt.subplots_adjust(wspace=0.14, hspace=0.28)

    # --- STEP 1: Input Pixel Lattice + Real Numeric 4x4 Grid Overlay ---
    ax = axes[0, 0]
    ax.imshow(im64, cmap="gray")
    pr, pc = (30, 32)
    rect = plt.Rectangle((pc - 6, pr - 6), 12, 12, fill=False, edgecolor="#ff3b30", lw=1.8)
    ax.add_patch(rect)
    # Inset showing actual numeric pixel matrix of a 4x4 boundary patch
    ax_in = ax.inset_axes([0.03, 0.03, 0.46, 0.44])
    patch4 = im64[pr - 2 : pr + 2, pc - 2 : pc + 2] / 255.0
    ax_in.imshow(patch4, cmap="gray", vmin=0, vmax=1)
    for r_i in range(4):
        for c_i in range(4):
            val = patch4[r_i, c_i]
            ax_in.text(
                c_i, r_i, f"{val:.2f}",
                ha="center", va="center",
                color="black" if val > 0.5 else "white",
                fontsize=5.8, fontweight="bold",
            )
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_edgecolor("#ff3b30")
        sp.set_linewidth(1.3)
    ax.annotate(
        "Zoomed 4×4 pixels", xy=(pc - 6, pr + 6), xytext=(32, 58),
        color="#ff3b30", fontsize=7.0, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#ff3b30", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65),
    )
    ax.set_title("Step 1: Input Pixel Lattice I(r,c)\nRaw grayscale normalized to [0, 1]", fontsize=9.2, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # --- STEP 2: Intensity Filtration with Level-Set Contours ---
    ax = axes[0, 1]
    f_int = fields["int_super"]
    ax.imshow(f_int, cmap="viridis")
    cs = ax.contour(f_int, levels=[0.30, 0.55, 0.80], colors=["#00e5ff", "white", "#ff3b30"], linewidths=1.0)
    ax.clabel(cs, inline=True, fontsize=6.2, fmt="t=%.2f")
    ax.annotate(
        "Bright wall enters\nearly (t ≈ 0.25)", xy=(16, 12), xytext=(4, 55),
        color="white", fontsize=6.8, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#00e5ff", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65),
    )
    ax.set_title("Step 2: Intensity Filtration F_int⁺(r,c)\nLevel sets order bright walls → dark core", fontsize=9.2, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # --- STEP 3: Structure-Tensor Curvature + Gradient Quiver Arrows ---
    ax = axes[0, 2]
    f_curv = fields["curv_super"]
    ax.imshow(f_curv, cmap="viridis")
    sm = gaussian_filter(im64.astype(np.float32) / 255.0, sigma=1.2)
    gy, gx = np.gradient(sm)
    step = 6
    Y, X = np.mgrid[4:60:step, 4:60:step]
    U = gx[4:60:step, 4:60:step]
    V = gy[4:60:step, 4:60:step]
    ax.quiver(X, Y, U, -V, color="white", alpha=0.85, scale=1.6, width=0.005)
    ax.annotate(
        "Anisotropic edge\n(λ1 ≫ λ2 ⇒ low f_curv)", xy=(22, 20), xytext=(6, 56),
        color="#00e5ff", fontsize=6.8, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#00e5ff", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65),
    )
    ax.set_title("Step 3: Curvature F_curv(r,c) + ∇I\nArrows show gradients; teal = sharp edges", fontsize=9.2, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # --- STEP 4: Soft-Masked Directional PHT with Sweep Wavefronts ---
    dir_key = sorted([k for k in fields.keys() if k.startswith("dir_")])[1]
    ax = axes[1, 0]
    f_dir = fields[dir_key]
    ax.imshow(f_dir, cmap="viridis")
    ax.contour(f_dir, levels=5, colors="white", alpha=0.55, linewidths=0.8, linestyles="--")
    ax.annotate(
        "", xy=(54, 54), xytext=(14, 14),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color="#ff3b30", lw=2.2),
    )
    ax.text(10, 12, "Sweep θ=45°", color="#ff3b30", fontsize=7.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.7))
    ax.text(4, 59, "Dashed = directional wavefronts", color="white", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65))
    ax.set_title("Step 4: Directional PHT F_dir,θ(r,c)\nHeight sweep along θ + soft bg penalty", fontsize=9.2, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # --- STEP 5: Radon-Coupled Binding with Contours ---
    ax = axes[1, 1]
    f_coup = fields["coupled_super_01"]
    ax.imshow(f_coup, cmap="viridis")
    ax.contour(f_coup, levels=[0.35, 0.55, 0.75], colors=["#00e5ff", "white", "#ffd60a"], linewidths=1.0)
    ax.annotate(
        "Bound lesion + wall\npersistence well", xy=(22, 16), xytext=(6, 56),
        color="#ffd60a", fontsize=6.8, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#ffd60a", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65),
    )
    ax.set_title("Step 5: Coupled F_coupled,0.50(r,c)\n0.5 F_int⁺ + 0.5 F_curv binds core + edge", fontsize=9.2, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # --- STEP 6: Lower-Star H0/H1 Localization + Mini Persistence Diagram Inset ---
    ax = axes[1, 2]
    ax.imshow(im64, cmap="gray")
    # Overlay thresholded sublevel mask contour at t=0.55 to show active complex K_t
    ax.contour(f_coup, levels=[0.55], colors=["#3fb950"], linewidths=1.3, linestyles="-")
    for ig, g in enumerate(gens.get(0, [])):
        r, c = g["birth_rc"]
        ax.scatter(c, r, s=62, facecolors="none", edgecolors="#ff3b30", linewidths=1.8, label="$H_0$ Birth" if ig == 0 else None)
    for ig, g in enumerate(gens.get(1, [])):
        if g.get("death_rc") is None:
            continue
        r, c = g["death_rc"]
        ax.scatter(c, r, s=68, marker="^", facecolors="none", edgecolors="#00e5ff", linewidths=1.8, label="$H_1$ Loop" if ig == 0 else None)
    ax.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.88)

    # Mini Persistence Diagram inset in bottom-right
    ax_pd = ax.inset_axes([0.56, 0.04, 0.41, 0.41])
    h0_pts = d_coup.get(0, np.empty((0, 2)))
    h1_pts = d_coup.get(1, np.empty((0, 2)))
    if len(h0_pts):
        ax_pd.scatter(h0_pts[:, 0], h0_pts[:, 1], s=10, c="#ff3b30", alpha=0.85)
    if len(h1_pts):
        ax_pd.scatter(h1_pts[:, 0], h1_pts[:, 1], s=12, marker="^", c="#00e5ff", alpha=0.85)
    ax_pd.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax_pd.set_xlim(0, 1)
    ax_pd.set_ylim(0, 1)
    ax_pd.set_xticks([])
    ax_pd.set_yticks([])
    ax_pd.set_title("PD (H0/H1)", fontsize=6.2, pad=2)
    ax.set_title("Step 6: Cubical Complex K_t → H0/H1\nGreen = K_0.55 mask; exact (r,c) + PD", fontsize=9.2, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    fig.suptitle(
        "Visual Pixel-to-Topology Walkthrough on a Real BreastMNIST Ultrasound Scan",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    out = Path("paper/tmlr_submission/figures/pixel_walkthrough_breastmnist.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
