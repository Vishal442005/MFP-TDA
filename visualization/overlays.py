"""Topological explainability overlays: multi-filtration maps + critical H0/H1 generators."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mfptda.filtrations import FiltrationConfig, extract_all_filtrations
from mfptda.persistence import compute_cubical_diagrams, extract_critical_generators


def save_topological_overlay(
    image: np.ndarray,
    out_path: str | Path,
    filt_cfg: FiltrationConfig | None = None,
    title: str = "MFP-TDA Topological Decomposition",
    top_k: int = 4,
) -> Path:
    """Save 5-panel vector PDF showing raw image, 3 filtration maps with H0/H1 markers, and PD."""
    cfg = filt_cfg or FiltrationConfig(rgb_mode="opponent", sigma_pre=0.85, kappa_gain=4.0)
    fields = extract_all_filtrations(image, config=cfg, channels=("int", "curv", "coupled"))

    panels = [
        ("int_super", r"Intensity ($\Phi_{\mathrm{sup}}$)"),
        ("curv_super", r"Structure-Tensor Curvature ($\Phi_{\kappa}$)"),
        ("coupled_super_01", r"Coupled ($\Phi_{0.50}$)"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.2), dpi=300)

    # Panel 0: Original image + coupled H0/H1 overlay
    ax0 = axes[0]
    if image.ndim == 2:
        ax0.imshow(image, cmap="gray")
    else:
        ax0.imshow(image)
    gens_coup = extract_critical_generators(
        fields["coupled_super_01"], top_k=top_k, homology_dims=(0, 1)
    )
    for idx, g in enumerate(gens_coup.get(0, [])):
        r, c = g["birth_rc"]
        ax0.scatter(
            c,
            r,
            s=75,
            facecolors="none",
            edgecolors="#ff3b30",
            linewidths=1.8,
            label=r"$H_0$ birth" if idx == 0 else None,
        )
    for idx, g in enumerate(gens_coup.get(1, [])):
        if g.get("death_rc") is None:
            continue
        r, c = g["death_rc"]
        ax0.scatter(
            c,
            r,
            s=85,
            marker="^",
            facecolors="none",
            edgecolors="#00e5ff",
            linewidths=1.8,
            label=r"$H_1$ loop" if idx == 0 else None,
        )
    ax0.set_title("Input + Critical Generators", fontsize=9.5)
    ax0.legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.8)
    ax0.axis("off")

    # Panels 1..3: Filtration fields with channel-specific critical births/deaths
    for p_idx, (ch_key, ch_title) in enumerate(panels, start=1):
        ax = axes[p_idx]
        fld = fields[ch_key]
        ax.imshow(fld, cmap="viridis")
        gens = extract_critical_generators(fld, top_k=top_k, homology_dims=(0, 1))
        for g in gens.get(0, []):
            r, c = g["birth_rc"]
            ax.scatter(c, r, s=55, c="#ff5252", edgecolors="white", linewidths=0.8)
        for g in gens.get(1, []):
            if g.get("death_rc") is None:
                continue
            r, c = g["death_rc"]
            ax.scatter(c, r, s=60, marker="^", c="#40c4ff", edgecolors="black", linewidths=0.8)
        ax.set_title(ch_title, fontsize=9.5)
        ax.axis("off")

    # Panel 4: Coupled Persistence Diagram (H0 & H1)
    ax4 = axes[4]
    dgms = compute_cubical_diagrams(
        fields["coupled_super_01"], channel_name="coupled_super_01", min_persistence=0.015
    )
    h0 = dgms.get(0, np.empty((0, 2)))
    h1 = dgms.get(1, np.empty((0, 2)))
    lim_vals = [0.0, 1.0]
    if len(h0):
        ax4.scatter(h0[:, 0], h0[:, 1], s=26, c="#d32f2f", alpha=0.85, label=r"$H_0$")
        lim_vals.extend([float(np.min(h0)), float(np.max(h0))])
    if len(h1):
        ax4.scatter(h1[:, 0], h1[:, 1], s=28, marker="^", c="#1976d2", alpha=0.85, label=r"$H_1$")
        lim_vals.extend([float(np.min(h1)), float(np.max(h1))])
    lo, hi = min(lim_vals) - 0.05, max(lim_vals) + 0.05
    ax4.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=1.0)
    ax4.set_xlim(lo, hi)
    ax4.set_ylim(lo, hi)
    ax4.set_xlabel("Birth", fontsize=8.5)
    ax4.set_ylabel("Death", fontsize=8.5)
    ax4.set_title(r"PD ($\Phi_{0.50}$)", fontsize=9.5)
    ax4.tick_params(labelsize=7.5)
    ax4.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax4.grid(alpha=0.25, linestyle=":")

    fig.suptitle(title, fontsize=11, y=1.02)
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def save_multi_dataset_overlay(
    samples: list[tuple[str, np.ndarray]],
    out_path: str | Path,
    filt_cfg: FiltrationConfig | None = None,
    title: str = "MFP-TDA Unsupervised Critical H0/H1 Localization Across All Seven Datasets",
    top_k: int = 3,
) -> Path:
    """Save 2xN vector PDF showing raw+H0/H1 (top) and coupled filtration (bottom) per dataset."""
    cfg = filt_cfg or FiltrationConfig(rgb_mode="opponent", sigma_pre=0.85, kappa_gain=4.0)
    n_ds = len(samples)
    fig, axes = plt.subplots(2, n_ds, figsize=(2.2 * n_ds, 4.4), dpi=300)
    if n_ds == 1:
        axes = axes[:, None]

    for col, (ds_label, image) in enumerate(samples):
        fields = extract_all_filtrations(image, config=cfg, channels=("int", "curv", "coupled"))
        fld = fields["coupled_super_01"]
        gens = extract_critical_generators(fld, top_k=top_k, homology_dims=(0, 1))

        ax_top = axes[0, col]
        if image.ndim == 2:
            ax_top.imshow(image, cmap="gray")
        else:
            ax_top.imshow(image)
        for idx, g in enumerate(gens.get(0, [])):
            r, c = g["birth_rc"]
            ax_top.scatter(
                c,
                r,
                s=45,
                facecolors="none",
                edgecolors="#ff3b30",
                linewidths=1.4,
                label=r"$H_0$ birth" if (col == 0 and idx == 0) else None,
            )
        for idx, g in enumerate(gens.get(1, [])):
            if g.get("death_rc") is None:
                continue
            r, c = g["death_rc"]
            ax_top.scatter(
                c,
                r,
                s=50,
                marker="^",
                facecolors="none",
                edgecolors="#00e5ff",
                linewidths=1.4,
                label=r"$H_1$ loop" if (col == 0 and idx == 0) else None,
            )
        ax_top.set_title(ds_label, fontsize=8.5, fontweight="bold")
        if col == 0:
            ax_top.legend(loc="lower right", fontsize=6.0, frameon=True, framealpha=0.85)
        ax_top.axis("off")

        ax_bot = axes[1, col]
        ax_bot.imshow(fld, cmap="viridis")
        for g in gens.get(0, []):
            r, c = g["birth_rc"]
            ax_bot.scatter(c, r, s=36, c="#ff5252", edgecolors="white", linewidths=0.6)
        for g in gens.get(1, []):
            if g.get("death_rc") is None:
                continue
            r, c = g["death_rc"]
            ax_bot.scatter(c, r, s=40, marker="^", c="#40c4ff", edgecolors="black", linewidths=0.6)
        if col == 0:
            ax_bot.set_ylabel(r"Coupled ($\Phi_{0.50}$)", fontsize=8.0)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])

    fig.suptitle(title, fontsize=10.5, y=1.01)
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out
