"""Evaluate MFP-TDA and all existing baseline representations on real-world captured photos."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog as sk_hog
from skimage.feature import local_binary_pattern
from skimage.segmentation import mark_boundaries, slic as sk_slic
from torchvision.models import ResNet18_Weights, resnet18

from baselines.classical_tda import (
    HOGRBFSVM,
    LBPRandomForest,
    SingleFiltrationTDA,
    WECTClassifier,
)
from baselines.gnn_superpixel import SuperpixelGNNBaseline
from mfptda.filtrations import FiltrationConfig, extract_all_filtrations
from mfptda.persistence import compute_cubical_diagrams, extract_critical_generators
from mfptda.vectorize import VectorizationConfig, vectorize_image_diagrams


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def _load_rgb_64(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8)


def _load_rgb_224(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)


def run_real_world_eval() -> dict[str, Any]:
    data_dir = Path("data/real_world")
    specs = [
        ("Real-1 (Person & Ceiling)", data_dir / "real_01_person.jpg"),
        ("Real-2 (Held Notebook)", data_dir / "real_02_notebook.jpg"),
        ("Real-3 (Room & Wardrobe)", data_dir / "real_03_wardrobe.jpg"),
        ("Real-4 (Window & Wall)", data_dir / "real_04_window.jpg"),
        ("Real-5 (Fan & Glare)", data_dir / "real_05_fan.jpg"),
    ]

    imgs_64 = np.stack([_load_rgb_64(p) for _, p in specs], axis=0)
    imgs_rot = np.stack([np.rot90(im) for im in imgs_64], axis=0)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 12.0, size=imgs_64.shape)
    imgs_noise = np.clip(imgs_64.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    filt_cfg = FiltrationConfig(rgb_mode="opponent", sigma_pre=0.85, n_angles=8, kappa_gain=4.0)
    vec_cfg = VectorizationConfig(
        mode="landscape+pi", n_layers=5, resolution=40, dft_rotation_invariant=True
    )

    # 1. MFP-TDA extraction & topological metrics
    mfp_vecs: list[np.ndarray] = []
    mfp_rot_vecs: list[np.ndarray] = []
    mfp_noise_vecs: list[np.ndarray] = []
    per_image_rows: list[dict[str, Any]] = []

    for idx, (label, path) in enumerate(specs):
        im = imgs_64[idx]
        t0 = time.perf_counter()
        fields = extract_all_filtrations(im, config=filt_cfg, channels=("int", "dir", "curv", "coupled"))
        diags = {
            k: compute_cubical_diagrams(v, channel_name=k, min_persistence=0.015)
            for k, v in fields.items()
        }
        vec = vectorize_image_diagrams(diags, cfg=vec_cfg, return_grouped=False)
        t_ms = (time.perf_counter() - t0) * 1000.0
        mfp_vecs.append(vec)

        # Rotated & noisy MFP-TDA vectors
        f_rot = extract_all_filtrations(
            imgs_rot[idx], config=filt_cfg, channels=("int", "dir", "curv", "coupled")
        )
        d_rot = {
            k: compute_cubical_diagrams(v, channel_name=k, min_persistence=0.015)
            for k, v in f_rot.items()
        }
        mfp_rot_vecs.append(vectorize_image_diagrams(d_rot, cfg=vec_cfg, return_grouped=False))

        f_noi = extract_all_filtrations(
            imgs_noise[idx], config=filt_cfg, channels=("int", "dir", "curv", "coupled")
        )
        d_noi = {
            k: compute_cubical_diagrams(v, channel_name=k, min_persistence=0.015)
            for k, v in f_noi.items()
        }
        mfp_noise_vecs.append(vectorize_image_diagrams(d_noi, cfg=vec_cfg, return_grouped=False))

        d_coup = diags["coupled_super_01"]
        h0_c = d_coup.get(0, np.empty((0, 2)))
        h1_c = d_coup.get(1, np.empty((0, 2)))
        h0_pers = (h0_c[:, 1] - h0_c[:, 0]) if len(h0_c) else np.zeros(0)
        h1_pers = (h1_c[:, 1] - h1_c[:, 0]) if len(h1_c) else np.zeros(0)
        h0_pers = h0_pers[np.isfinite(h0_pers)]
        h1_pers = h1_pers[np.isfinite(h1_pers)]

        per_image_rows.append(
            {
                "label": label,
                "file": path.name,
                "beta0_coupled": int(len(h0_pers)),
                "beta1_coupled": int(len(h1_pers)),
                "total_pers_coupled": float(np.sum(h0_pers) + np.sum(h1_pers)),
                "max_pers_coupled": float(
                    max(
                        float(np.max(h0_pers)) if len(h0_pers) else 0.0,
                        float(np.max(h1_pers)) if len(h1_pers) else 0.0,
                    )
                ),
                "mfp_time_ms": float(t_ms),
            }
        )

    # 2. Existing Baselines feature extraction & invariance
    single_tda = SingleFiltrationTDA(n_jobs=1)
    wect = WECTClassifier(n_angles=8)
    hog = HOGRBFSVM()
    lbp = LBPRandomForest()
    slic = SuperpixelGNNBaseline(n_segments=32, hidden_dim=32)

    baselines: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for name, extractor in [
        ("Single-TDA", single_tda.featurize),
        ("WECT", wect.featurize),
        ("HOG-SVM", hog.featurize),
        ("LBP-RF", lbp.featurize),
    ]:
        t0 = time.perf_counter()
        f_clean = extractor(imgs_64)
        ms_per_img = (time.perf_counter() - t0) * 1000.0 / len(imgs_64)
        f_rot = extractor(imgs_rot)
        f_noi = extractor(imgs_noise)
        baselines[name] = (f_clean, f_rot, f_noi, ms_per_img)

    # SLIC-GAT node feature representation
    t0 = time.perf_counter()
    node_c, _, _ = slic.build_batch_tensors(imgs_64)
    slic_ms = (time.perf_counter() - t0) * 1000.0 / len(imgs_64)
    node_r, _, _ = slic.build_batch_tensors(imgs_rot)
    node_n, _, _ = slic.build_batch_tensors(imgs_noise)
    # Pool node features per image for invariance comparison
    baselines["SLIC-GAT"] = (
        node_c.mean(axis=1),
        node_r.mean(axis=1),
        node_n.mean(axis=1),
        slic_ms,
    )

    # 3. Pretrained ResNet-18 (ImageNet zero-shot labels + penultimate feature stability)
    weights = ResNet18_Weights.DEFAULT
    categories = weights.meta["categories"]
    preprocess = weights.transforms()
    net = resnet18(weights=weights)
    net.eval()

    captured: list[torch.Tensor] = []

    def _hook(_m: Any, inp: Any, _out: Any) -> None:
        captured.append(inp[0].detach())

    handle = net.fc.register_forward_hook(_hook)
    resnet_clean_emb: list[np.ndarray] = []
    resnet_rot_emb: list[np.ndarray] = []
    resnet_noi_emb: list[np.ndarray] = []
    resnet_preds: list[dict[str, Any]] = []
    t_res_total = 0.0

    try:
        for idx, (_lbl, path) in enumerate(specs):
            pil224 = _load_rgb_224(path)
            pil_rot = pil224.rotate(90)
            arr_noi = np.clip(
                np.asarray(pil224, dtype=np.float32) + rng.normal(0.0, 12.0, (224, 224, 3)),
                0,
                255,
            ).astype(np.uint8)
            pil_noi = Image.fromarray(arr_noi)

            with torch.no_grad():
                captured.clear()
                t0 = time.perf_counter()
                logits = net(preprocess(pil224).unsqueeze(0))
                t_res_total += (time.perf_counter() - t0) * 1000.0
                probs = torch.softmax(logits[0], dim=0)
                top_idx = int(torch.argmax(probs).item())
                resnet_clean_emb.append(captured[0][0].numpy().copy())
                resnet_preds.append(
                    {
                        "top1_label": categories[top_idx],
                        "top1_prob": float(probs[top_idx].item()),
                    }
                )

                captured.clear()
                _ = net(preprocess(pil_rot).unsqueeze(0))
                resnet_rot_emb.append(captured[0][0].numpy().copy())

                captured.clear()
                _ = net(preprocess(pil_noi).unsqueeze(0))
                resnet_noi_emb.append(captured[0][0].numpy().copy())
    finally:
        handle.remove()

    for idx, row in enumerate(per_image_rows):
        row["resnet18_top1"] = resnet_preds[idx]["top1_label"]
        row["resnet18_conf"] = resnet_preds[idx]["top1_prob"]

    # Summarize rotation & noise cosine stability across all 5 real-world photos
    invariance_summary: dict[str, dict[str, float]] = {}

    mfp_rot_cos = [
        _cos_sim(mfp_vecs[i], mfp_rot_vecs[i]) for i in range(len(specs))
    ]
    mfp_noi_cos = [
        _cos_sim(mfp_vecs[i], mfp_noise_vecs[i]) for i in range(len(specs))
    ]
    invariance_summary["MFP-TDA (Ours)"] = {
        "rot90_cosine": float(np.mean(mfp_rot_cos)),
        "noise_cosine": float(np.mean(mfp_noi_cos)),
        "ms_per_img": float(np.mean([r["mfp_time_ms"] for r in per_image_rows])),
        "feature_dim": int(len(mfp_vecs[0])),
    }

    for bname, (fc, fr, fn, bms) in baselines.items():
        rc = [_cos_sim(fc[i], fr[i]) for i in range(len(specs))]
        nc = [_cos_sim(fc[i], fn[i]) for i in range(len(specs))]
        invariance_summary[bname] = {
            "rot90_cosine": float(np.mean(rc)),
            "noise_cosine": float(np.mean(nc)),
            "ms_per_img": float(bms),
            "feature_dim": int(fc.shape[1]),
        }

    res_rc = [_cos_sim(resnet_clean_emb[i], resnet_rot_emb[i]) for i in range(len(specs))]
    res_nc = [_cos_sim(resnet_clean_emb[i], resnet_noi_emb[i]) for i in range(len(specs))]
    invariance_summary["Pretrained-ResNet18"] = {
        "rot90_cosine": float(np.mean(res_rc)),
        "noise_cosine": float(np.mean(res_nc)),
        "ms_per_img": float(t_res_total / len(specs)),
        "feature_dim": int(len(resnet_clean_emb[0])),
    }

    # 4. Generate 5-image Multi-Filtration Overlay Figure (4 rows x 5 cols)
    fig, axes = plt.subplots(4, 5, figsize=(13.5, 9.6), dpi=300)
    row_titles = [
        "Input + H0/H1",
        r"Intensity ($\Phi_{\mathrm{sup}}$)",
        r"Curvature ($\Phi_{\kappa}$)",
        r"Coupled ($\Phi_{0.50}$)",
    ]
    for col, (lbl, _) in enumerate(specs):
        im = imgs_64[col]
        flds = extract_all_filtrations(im, config=filt_cfg, channels=("int", "curv", "coupled"))
        gens = extract_critical_generators(flds["coupled_super_01"], top_k=3, homology_dims=(0, 1))

        ax0 = axes[0, col]
        ax0.imshow(im)
        for idx_g, g in enumerate(gens.get(0, [])):
            r, c = g["birth_rc"]
            ax0.scatter(
                c,
                r,
                s=45,
                facecolors="none",
                edgecolors="#ff3b30",
                linewidths=1.5,
                label=r"$H_0$" if (col == 0 and idx_g == 0) else None,
            )
        for idx_g, g in enumerate(gens.get(1, [])):
            if g.get("death_rc") is None:
                continue
            r, c = g["death_rc"]
            ax0.scatter(
                c,
                r,
                s=50,
                marker="^",
                facecolors="none",
                edgecolors="#00e5ff",
                linewidths=1.5,
                label=r"$H_1$" if (col == 0 and idx_g == 0) else None,
            )
        ax0.set_title(lbl, fontsize=9.0, fontweight="bold")
        if col == 0:
            ax0.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.85)
        ax0.set_xticks([])
        ax0.set_yticks([])

        for r_idx, ch_key in enumerate(["int_super", "curv_super", "coupled_super_01"], start=1):
            ax = axes[r_idx, col]
            ax.imshow(flds[ch_key], cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])

    for r_idx, r_ttl in enumerate(row_titles):
        axes[r_idx, 0].set_ylabel(r_ttl, fontsize=9.0, fontweight="bold")

    fig.suptitle(
        "Real-World Captured Images: Multi-Filtration Decomposition & Critical H0/H1 Localization",
        fontsize=11.5,
        y=0.995,
    )
    plt.tight_layout()
    fig_out = Path("paper/prl_submission/real_world_overlays.pdf")
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out, bbox_inches="tight", dpi=300)
    plt.close(fig)

    # 5. Generate 1 side-by-side full comparison figure per real-world image (2 rows x 5 cols)
    compare_pdfs: list[str] = []
    for idx, (lbl, path) in enumerate(specs):
        im = imgs_64[idx]
        gray = rgb2gray(im)
        flds = extract_all_filtrations(im, config=filt_cfg, channels=("int", "curv", "coupled"))
        d_coup = compute_cubical_diagrams(
            flds["coupled_super_01"], channel_name="coupled_super_01", min_persistence=0.015
        )
        gens = extract_critical_generators(flds["coupled_super_01"], top_k=4, homology_dims=(0, 1))

        # Existing models outputs for this single image
        wect_vec = wect.featurize(im[None])[0].reshape(wect.n_angles, -1)
        _, hog_vis = sk_hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            visualize=True,
        )
        lbp_map = local_binary_pattern((gray * 255).astype(np.uint8), P=8, R=1, method="uniform")
        slic_seg = sk_slic(im, n_segments=32, compactness=10.0, start_label=0)
        slic_vis = mark_boundaries(im.astype(np.float32) / 255.0, slic_seg, color=(0.0, 0.9, 1.0))

        # ResNet-18 gradient saliency on 224x224 input
        pil224 = _load_rgb_224(path)
        x_sal = preprocess(pil224).unsqueeze(0).requires_grad_(True)
        logits_sal = net(x_sal)
        top_idx = int(torch.argmax(logits_sal[0]).item())
        logits_sal[0, top_idx].backward()
        sal_map = x_sal.grad.detach().abs().max(dim=1)[0][0].cpu().numpy()
        sal_map = (sal_map - sal_map.min()) / (sal_map.max() - sal_map.min() + 1e-8)

        fig_c, axc = plt.subplots(2, 5, figsize=(15.0, 6.2), dpi=300)

        # Row 1: Input + MFP-TDA
        ax0 = axc[0, 0]
        ax0.imshow(im)
        for ig, g in enumerate(gens.get(0, [])):
            r, c = g["birth_rc"]
            ax0.scatter(
                c, r, s=48, facecolors="none", edgecolors="#ff3b30", linewidths=1.5,
                label=r"$H_0$" if ig == 0 else None,
            )
        for ig, g in enumerate(gens.get(1, [])):
            if g.get("death_rc") is None:
                continue
            r, c = g["death_rc"]
            ax0.scatter(
                c, r, s=52, marker="^", facecolors="none", edgecolors="#00e5ff", linewidths=1.5,
                label=r"$H_1$" if ig == 0 else None,
            )
        ax0.set_title(
            f"Input + MFP-TDA\n($\\beta_0$={per_image_rows[idx]['beta0_coupled']}, $\\beta_1$={per_image_rows[idx]['beta1_coupled']})",
            fontsize=8.5, fontweight="bold",
        )
        ax0.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.85)
        ax0.set_xticks([])
        ax0.set_yticks([])

        axc[0, 1].imshow(flds["int_super"], cmap="viridis")
        axc[0, 1].set_title("Single-TDA / Intensity\n($\\Phi_{\\mathrm{sup}}$ only)", fontsize=8.5, fontweight="bold")
        axc[0, 1].set_xticks([])
        axc[0, 1].set_yticks([])

        axc[0, 2].imshow(flds["curv_super"], cmap="viridis")
        axc[0, 2].set_title("MFP-TDA: Curvature\n($\\Phi_{\\kappa}$, glare-invariant)", fontsize=8.5, fontweight="bold")
        axc[0, 2].set_xticks([])
        axc[0, 2].set_yticks([])

        axc[0, 3].imshow(flds["coupled_super_01"], cmap="viridis")
        axc[0, 3].set_title("MFP-TDA: Coupled\n($\\Phi_{0.50}$ fused field)", fontsize=8.5, fontweight="bold")
        axc[0, 3].set_xticks([])
        axc[0, 3].set_yticks([])

        ax_pd = axc[0, 4]
        h0_pts = d_coup.get(0, np.empty((0, 2)))
        h1_pts = d_coup.get(1, np.empty((0, 2)))
        if len(h0_pts):
            ax_pd.scatter(h0_pts[:, 0], h0_pts[:, 1], s=18, c="#ff3b30", alpha=0.85, label=r"$H_0$")
        if len(h1_pts):
            ax_pd.scatter(h1_pts[:, 0], h1_pts[:, 1], s=22, marker="^", c="#007aff", alpha=0.85, label=r"$H_1$")
        ax_pd.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
        ax_pd.set_xlim(0, 1)
        ax_pd.set_ylim(0, 1)
        ax_pd.set_xlabel("Birth", fontsize=7.5)
        ax_pd.set_ylabel("Death", fontsize=7.5)
        ax_pd.tick_params(labelsize=6.5)
        ax_pd.set_title("MFP-TDA: Coupled PD\n(Topological summary)", fontsize=8.5, fontweight="bold")
        ax_pd.legend(loc="lower right", fontsize=6.5, frameon=True)

        # Row 2: All Existing Comparator Models
        ax_wect = axc[1, 0]
        t_axis = np.linspace(0, 1, wect_vec.shape[1])
        for ang_i in range(wect_vec.shape[0]):
            ax_wect.plot(t_axis, wect_vec[ang_i], lw=0.9, alpha=0.7)
        ax_wect.set_xlabel("Threshold $t$", fontsize=7.5)
        ax_wect.set_ylabel("Euler $\\chi$", fontsize=7.5)
        ax_wect.tick_params(labelsize=6.5)
        ax_wect.set_title("WECT (8-Angle)\n(Euler curves only)", fontsize=8.5, fontweight="bold")

        axc[1, 1].imshow(hog_vis, cmap="inferno")
        axc[1, 1].set_title("HOG-SVM\n(Orientation-sensitive)", fontsize=8.5, fontweight="bold")
        axc[1, 1].set_xticks([])
        axc[1, 1].set_yticks([])

        axc[1, 2].imshow(lbp_map, cmap="magma")
        axc[1, 2].set_title("LBP-RF\n(Noise-sensitive texture)", fontsize=8.5, fontweight="bold")
        axc[1, 2].set_xticks([])
        axc[1, 2].set_yticks([])

        axc[1, 3].imshow(slic_vis)
        axc[1, 3].set_title("SLIC-GAT\n(32 superpixel graph)", fontsize=8.5, fontweight="bold")
        axc[1, 3].set_xticks([])
        axc[1, 3].set_yticks([])

        ax_res = axc[1, 4]
        ax_res.imshow(np.asarray(pil224))
        ax_res.imshow(sal_map, cmap="jet", alpha=0.45)
        r_pred = resnet_preds[idx]
        ax_res.set_title(
            f"ResNet-18 Saliency\n\"{r_pred['top1_label']}\" ({r_pred['top1_prob']*100:.1f}%)",
            fontsize=8.5, fontweight="bold",
        )
        ax_res.set_xticks([])
        ax_res.set_yticks([])

        fig_c.suptitle(
            f"{lbl}: Side-by-Side Comparison of MFP-TDA (Ours) vs. All Existing Models",
            fontsize=11.0, fontweight="bold", y=0.99,
        )
        plt.tight_layout()
        c_out = Path(f"paper/prl_submission/real_world_compare_{idx + 1}.pdf")
        fig_c.savefig(c_out, bbox_inches="tight", dpi=300)
        plt.close(fig_c)
        compare_pdfs.append(str(c_out))

    payload = {
        "per_image": per_image_rows,
        "invariance_summary": invariance_summary,
        "overlay_pdf": str(fig_out),
        "compare_pdfs": compare_pdfs,
    }
    Path("results/real_world_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[RealWorld] Saved results/real_world_eval.json and", fig_out)
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    run_real_world_eval()
