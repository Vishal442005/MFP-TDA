"""Unsupervised topological lesion/ring localization without bounding-box annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.prepare_datasets import build_configs_from_yaml, load_yaml_config
from mfptda.filtrations import extract_all_filtrations
from mfptda.persistence import extract_critical_generators


def generate_localization_phantoms(
    n_samples: int = 80,
    image_size: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create phantom medical-like images with known focal lesions (H0) and lumen rings (H1).

    Returns (images_uint8, lesion_masks_bool, ring_masks_bool).
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    images = []
    lesion_masks = []
    ring_masks = []

    for _ in range(n_samples):
        # Smooth anatomical background gradient
        bg = 0.25 + 0.15 * np.sin(yy / 16.0) * np.cos(xx / 18.0)

        # Focal hyperintense lesion (H0 target)
        ly = rng.uniform(14.0, image_size - 14.0)
        lx = rng.uniform(14.0, image_size - 14.0)
        lr = rng.uniform(4.5, 7.5)
        dist_l = np.sqrt((yy - ly) ** 2 + (xx - lx) ** 2)
        lesion = 0.65 * np.exp(-((dist_l / lr) ** 4))
        lesion_mask = dist_l <= (lr + 2.0)

        # Ring / cavity placed away from lesion (H1 loop target)
        while True:
            ry = rng.uniform(14.0, image_size - 14.0)
            rx = rng.uniform(14.0, image_size - 14.0)
            if np.hypot(ry - ly, rx - lx) > 20.0:
                break
        rr = rng.uniform(6.0, 9.0)
        dist_r = np.sqrt((yy - ry) ** 2 + (xx - rx) ** 2)
        ring = 0.65 * np.exp(-(((dist_r - rr) / 2.2) ** 2))
        ring_mask = dist_r <= (rr + 3.0)

        img = bg + lesion + ring + rng.normal(0.0, 0.03, size=(image_size, image_size))
        img = np.clip(img, 0.0, 1.0)
        images.append((img * 255.0).astype(np.uint8))
        lesion_masks.append(lesion_mask)
        ring_masks.append(ring_mask)

    return (
        np.stack(images, axis=0),
        np.stack(lesion_masks, axis=0),
        np.stack(ring_masks, axis=0),
    )


def evaluate_localization(
    config_path: str | Path = "configs/default.yaml",
    output_path: str | Path = "results/localization.json",
    n_samples: int = 80,
    top_k: int = 3,
    seed: int = 42,
) -> dict[str, object]:
    """Evaluate zero-shot pointing-game hit rate of critical H0/H1 generators vs baselines."""
    cfg = load_yaml_config(config_path)
    filt_cfg, _, _ = build_configs_from_yaml(cfg)

    images, lesion_masks, ring_masks = generate_localization_phantoms(
        n_samples=n_samples, image_size=64, seed=seed
    )
    rng = np.random.default_rng(seed)
    h, w = images.shape[1], images.shape[2]

    channels_to_eval = ["int_super", "curv_super", "coupled_super_01"]
    results: dict[str, dict[str, float]] = {}

    for ch in channels_to_eval:
        h0_hits_top1 = 0
        h0_hits_topk = 0
        h1_hits_top1 = 0
        h1_hits_topk = 0
        union_hits_topk = 0
        valid_h0 = 0
        valid_h1 = 0

        for idx in range(n_samples):
            fields = extract_all_filtrations(
                images[idx], config=filt_cfg, channels=("int", "curv", "coupled")
            )
            if ch not in fields:
                continue
            gens = extract_critical_generators(fields[ch], top_k=top_k, homology_dims=(0, 1))
            union_mask = lesion_masks[idx] | ring_masks[idx]

            g0 = gens.get(0, [])
            if g0:
                valid_h0 += 1
                pts0 = [tuple(g["birth_rc"]) for g in g0]
                if lesion_masks[idx][pts0[0][0], pts0[0][1]] or union_mask[pts0[0][0], pts0[0][1]]:
                    h0_hits_top1 += 1
                if any(union_mask[r, c] for r, c in pts0):
                    h0_hits_topk += 1

            g1 = [g for g in gens.get(1, []) if g.get("death_rc") is not None]
            if g1:
                valid_h1 += 1
                pts1 = [tuple(g["death_rc"]) for g in g1] + [tuple(g["birth_rc"]) for g in g1]
                first_rc = tuple(g1[0]["death_rc"])
                if ring_masks[idx][first_rc[0], first_rc[1]]:
                    h1_hits_top1 += 1
                if any(ring_masks[idx][r, c] for r, c in pts1):
                    h1_hits_topk += 1

            all_pts = [tuple(g["birth_rc"]) for g in g0] + [
                tuple(g["death_rc"]) for g in g1 if g.get("death_rc") is not None
            ]
            if any(union_mask[r, c] for r, c in all_pts):
                union_hits_topk += 1

        results[ch] = {
            "h0_top1_union_hit": h0_hits_top1 / max(1, valid_h0),
            "h0_topk_union_hit": h0_hits_topk / max(1, valid_h0),
            "h1_top1_ring_hit": h1_hits_top1 / max(1, valid_h1),
            "h1_topk_ring_hit": h1_hits_topk / max(1, valid_h1),
            "combined_topk_hit": union_hits_topk / max(1, n_samples),
        }

    # Chance & naive intensity-argmax baselines
    rand_hits = 0
    center_hits = 0
    area_frac = float(np.mean(lesion_masks | ring_masks))
    for idx in range(n_samples):
        union_mask = lesion_masks[idx] | ring_masks[idx]
        pts = [(int(rng.integers(0, h)), int(rng.integers(0, w))) for _ in range(top_k)]
        if any(union_mask[r, c] for r, c in pts):
            rand_hits += 1
        if union_mask[h // 2, w // 2]:
            center_hits += 1

    payload = {
        "n_samples": n_samples,
        "top_k": top_k,
        "mask_area_fraction": area_frac,
        "random_topk_hit": rand_hits / max(1, n_samples),
        "center_prior_hit": center_hits / max(1, n_samples),
        "channels": results,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unsupervised H0/H1 localization experiment.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/localization.json")
    parser.add_argument("--n-samples", type=int, default=80)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    res = evaluate_localization(
        config_path=args.config,
        output_path=args.output,
        n_samples=args.n_samples,
        top_k=args.top_k,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
