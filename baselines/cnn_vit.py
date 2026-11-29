"""CNN and Vision Transformer baselines (4 GB VRAM safe with FP16 AMP & CPU fallback)."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from torchvision import models

from mfptda.filtrations import normalize_image


class ViTTiny(nn.Module):
    """Lightweight ViT-Tiny (dim=192, heads=3, depth=6) patch-box transformer."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_chans: int = 3,
        num_classes: int = 2,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(
                x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
            )
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tok = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tok, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0]))


def build_vision_backbone(
    arch: str,
    num_classes: int,
    pretrained: bool = False,
    img_size: int = 64,
) -> nn.Module:
    """Instantiate ResNet-18, MobileNetV3-Small, ConvNeXt-Tiny, Swin-Tiny, or ViT-Tiny."""
    weights = "DEFAULT" if pretrained else None
    if arch == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    if arch == "convnext_tiny":
        model = models.convnext_tiny(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    if arch == "swin_t":
        model = models.swin_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model
    if arch == "vit_tiny":
        return ViTTiny(
            img_size=img_size,
            patch_size=8 if img_size <= 64 else 16,
            num_classes=num_classes,
        )
    raise ValueError(f"Unsupported vision architecture: {arch}")


def _images_to_tensor(images: np.ndarray, target_size: int | None = None) -> torch.Tensor:
    """Convert (N, H, W[, C]) numpy batch to normalized float32 tensor (N, 3, H, W)."""
    imgs = np.asarray(images)
    out = np.empty((len(imgs), 3, imgs.shape[1], imgs.shape[2]), dtype=np.float32)
    for i, im in enumerate(imgs):
        arr = normalize_image(im).astype(np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        out[i] = np.transpose(arr[:, :, :3], (2, 0, 1))
    tensor = torch.from_numpy(out)
    if target_size is not None and (
        tensor.shape[-1] != target_size or tensor.shape[-2] != target_size
    ):
        tensor = F.interpolate(
            tensor, size=(target_size, target_size), mode="bilinear", align_corners=False
        )
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    return (tensor - mean) / std


def _augment_batch(xb: torch.Tensor) -> torch.Tensor:
    """Lightweight geometric + noise augmentation for Regime C augmented-CNN comparison."""
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[-1])
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[-2])
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        xb = torch.rot90(xb, k=k, dims=[-2, -1])
    if torch.rand(1).item() < 0.5:
        xb = xb + 0.05 * torch.randn_like(xb)
    return xb


class TorchVisionBaseline(BaseEstimator, ClassifierMixin):
    """Unified FP16/CPU trainer for CNN and Transformer baselines."""

    def __init__(
        self,
        arch: str = "resnet18",
        pretrained: bool = False,
        augment: bool = False,
        epochs: int = 20,
        batch_size: int = 32,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        patience: int = 6,
        random_state: int = 42,
    ) -> None:
        self.arch = arch
        self.pretrained = pretrained
        self.augment = augment
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.random_state = random_state

    def fit(self, images: np.ndarray, y: np.ndarray) -> TorchVisionBaseline:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = len(self.classes_)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp_ = self.device_.type == "cuda"

        target_size = 224 if (self.pretrained or self.arch == "swin_t") else int(images.shape[1])
        self.target_size_ = target_size

        self.model_ = build_vision_backbone(
            self.arch, num_classes=n_classes, pretrained=self.pretrained, img_size=target_size
        ).to(self.device_)

        x_all = _images_to_tensor(images, target_size=target_size)
        y_all = torch.tensor(y_idx, dtype=torch.long)

        n_total = len(y_idx)
        rng = np.random.default_rng(self.random_state)
        perm = rng.permutation(n_total)
        val_n = max(1, int(0.15 * n_total)) if n_total >= 20 else 0
        val_idx = perm[:val_n]
        tr_idx = perm[val_n:] if val_n > 0 else perm

        counts = np.bincount(y_idx[tr_idx], minlength=n_classes).astype(np.float32)
        cls_w = torch.tensor(
            len(tr_idx) / (n_classes * np.maximum(counts, 1.0)),
            dtype=torch.float32,
            device=self.device_,
        )
        criterion = nn.CrossEntropyLoss(weight=cls_w)
        eff_lr = 1e-3 if self.arch == "mobilenet_v3_small" else self.lr
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=eff_lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(self.epochs, 1))
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp_)

        tr_ds = torch.utils.data.TensorDataset(x_all[tr_idx], y_all[tr_idx])
        eff_bs = min(self.batch_size, len(tr_idx))
        drop_last = len(tr_idx) > eff_bs and (len(tr_idx) % eff_bs == 1)
        tr_loader = torch.utils.data.DataLoader(
            tr_ds, batch_size=eff_bs, shuffle=True, drop_last=drop_last
        )

        best_loss = float("inf")
        best_state = copy.deepcopy(self.model_.state_dict())
        no_imp = 0

        for _ in range(self.epochs):
            self.model_.train()
            for xb, yb in tr_loader:
                xb = xb.to(self.device_)
                yb = yb.to(self.device_)
                if self.augment:
                    xb = _augment_batch(xb)
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=self.use_amp_):
                    logits = self.model_(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            if val_n > 0:
                self.model_.eval()
                with torch.no_grad():
                    vx = x_all[val_idx].to(self.device_)
                    vy = y_all[val_idx].to(self.device_)
                    v_loss = float(criterion(self.model_(vx), vy).item())
                if v_loss < best_loss - 1e-4:
                    best_loss = v_loss
                    best_state = copy.deepcopy(self.model_.state_dict())
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= self.patience:
                        break

        if val_n > 0:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        if self.device_.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        x_all = _images_to_tensor(images, target_size=self.target_size_)
        ds = torch.utils.data.TensorDataset(x_all)
        loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False)
        logits_list: list[np.ndarray] = []
        self.model_.eval()
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(self.device_)
                logits_list.append(self.model_(xb).cpu().numpy())
        return softmax(np.vstack(logits_list), axis=1)

    def predict(self, images: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(images)
        return self.classes_[np.argmax(probs, axis=1)]

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model_.parameters() if p.requires_grad)
