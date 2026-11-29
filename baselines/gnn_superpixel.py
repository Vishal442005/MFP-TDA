"""SLIC Superpixel Graph + GAT / GraphSAGE baselines (superpixel-box paradigm)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from scipy.special import softmax
from skimage.segmentation import slic
from sklearn.base import BaseEstimator, ClassifierMixin

from mfptda.filtrations import normalize_image


def image_to_superpixel_graph(
    image: np.ndarray, n_segments: int = 32, compactness: float = 10.0
) -> tuple[np.ndarray, np.ndarray]:
    """Build a SLIC superpixel node-feature matrix X (V, 9) and adjacency matrix A (V, V)."""
    arr = normalize_image(image)
    if arr.ndim == 2:
        arr_rgb = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.shape[2] == 1:
        arr_rgb = np.repeat(arr, 3, axis=2)
    else:
        arr_rgb = arr[:, :, :3]

    h, w = arr_rgb.shape[:2]
    segments = slic(
        arr_rgb, n_segments=n_segments, compactness=compactness, start_label=0, channel_axis=-1
    )
    n_nodes = int(segments.max()) + 1
    yy, xx = np.mgrid[0:h, 0:w]
    yy_n = yy / max(h - 1, 1)
    xx_n = xx / max(w - 1, 1)

    feats = np.zeros((n_nodes, 9), dtype=np.float32)
    for nid in range(n_nodes):
        mask = segments == nid
        if not np.any(mask):
            continue
        pix = arr_rgb[mask]
        feats[nid, 0:3] = pix.mean(axis=0)
        feats[nid, 3:6] = pix.std(axis=0)
        feats[nid, 6] = float(yy_n[mask].mean())
        feats[nid, 7] = float(xx_n[mask].mean())
        feats[nid, 8] = float(np.mean(mask))

    adj = np.eye(n_nodes, dtype=np.float32)
    pairs_h = np.stack([segments[:, :-1], segments[:, 1:]], axis=-1).reshape(-1, 2)
    pairs_v = np.stack([segments[:-1, :], segments[1:, :]], axis=-1).reshape(-1, 2)
    pairs = np.vstack([pairs_h, pairs_v])
    diff = pairs[pairs[:, 0] != pairs[:, 1]]
    if len(diff) > 0:
        adj[diff[:, 0], diff[:, 1]] = 1.0
        adj[diff[:, 1], diff[:, 0]] = 1.0
    return feats, adj


class _GraphSAGEBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        neigh = (adj @ x) / deg
        return F.relu(self.lin_self(x) + self.lin_neigh(neigh))


class _GATBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_l = nn.Linear(out_dim, 1, bias=False)
        self.attn_r = nn.Linear(out_dim, 1, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        e = F.leaky_relu(self.attn_l(h) + self.attn_r(h).transpose(-1, -2), negative_slope=0.2)
        e = e.masked_fill(adj <= 0, -1e9)
        alpha = torch.softmax(e, dim=-1)
        return F.elu(alpha @ h)


class _SuperpixelGNNNet(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden_dim: int, n_classes: int) -> None:
        super().__init__()
        block = _GATBlock if kind == "gat" else _GraphSAGEBlock
        self.g1 = block(in_dim, hidden_dim)
        self.g2 = block(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.g1(x, adj)
        h = self.g2(h, adj)
        m = mask.unsqueeze(-1)
        mean_pool = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        max_pool = h.masked_fill(m <= 0, -1e9).max(dim=1).values
        return self.head(torch.cat([mean_pool, max_pool], dim=-1))


class SuperpixelGNNBaseline(BaseEstimator, ClassifierMixin):
    """SLIC Superpixel Graph + GAT or GraphSAGE classifier."""

    def __init__(
        self,
        kind: str = "gat",
        n_segments: int = 32,
        hidden_dim: int = 64,
        epochs: int = 20,
        lr: float = 1e-3,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.kind = kind
        self.n_segments = n_segments
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.n_jobs = n_jobs
        self.random_state = random_state

    def build_batch_tensors(
        self, images: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        graphs = Parallel(n_jobs=self.n_jobs)(
            delayed(image_to_superpixel_graph)(im, self.n_segments) for im in images
        )
        max_v = max(g[0].shape[0] for g in graphs)
        n = len(graphs)
        x_pad = np.zeros((n, max_v, 9), dtype=np.float32)
        a_pad = np.zeros((n, max_v, max_v), dtype=np.float32)
        mask = np.zeros((n, max_v), dtype=np.float32)
        for i, (x, a) in enumerate(graphs):
            v = x.shape[0]
            x_pad[i, :v] = x
            a_pad[i, :v, :v] = a
            mask[i, :v] = 1.0
        return torch.from_numpy(x_pad), torch.from_numpy(a_pad), torch.from_numpy(mask)

    def fit_tensors(
        self,
        tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        y: np.ndarray,
    ) -> SuperpixelGNNBaseline:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = len(self.classes_)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        x_t, a_t, m_t = tensors
        y_t = torch.tensor(y_idx, dtype=torch.long)

        self.model_ = _SuperpixelGNNNet(
            self.kind, in_dim=9, hidden_dim=self.hidden_dim, n_classes=n_classes
        ).to(self.device_)

        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float32)
        cls_w = torch.tensor(
            len(y_idx) / (n_classes * np.maximum(counts, 1.0)),
            dtype=torch.float32,
            device=self.device_,
        )
        criterion = nn.CrossEntropyLoss(weight=cls_w)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)

        ds = torch.utils.data.TensorDataset(x_t, a_t, m_t, y_t)
        loader = torch.utils.data.DataLoader(ds, batch_size=min(32, len(y_idx)), shuffle=True)

        self.model_.train()
        for _ in range(self.epochs):
            for xb, ab, mb, yb in loader:
                xb, ab, mb, yb = (
                    xb.to(self.device_),
                    ab.to(self.device_),
                    mb.to(self.device_),
                    yb.to(self.device_),
                )
                optimizer.zero_grad()
                loss = criterion(self.model_(xb, ab, mb), yb)
                loss.backward()
                optimizer.step()

        self.model_.eval()
        return self

    def predict_proba_tensors(
        self, tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> np.ndarray:
        x_t, a_t, m_t = tensors
        ds = torch.utils.data.TensorDataset(x_t, a_t, m_t)
        loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False)
        logits: list[np.ndarray] = []
        self.model_.eval()
        with torch.no_grad():
            for xb, ab, mb in loader:
                logits.append(
                    self.model_(xb.to(self.device_), ab.to(self.device_), mb.to(self.device_))
                    .cpu()
                    .numpy()
                )
        return softmax(np.vstack(logits), axis=1)

    def fit(self, images: np.ndarray, y: np.ndarray) -> SuperpixelGNNBaseline:
        return self.fit_tensors(self.build_batch_tensors(images), y)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self.predict_proba_tensors(self.build_batch_tensors(images))

    def predict(self, images: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(images)
        return self.classes_[np.argmax(probs, axis=1)]

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model_.parameters() if p.requires_grad)
