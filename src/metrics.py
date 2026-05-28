"""Identification / verification metrics for palmprint matching.

All scoring uses cosine similarity between L2-normalised embeddings: a higher
score = a stronger match. Inputs are NumPy arrays unless stated otherwise.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_curve


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return ``a @ b.T`` after row-wise L2 normalisation."""
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a @ b.T


def build_pairs(
    probe_labels: np.ndarray,
    gallery_labels: np.ndarray,
    sim_matrix: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flatten the (probe, gallery) similarity matrix into score / label arrays.

    Returns
    -------
    scores : np.ndarray, shape (P*G,)
    labels : np.ndarray, shape (P*G,) with 1 for genuine, 0 for impostor.
    """
    pairs_label = (probe_labels[:, None] == gallery_labels[None, :]).astype(np.int8)
    return sim_matrix.reshape(-1), pairs_label.reshape(-1)


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Equal Error Rate.

    Returns ``(eer, threshold)`` -- the threshold at which FAR == FRR.
    """
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    diff = fnr - fpr
    sign_change = np.where(np.diff(np.sign(diff)))[0]
    if len(sign_change) == 0:
        i = int(np.argmin(np.abs(diff)))
        return float((fnr[i] + fpr[i]) / 2.0), float(thr[i])
    i = int(sign_change[0])
    # linear interpolation for sub-bin precision
    a, b = diff[i], diff[i + 1]
    if (b - a) == 0:
        eer = (fnr[i] + fpr[i]) / 2.0
        threshold = thr[i]
    else:
        t = a / (a - b)
        eer = float((fnr[i] + t * (fnr[i + 1] - fnr[i]) + fpr[i] + t * (fpr[i + 1] - fpr[i])) / 2.0)
        threshold = float(thr[i] + t * (thr[i + 1] - thr[i]))
    return eer, threshold


def compute_tar_at_far(scores: np.ndarray, labels: np.ndarray, far_targets: Sequence[float]) -> Dict[float, float]:
    """For each FAR target, return the highest TAR with FAR <= target."""
    if labels.sum() == 0 or labels.sum() == len(labels):
        return {f: float("nan") for f in far_targets}
    fpr, tpr, _ = roc_curve(labels, scores)
    out = {}
    for target in far_targets:
        ok = fpr <= target
        if ok.any():
            out[target] = float(tpr[ok].max())
        else:
            out[target] = float("nan")
    return out


def compute_rank1(
    probe_feats: np.ndarray,
    gallery_feats: np.ndarray,
    probe_labels: np.ndarray,
    gallery_labels: np.ndarray,
) -> float:
    """Closed-set Rank-1 accuracy. Falls back to NaN if any side is empty."""
    if probe_feats.size == 0 or gallery_feats.size == 0:
        return float("nan")
    sim = cosine_similarity(probe_feats, gallery_feats)
    pred_idx = np.argmax(sim, axis=1)
    pred_labels = gallery_labels[pred_idx]
    return float((pred_labels == probe_labels).mean())


def evaluate_match(
    probe_feats: np.ndarray,
    probe_labels: np.ndarray,
    gallery_feats: np.ndarray,
    gallery_labels: np.ndarray,
    far_targets: Sequence[float] = (1e-2, 1e-3, 1e-4),
) -> Dict[str, float]:
    """Compute EER, Rank-1/ACC, TAR@FAR for a given probe/gallery split."""
    sim = cosine_similarity(probe_feats, gallery_feats)
    scores, pair_labels = build_pairs(probe_labels, gallery_labels, sim)
    eer, thr = compute_eer(scores, pair_labels)
    tar = compute_tar_at_far(scores, pair_labels, far_targets)
    rank1 = compute_rank1(probe_feats, gallery_feats, probe_labels, gallery_labels)
    out = {"ACC": rank1, "EER": eer, "EER_threshold": thr, "Rank1": rank1}
    for f, v in tar.items():
        out[f"TAR@FAR={f:g}"] = v
    return out


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    feature_key: str = "bn_feat",
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, np.ndarray]:
    """Run the model over a DataLoader and return ``feats`` + per-sample meta."""
    model.eval()
    feats, ids, idxs, specs = [], [], [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        if amp_dtype is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                emb = model.extract_embedding(x, mode=feature_key)
        else:
            emb = model.extract_embedding(x, mode=feature_key)
        feats.append(emb.float().cpu().numpy())
        ids.append(batch["class_id"].numpy())
        idxs.append(batch["idx"].numpy())
        specs.extend(batch["spectrum"])
    return {
        "feats": np.concatenate(feats, axis=0),
        "class_ids": np.concatenate(ids, axis=0),
        "idxs": np.concatenate(idxs, axis=0),
        "spectra": np.array(specs),
    }
