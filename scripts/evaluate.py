"""Evaluate a trained OpenSpecPalm checkpoint on the CASIA-MS protocols.

Protocols
---------
A : Same-spectrum identification.
    For each spectrum independently, gallery = idx in [1, 2, 3] (session 1),
    probe = idx in [4, 5, 6] (session 2). Reports per-spectrum EER / Rank1 /
    TAR@FAR. This is a sanity check.

B : Cross-spectrum identification (the paper's CASIA-MS Table I setting).
    Gallery in spectrum ``S_g`` (session 1), probe in spectrum ``S_p``
    (session 2), for every ordered pair ``(S_g, S_p)`` with ``S_g != S_p``.
    Reports the full 30-pair grid plus the 16 VIS-NIR head-line pairs
    of FFLNet 2024 Table IV that the paper reports.

C : Multi-spectral fusion.
    For each (identity, idx, hand), average the L2-normalised embeddings
    across all spectra. Gallery/probe split by session as above.

Usage
-----
    python scripts/evaluate.py --ckpt train_log/.../best.pt --protocol B
    python scripts/evaluate.py --ckpt train_log/.../best.pt --protocol all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import (  # noqa: E402
    CASIAMSPalmprint,
    collate_dict,
    default_transforms,
    load_split,
)
from src.metrics import evaluate_match, extract_embeddings  # noqa: E402
from src.model import CrossSpectralDINOv2, LoRAConfig  # noqa: E402
from src.utils import dump_json, load_yaml, setup_logger  # noqa: E402


# The 16 VIS<->NIR directions reported for CASIA-MS in the OpenSpecPalm paper,
# matching FFLNet 2024 TIFS Table IV.
HEADLINE_PAIRS_CASIA: List[Tuple[str, str]] = [
    ("460", "850"), ("850", "460"),
    ("460", "940"), ("940", "460"),
    ("630", "850"), ("850", "630"),
    ("630", "940"), ("940", "630"),
    ("700", "850"), ("850", "700"),
    ("700", "940"), ("940", "700"),
    ("WHT", "850"), ("850", "WHT"),
    ("WHT", "940"), ("940", "WHT"),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", default=None,
                   help="config yaml; defaults to the one stored in the checkpoint")
    p.add_argument("--data_root", default=None,
                   help="override data.root (e.g. when running on a different machine)")
    p.add_argument("--splits_dir", default=None)
    p.add_argument("--spectra", nargs="*", default=None,
                   help="override data.spectra")
    p.add_argument("--img_size", type=int, default=None,
                   help="override data.img_size; useful when source ckpt was trained at a different resolution")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--protocol", default="all", choices=["A", "B", "C", "all"])
    p.add_argument("--feature_key", default="bn_feat", choices=["feat", "bn_feat", "proj"])
    p.add_argument("--gallery_idxs", type=int, nargs="*", default=None,
                   help="default: first 3 indices (1,2,3); pass explicitly to override")
    p.add_argument("--probe_idxs", type=int, nargs="*", default=None,
                   help="default: idx > max(gallery)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--out_dir", default=None,
                   help="defaults to <ckpt parent>/eval_<split>")
    p.add_argument("--dump_features", action="store_true",
                   help="save the extracted features as .npz for offline analysis")
    return p.parse_args()


def load_model_from_ckpt(ckpt_path: Path, cfg, device, logger):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if cfg is None:
        cfg = state["config"]
    mcfg = cfg["model"]
    lora_cfg = LoRAConfig(
        enable=mcfg["lora"]["enable"],
        rank=mcfg["lora"]["rank"],
        alpha=mcfg["lora"]["alpha"],
        dropout=mcfg["lora"].get("dropout", 0.0),
    )
    head_w = state["model"].get("classifier.weight")
    num_classes = int(head_w.shape[0]) if head_w is not None else int(cfg.get("model", {}).get("num_classes", 200))
    model = CrossSpectralDINOv2(
        backbone=mcfg["backbone"],
        pretrained=False,
        num_classes=num_classes,
        img_size=cfg["data"]["img_size"],
        proj_dim=mcfg.get("proj_dim", 128),
        freeze_backbone=mcfg.get("freeze_backbone", True),
        lora=lora_cfg,
        apa_s=cfg["loss"]["apa_s"],
        apa_m=cfg["loss"]["apa_m"],
    )
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    logger.info(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        logger.info(f"  missing example: {missing[:3]}")
    if unexpected:
        logger.info(f"  unexpected example: {unexpected[:3]}")
    model = model.to(device).eval()
    return model, cfg, state


def filter_indices(bundle: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "feats": bundle["feats"][mask],
        "class_ids": bundle["class_ids"][mask],
        "idxs": bundle["idxs"][mask],
        "spectra": bundle["spectra"][mask],
    }


def protocol_A(bundle: Dict[str, np.ndarray], gallery_idxs: Sequence[int], probe_idxs: Sequence[int]):
    out: Dict[str, Dict[str, float]] = {}
    for s in sorted(set(bundle["spectra"].tolist())):
        spec_mask = bundle["spectra"] == s
        sub = filter_indices(bundle, spec_mask)
        g_mask = np.isin(sub["idxs"], gallery_idxs)
        p_mask = np.isin(sub["idxs"], probe_idxs)
        if g_mask.sum() == 0 or p_mask.sum() == 0:
            continue
        m = evaluate_match(
            sub["feats"][p_mask], sub["class_ids"][p_mask],
            sub["feats"][g_mask], sub["class_ids"][g_mask],
        )
        out[s] = m
    return out


def protocol_B(bundle: Dict[str, np.ndarray], gallery_idxs: Sequence[int], probe_idxs: Sequence[int]):
    out: Dict[str, Dict[str, float]] = {}
    spectra = sorted(set(bundle["spectra"].tolist()))
    for g_s in spectra:
        for p_s in spectra:
            if g_s == p_s:
                continue
            g_mask = (bundle["spectra"] == g_s) & np.isin(bundle["idxs"], gallery_idxs)
            p_mask = (bundle["spectra"] == p_s) & np.isin(bundle["idxs"], probe_idxs)
            if g_mask.sum() == 0 or p_mask.sum() == 0:
                continue
            m = evaluate_match(
                bundle["feats"][p_mask], bundle["class_ids"][p_mask],
                bundle["feats"][g_mask], bundle["class_ids"][g_mask],
            )
            out[f"{g_s}->{p_s}"] = m
    return out


def fuse_multi_spectra(bundle: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Average L2-normalised embeddings over all spectra for each (id, idx)."""
    feats = bundle["feats"]
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
    keys = list(zip(bundle["class_ids"].tolist(), bundle["idxs"].tolist()))
    seen: Dict[Tuple[int, int], List[int]] = {}
    for i, k in enumerate(keys):
        seen.setdefault(k, []).append(i)

    fused_feats, fused_ids, fused_idxs = [], [], []
    for (cid, idx), positions in seen.items():
        fused = feats[positions].mean(axis=0)
        fused = fused / (np.linalg.norm(fused) + 1e-12)
        fused_feats.append(fused)
        fused_ids.append(cid)
        fused_idxs.append(idx)
    return {
        "feats": np.stack(fused_feats, axis=0),
        "class_ids": np.array(fused_ids, dtype=np.int64),
        "idxs": np.array(fused_idxs, dtype=np.int64),
        "spectra": np.array(["FUSED"] * len(fused_ids)),
    }


def protocol_C(bundle: Dict[str, np.ndarray], gallery_idxs: Sequence[int], probe_idxs: Sequence[int]):
    fused = fuse_multi_spectra(bundle)
    g_mask = np.isin(fused["idxs"], gallery_idxs)
    p_mask = np.isin(fused["idxs"], probe_idxs)
    m = evaluate_match(
        fused["feats"][p_mask], fused["class_ids"][p_mask],
        fused["feats"][g_mask], fused["class_ids"][g_mask],
    )
    return {"FUSED": m}


def format_table(table_name: str, results: Dict[str, Dict[str, float]]) -> str:
    if not results:
        return f"\n[{table_name}] (empty)\n"
    keys = sorted(next(iter(results.values())).keys())
    header = ["pair"] + keys
    rows = [header]
    for name in sorted(results.keys()):
        m = results[name]
        rows.append([name] + [f"{m[k]:.4f}" if isinstance(m[k], float) else str(m[k]) for k in keys])
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    lines = []
    for r in rows:
        lines.append(" | ".join(c.ljust(widths[i]) for i, c in enumerate(r)))
    sep = "-+-".join("-" * w for w in widths)
    return f"\n[{table_name}]\n" + lines[0] + "\n" + sep + "\n" + "\n".join(lines[1:]) + "\n"


def main():
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir) if args.out_dir else (ckpt_path.parent / f"eval_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("eval", out_dir)
    logger.info(f"[eval] ckpt={ckpt_path}")
    logger.info(f"[eval] out_dir={out_dir}")

    cfg = load_yaml(args.config) if args.config else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, state = load_model_from_ckpt(ckpt_path, cfg, device, logger)

    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.splits_dir:
        cfg["data"]["splits_dir"] = args.splits_dir
    if args.spectra:
        cfg["data"]["spectra"] = list(args.spectra)
    if args.img_size:
        cfg["data"]["img_size"] = int(args.img_size)

    eval_tf = default_transforms(cfg["data"]["img_size"], train=False)
    ids = load_split(cfg["data"]["splits_dir"], args.split)
    dataset = CASIAMSPalmprint(
        root=cfg["data"]["root"], identities=ids,
        spectra=cfg["data"]["spectra"], transform=eval_tf,
    )

    # default idx splits for CASIA-MS (6 captures per palm)
    if args.gallery_idxs is None:
        args.gallery_idxs = [1, 2, 3]
    if args.probe_idxs is None:
        max_idx_seen = max(s.idx for s in dataset.samples)
        args.probe_idxs = list(range(max(args.gallery_idxs) + 1, max_idx_seen + 1))
    logger.info(f"[eval] gallery_idxs={args.gallery_idxs} | probe_idxs={args.probe_idxs}")
    logger.info(f"[data] {args.split} samples={len(dataset)} ids={len(dataset.class_ids)}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_dict,
    )

    amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else None
    bundle = extract_embeddings(model, loader, device, feature_key=args.feature_key, amp_dtype=amp_dtype)
    if args.dump_features:
        np.savez(
            out_dir / f"features_{args.split}.npz",
            feats=bundle["feats"],
            class_ids=bundle["class_ids"],
            idxs=bundle["idxs"],
            spectra=bundle["spectra"],
        )
        logger.info(f"[dump] saved features to {out_dir / f'features_{args.split}.npz'}")

    results: Dict[str, Dict[str, Dict[str, float]]] = {}

    if args.protocol in ("A", "all"):
        results["A_same_spectrum"] = protocol_A(bundle, args.gallery_idxs, args.probe_idxs)
        logger.info(format_table("Protocol A: same-spectrum", results["A_same_spectrum"]))

    if args.protocol in ("B", "all"):
        results["B_cross_spectrum"] = protocol_B(bundle, args.gallery_idxs, args.probe_idxs)
        n_pairs = len(results["B_cross_spectrum"])
        logger.info(format_table(f"Protocol B: cross-spectrum (full {n_pairs} pairs)", results["B_cross_spectrum"]))
        head = {f"{g}->{p}": results["B_cross_spectrum"].get(f"{g}->{p}") for g, p in HEADLINE_PAIRS_CASIA}
        head = {k: v for k, v in head.items() if v is not None}
        logger.info(format_table("Protocol B: HEADLINE 16 VIS-NIR pairs (CASIA-MS Table I)", head))

    if args.protocol in ("C", "all"):
        results["C_multispectral_fusion"] = protocol_C(bundle, args.gallery_idxs, args.probe_idxs)
        logger.info(format_table("Protocol C: multi-spectral fusion", results["C_multispectral_fusion"]))

    dump_json(results, out_dir / f"results_{args.split}.json")
    logger.info(f"[done] saved results to {out_dir / f'results_{args.split}.json'}")


if __name__ == "__main__":
    main()
