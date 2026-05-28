"""Evaluate a checkpoint with 6-way probe rotation over CASIA-MS idx{1..6}.

This is the per-fold evaluation script for the CASIA-MS OpenSpecPalm protocol.

For each fold's ``best.pt`` we extract embeddings ONCE and then sweep all
six choices of ``(probe_idx, gallery_idxs)``:

    probe={1}, gallery={2,3,4,5,6}
    probe={2}, gallery={1,3,4,5,6}
    ...
    probe={6}, gallery={1,2,3,4,5}

Each rotation runs Protocol A (same-spectrum, sanity) and Protocol B
(cross-spectrum, 30 ordered pairs). Per-fold averages over the 6 rotations
are written for downstream 5-fold aggregation by
``aggregate_5fold_fflnet.py``. This makes the evaluation insensitive to the
"happens to pick idx{6} as probe" bias while still preserving FFLNet's 1:5
probe-to-gallery ratio.

Usage
-----
    python3 scripts/eval_probe_rotation.py \
        --ckpt train_log/casia_fflnet_open_fold1_dinov2b_*/best.pt \
        --out_dir train_log/casia_fflnet_open_fold1_dinov2b_*/eval_probe_rotation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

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
from src.metrics import extract_embeddings  # noqa: E402
from src.utils import dump_json, setup_logger  # noqa: E402

# reuse the table formatter and per-protocol helpers from evaluate.py
from scripts.evaluate import (  # noqa: E402
    HEADLINE_PAIRS_CASIA,
    format_table,
    load_model_from_ckpt,
    protocol_A,
    protocol_B,
)


METRIC_KEYS = ("ACC", "EER", "Rank1", "TAR@FAR=0.01", "TAR@FAR=0.001", "TAR@FAR=0.0001")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--data_root", default=None)
    p.add_argument("--splits_dir", default=None)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--feature_key", default="bn_feat", choices=["feat", "bn_feat", "proj"])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--n_idx", type=int, default=6,
                   help="total captures per (subject, spectrum) -- CASIA-MS has 6")
    return p.parse_args()


def average_results(per_rotation: List[Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    """Average per-rotation metric dicts into a single dict (mean across rotations)."""
    if not per_rotation:
        return {}
    pairs = sorted({pair for r in per_rotation for pair in r.keys()})
    out: Dict[str, Dict[str, float]] = {}
    for pair in pairs:
        agg: Dict[str, List[float]] = {}
        for r in per_rotation:
            if pair not in r:
                continue
            for k, v in r[pair].items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    agg.setdefault(k, []).append(float(v))
        out[pair] = {k: float(np.mean(vs)) for k, vs in agg.items()}
        out[pair]["_n_rotations"] = len(agg.get("Rank1", []))
    return out


def main():
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir) if args.out_dir else (ckpt_path.parent / "eval_probe_rotation")
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("eval_probe_rotation", out_dir)
    logger.info(f"[eval] ckpt={ckpt_path}")
    logger.info(f"[eval] out_dir={out_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_model_from_ckpt(ckpt_path, None, device, logger)

    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.splits_dir:
        cfg["data"]["splits_dir"] = args.splits_dir

    eval_tf = default_transforms(cfg["data"]["img_size"], train=False)
    ids = load_split(cfg["data"]["splits_dir"], args.split)
    dataset = CASIAMSPalmprint(
        root=cfg["data"]["root"], identities=ids,
        spectra=cfg["data"]["spectra"], transform=eval_tf,
    )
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
    logger.info(f"[extract] feats={bundle['feats'].shape}, unique idxs={sorted(set(bundle['idxs'].tolist()))}")

    rotation_A: List[Dict[str, Dict[str, float]]] = []
    rotation_B: List[Dict[str, Dict[str, float]]] = []
    rotation_dump: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for probe_i in range(1, args.n_idx + 1):
        probe_idxs = [probe_i]
        gallery_idxs = [i for i in range(1, args.n_idx + 1) if i != probe_i]
        tag = f"probe{probe_i}"
        logger.info(f"\n========== rotation {tag}: probe={probe_idxs} | gallery={gallery_idxs} ==========")

        rA = protocol_A(bundle, gallery_idxs, probe_idxs)
        rB = protocol_B(bundle, gallery_idxs, probe_idxs)
        rotation_A.append(rA)
        rotation_B.append(rB)
        rotation_dump[tag] = {"A_same_spectrum": rA, "B_cross_spectrum": rB}

        # quick log: mean Rank-1 over headline pairs for this rotation
        head = {f"{g}->{p}": rB.get(f"{g}->{p}") for g, p in HEADLINE_PAIRS_CASIA}
        head = {k: v for k, v in head.items() if v is not None}
        if head:
            mean_r1 = float(np.mean([m["Rank1"] for m in head.values()]))
            logger.info(f"[{tag}] HEADLINE pairs mean Rank-1 = {mean_r1:.4f}")

    avg_A = average_results(rotation_A)
    avg_B = average_results(rotation_B)
    logger.info(format_table("Protocol A: same-spectrum (probe-rotation mean)", avg_A))
    logger.info(format_table(
        f"Protocol B: cross-spectrum {len(avg_B)} pairs (probe-rotation mean)", avg_B
    ))
    head_avg = {f"{g}->{p}": avg_B.get(f"{g}->{p}") for g, p in HEADLINE_PAIRS_CASIA}
    head_avg = {k: v for k, v in head_avg.items() if v is not None}
    logger.info(format_table("Protocol B HEADLINE (probe-rotation mean)", head_avg))

    dump_json(rotation_dump, out_dir / f"results_{args.split}_per_rotation.json")
    dump_json(
        {"A_same_spectrum": avg_A, "B_cross_spectrum": avg_B},
        out_dir / f"results_{args.split}_rotation_avg.json",
    )
    logger.info(f"[done] saved per-rotation + averaged results to {out_dir}")


if __name__ == "__main__":
    main()
