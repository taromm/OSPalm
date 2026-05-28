"""Build CASIA-MS-PalmprintV1 splits for the FFLNet-style open-set protocol
used in the CASIA-MS OpenSpecPalm protocol.

For each fold ``f in {0, 1, 2, 3, 4}`` we draw a deterministic 80/20
identity-disjoint partition (seed 42):

    - 160 palm identities for training (train.json)
    - 40 held-out palm identities for testing (test.json)
    - val.json duplicates test.json to avoid train-identity leakage

Identities are sourced by scanning ``CASIA-{spectrum}/`` for files of the
form ``{l|r}_{ID}_{idx}.jpg``. The five folds are rotations of the same
seed-42 shuffle, so running this script with ``--fold 0..4`` reproduces
exactly the splits used in the paper.

Usage
-----

    python3 scripts/prepare_splits_casia_fflnet.py \
        --root /path/to/CASIA \
        --out_dir ./splits_casia_fflnet_open_fold0 \
        --mode open \
        --fold 0 --n_folds 5 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import list_identities  # noqa: E402


def dump(path: Path, ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{"hand": h, "pid": int(p)} for h, p in ids]
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def fold_split(ids, seed: int, fold: int, n_folds: int):
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}")
    rng = random.Random(seed)
    pool = list(ids)
    rng.shuffle(pool)
    n = len(pool)
    fold_size = n // n_folds
    start = fold * fold_size
    end = n if fold == n_folds - 1 else start + fold_size
    test = sorted(pool[start:end])
    train = sorted(pool[:start] + pool[end:])
    return train, test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/data/home/haixiaogao/CASIA_ROI")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--mode", choices=["closed", "open"], default="open",
                   help="OpenSpecPalm uses ``open`` (identity-disjoint 80/20 fold).")
    p.add_argument("--reference_spectrum", default="460")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n_folds", type=int, default=5)
    args = p.parse_args()

    ids = list_identities(args.root, reference_spectrum=args.reference_spectrum)
    if not ids:
        raise RuntimeError(f"No identities found under {args.root}")

    out_dir = Path(args.out_dir)
    if args.mode == "closed":
        train = val = test = sorted(ids)
    else:
        train, test = fold_split(ids, seed=args.seed, fold=args.fold, n_folds=args.n_folds)
        val = test

    dump(out_dir / "train.json", train)
    dump(out_dir / "val.json", val)
    dump(out_dir / "test.json", test)

    summary = {
        "dataset": "CASIA-MS-PalmprintV1",
        "protocol": f"FFLNet-style {args.mode}-set",
        "root": str(args.root),
        "reference_spectrum": args.reference_spectrum,
        "seed": args.seed,
        "fold": args.fold,
        "n_folds": args.n_folds,
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "note": (
            "Closed-set uses all identities; sample-level train/gallery/probe idxs are config-controlled."
            if args.mode == "closed"
            else "Open-set uses one 80/20 identity-disjoint fold; val duplicates test to avoid train-identity leakage."
        ),
    }
    with open(out_dir / "splits_meta.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[casia_fflnet_{args.mode}] wrote {out_dir}")
    print(f"[casia_fflnet_{args.mode}] counts: train={len(train)} val={len(val)} test={len(test)}")


if __name__ == "__main__":
    main()
