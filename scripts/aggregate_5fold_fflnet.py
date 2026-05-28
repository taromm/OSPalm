"""Aggregate 5-fold FFLNet-style CASIA-MS open-set results.

For every CASIA fold we expect ``results_test_rotation_avg.json`` produced
by ``eval_probe_rotation.py``. This script collects all 5 folds, computes
the mean +/- std for each cross-spectral direction (Protocol B) plus the
same-spectrum upper bound (Protocol A), and prints a markdown table aligned
with FFLNet 2024 TIFS Table IV (the same 16 VIS-NIR CASIA-MS directions
reported in the OpenSpecPalm paper).

Usage::

    python3 scripts/aggregate_5fold_fflnet.py \
        --pattern 'train_log/casia_fflnet_open_fold*_dinov2b_*' \
        --eval_subdir eval_probe_rotation \
        --out_dir train_log/_5fold_summary
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# the 16 VIS-NIR directions FFLNet 2024 Table IV and OpenSpecPalm report
FFLNET_DIRECTIONS: List[Tuple[str, str]] = [
    ("460", "850"), ("850", "460"),
    ("460", "940"), ("940", "460"),
    ("630", "850"), ("850", "630"),
    ("630", "940"), ("940", "630"),
    ("700", "850"), ("850", "700"),
    ("700", "940"), ("940", "700"),
    ("WHT", "850"), ("850", "WHT"),
    ("WHT", "940"), ("940", "WHT"),
]

# numbers grabbed from FFLNet 2024 TIFS Table IV (Rank-1 mean +/- std, %)
FFLNET_TABLE_IV: Dict[str, Tuple[float, float]] = {
    "460->850": (57.00, 3.50), "850->460": (57.20, 3.39),
    "460->940": (53.50, 2.54), "940->460": (54.00, 5.14),
    "630->850": (80.00, 1.36), "850->630": (79.50, 1.87),
    "630->940": (83.50, 3.00), "940->630": (84.25, 2.15),
    "700->850": (79.50, 4.30), "850->700": (77.75, 3.00),
    "700->940": (82.25, 2.78), "940->700": (80.75, 2.84),
    "WHT->850": (72.75, 4.89), "850->WHT": (75.75, 8.57),
    "WHT->940": (66.00, 3.10), "940->WHT": (63.25, 4.71),
}


FOLD_RE = re.compile(r"casia_fflnet_open_fold(\d+)_")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--pattern", default="train_log/casia_fflnet_open_fold*_dinov2b_*",
        help="glob for run dirs (one per fold). The fold index is parsed from the dir name.",
    )
    p.add_argument(
        "--eval_subdir", default="eval_probe_rotation",
        help="subdir under each run that holds results_test_rotation_avg.json",
    )
    p.add_argument(
        "--fallback_subdir", default="eval_fflnet_test",
        help="if --eval_subdir is missing, fall back to this single-rotation result (uses results_test.json).",
    )
    p.add_argument(
        "--split", default="test", choices=["val", "test"],
    )
    p.add_argument(
        "--out_dir", default="train_log/_5fold_summary",
    )
    p.add_argument(
        "--n_folds_expected", type=int, default=5,
    )
    return p.parse_args()


def discover_runs(pattern: str) -> Dict[int, Path]:
    """Return the latest run directory for each fold matched by the glob."""
    out: Dict[int, Path] = {}
    for d in glob.glob(pattern):
        path = Path(d)
        m = FOLD_RE.search(path.name)
        if not m:
            continue
        fold = int(m.group(1))
        if fold not in out or str(path) > str(out[fold]):
            out[fold] = path
    return out


def load_fold_results(
    run_dir: Path, eval_subdir: str, fallback_subdir: str, split: str,
) -> Optional[Dict[str, Dict[str, Dict[str, float]]]]:
    """Load Protocol A/B dicts. Prefer probe-rotation avg, fall back to single eval."""
    pri = run_dir / eval_subdir / f"results_{split}_rotation_avg.json"
    if pri.exists():
        with open(pri) as f:
            return json.load(f)
    fb = run_dir / fallback_subdir / f"results_{split}.json"
    if fb.exists():
        with open(fb) as f:
            return json.load(f)
    return None


def aggregate(
    fold_to_results: Dict[int, Dict[str, Dict[str, Dict[str, float]]]],
    keys_of_interest: Sequence[str] = ("Rank1", "ACC", "EER", "TAR@FAR=0.001"),
) -> Dict[str, Dict[str, Dict[str, Tuple[float, float, int]]]]:
    """Compute mean / std / n across folds for every (protocol, pair, metric)."""
    out: Dict[str, Dict[str, Dict[str, Tuple[float, float, int]]]] = {}
    if not fold_to_results:
        return out

    protocols = sorted({proto for r in fold_to_results.values() for proto in r.keys()})
    for proto in protocols:
        out[proto] = {}
        all_pairs = sorted({
            pair
            for fold_res in fold_to_results.values()
            for pair in fold_res.get(proto, {}).keys()
        })
        for pair in all_pairs:
            agg: Dict[str, List[float]] = {k: [] for k in keys_of_interest}
            for fres in fold_to_results.values():
                m = fres.get(proto, {}).get(pair)
                if not m:
                    continue
                for k in keys_of_interest:
                    v = m.get(k)
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        agg[k].append(float(v))
            out[proto][pair] = {
                k: (float(np.mean(vs)) if vs else float("nan"),
                    float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0,
                    len(vs))
                for k, vs in agg.items()
            }
    return out


def fmt_pct(mean: float, std: float, n: int) -> str:
    if not np.isfinite(mean):
        return "n/a"
    return f"{100*mean:5.2f} \u00b1 {100*std:4.2f} (n={n})"


def render_fflnet_table_iv(
    agg_B: Dict[str, Dict[str, Tuple[float, float, int]]],
) -> str:
    lines = []
    lines.append("# CASIA-MS-PalmprintV1 open-set Rank-1 (%) -- 5-fold mean \u00b1 std")
    lines.append("")
    lines.append("Direct comparison with FFLNet 2024 TIFS Table IV. The 16 VIS-NIR")
    lines.append("directions are reported in the same order; numbers are %.")
    lines.append("")
    lines.append("| Direction | FFLNet (Rank-1) | OpenSpecPalm (Ours, Rank-1) | \u0394 |")
    lines.append("| --- | --- | --- | --- |")
    for g, p in FFLNET_DIRECTIONS:
        key = f"{g}->{p}"
        ours = agg_B.get(key, {}).get("Rank1")
        ff = FFLNET_TABLE_IV.get(key)
        ff_str = f"{ff[0]:5.2f} \u00b1 {ff[1]:4.2f}" if ff else "n/a"
        if ours is None:
            ours_str = "n/a"
            delta = "n/a"
        else:
            mean, std, n = ours
            ours_str = fmt_pct(mean, std, n)
            if ff:
                delta = f"{100*mean - ff[0]:+.2f}"
            else:
                delta = "n/a"
        lines.append(f"| {key} | {ff_str} | {ours_str} | {delta} |")

    ours_means = []
    ff_means = []
    deltas = []
    for g, p in FFLNET_DIRECTIONS:
        key = f"{g}->{p}"
        ours = agg_B.get(key, {}).get("Rank1")
        if ours and np.isfinite(ours[0]):
            ours_means.append(ours[0])
        ff = FFLNET_TABLE_IV.get(key)
        if ff:
            ff_means.append(ff[0])
            if ours and np.isfinite(ours[0]):
                deltas.append(100 * ours[0] - ff[0])
    lines.append(
        f"| **mean of 16 directions** | "
        f"{np.mean(ff_means):.2f} | "
        f"{100*np.mean(ours_means):.2f} | "
        f"{np.mean(deltas):+.2f} |" if ours_means else "| **mean** | n/a | n/a | n/a |"
    )
    return "\n".join(lines)


def render_full_protocolB(
    agg_B: Dict[str, Dict[str, Tuple[float, float, int]]],
) -> str:
    if not agg_B:
        return ""
    lines = []
    lines.append("\n# Full Protocol B (cross-spectrum, all directions present)\n")
    lines.append("| Direction | Rank-1 | EER | TAR@FAR=1e-3 |")
    lines.append("| --- | --- | --- | --- |")
    for pair in sorted(agg_B.keys()):
        m = agg_B[pair]
        r = m.get("Rank1")
        e = m.get("EER")
        t = m.get("TAR@FAR=0.001")
        rs = fmt_pct(*r) if r else "n/a"
        es = fmt_pct(*e) if e else "n/a"
        ts = fmt_pct(*t) if t else "n/a"
        lines.append(f"| {pair} | {rs} | {es} | {ts} |")
    return "\n".join(lines)


def render_protocolA(
    agg_A: Dict[str, Dict[str, Tuple[float, float, int]]],
) -> str:
    if not agg_A:
        return ""
    lines = []
    lines.append("\n# Protocol A (same-spectrum, sanity check)\n")
    lines.append("| Spectrum | Rank-1 | EER |")
    lines.append("| --- | --- | --- |")
    for spec in sorted(agg_A.keys()):
        m = agg_A[spec]
        r = m.get("Rank1")
        e = m.get("EER")
        rs = fmt_pct(*r) if r else "n/a"
        es = fmt_pct(*e) if e else "n/a"
        lines.append(f"| {spec} | {rs} | {es} |")
    return "\n".join(lines)


def main():
    args = parse_args()
    runs = discover_runs(args.pattern)
    if not runs:
        raise SystemExit(f"No fold runs found matching pattern: {args.pattern}")
    print(f"[discover] folds present: {sorted(runs.keys())}")
    for fold, path in sorted(runs.items()):
        print(f"  fold {fold}: {path}")
    if len(runs) < args.n_folds_expected:
        print(
            f"[warn] expected {args.n_folds_expected} folds, found {len(runs)}; "
            "aggregation will use what's available."
        )

    fold_to_results: Dict[int, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for fold, run_dir in sorted(runs.items()):
        res = load_fold_results(run_dir, args.eval_subdir, args.fallback_subdir, args.split)
        if res is None:
            print(f"  [skip] fold {fold}: no results in {args.eval_subdir} or {args.fallback_subdir}")
            continue
        fold_to_results[fold] = res
        print(f"  [load] fold {fold}: protocols={list(res.keys())}")

    if not fold_to_results:
        raise SystemExit("No fold results could be loaded; aborting.")

    agg = aggregate(fold_to_results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table_iv_md = render_fflnet_table_iv(agg.get("B_cross_spectrum", {}))
    full_b_md = render_full_protocolB(agg.get("B_cross_spectrum", {}))
    a_md = render_protocolA(agg.get("A_same_spectrum", {}))

    md_path = out_dir / "table2_casia_open_set_5fold_summary.md"
    with open(md_path, "w") as f:
        f.write(table_iv_md + "\n")
        f.write(full_b_md + "\n")
        f.write(a_md + "\n")
    print(f"\n[write] markdown summary -> {md_path}")
    print("\n" + table_iv_md)

    raw = {
        proto: {
            pair: {k: {"mean": v[0], "std": v[1], "n": v[2]} for k, v in metrics.items()}
            for pair, metrics in pair_dict.items()
        }
        for proto, pair_dict in agg.items()
    }
    with open(out_dir / "table2_casia_open_set_5fold_raw.json", "w") as f:
        json.dump(raw, f, indent=2)
    print(f"[write] raw aggregate -> {out_dir / 'table2_casia_open_set_5fold_raw.json'}")


if __name__ == "__main__":
    main()
