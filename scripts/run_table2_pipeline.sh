#!/usr/bin/env bash
# End-to-end pipeline reproducing the CASIA-MS-PalmprintV1 16-direction
# VIS<->NIR open-set protocol of the OpenSpecPalm paper.
#
# Steps:
#   0. Generate 5 identity-disjoint open-set folds (seed 42).
#   1. Train one model per fold (2-GPU DDP by default).
#   2. Run probe-rotation evaluation (idx{1..6} each as probe once) on every
#      fold's best.pt -- this removes the "always-probe-idx{6}" bias.
#   3. Aggregate the 5 folds into a markdown + raw JSON summary.
#
# Requirements: a CASIA-MS-PalmprintV1 dataset rooted at $CASIA_ROOT with the
# layout described in README.md and 2 visible GPUs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CASIA_ROOT="${CASIA_ROOT:-/data/home/haixiaogao/CASIA_ROI}"
GPUS="${GPUS:-0,1,2,3}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export OMP_NUM_THREADS=4

LOG_DIR="train_log/_driver_logs"
mkdir -p "$LOG_DIR"

# --------------------------------------------------------------------------- #
# Step 0: generate identity-disjoint 5 folds (idempotent if already present)
# --------------------------------------------------------------------------- #
for f in 0 1 2 3 4; do
    split_dir="splits_casia_fflnet_open_fold${f}"
    if [ -f "${split_dir}/test.json" ]; then
        echo "[$(date '+%F %T')] [skip] ${split_dir} already exists"
        continue
    fi
    echo "[$(date '+%F %T')] >>> preparing fold ${f} splits"
    python3 scripts/prepare_splits_casia_fflnet.py \
        --root "$CASIA_ROOT" \
        --out_dir "$split_dir" \
        --mode open \
        --fold "$f" --n_folds 5 --seed 42
done

# --------------------------------------------------------------------------- #
# Step 1: train all 5 folds
# --------------------------------------------------------------------------- #
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
for f in 0 1 2 3 4; do
    cfg="configs/casia_fflnet_open_fold${f}.yaml"
    drv_log="${LOG_DIR}/fold${f}_$(date +%Y%m%d_%H%M%S).log"
    echo "[$(date '+%F %T')] >>> training fold ${f} | cfg=${cfg} | driver_log=${drv_log}"
    torchrun \
        --nproc_per_node="${NPROC_PER_NODE}" \
        --master_port=$((29500 + f)) \
        scripts/train.py --config "$cfg" 2>&1 | tee "$drv_log"
    echo "[$(date '+%F %T')] <<< fold ${f} done"
done

echo "[$(date '+%F %T')] all training folds finished"

# --------------------------------------------------------------------------- #
# Step 2: probe-rotation evaluation on every fold (0..4)
# --------------------------------------------------------------------------- #
for f in 0 1 2 3 4; do
    run_dir=$(ls -1d train_log/casia_fflnet_open_fold${f}_dinov2b_*/ 2>/dev/null | sort | tail -n1 || true)
    if [ -z "${run_dir}" ] || [ ! -f "${run_dir}best.pt" ]; then
        echo "[$(date '+%F %T')] [warn] no best.pt for fold ${f}, skipping probe rotation"
        continue
    fi
    out_dir="${run_dir}eval_probe_rotation"
    if [ -f "${out_dir}/results_test_rotation_avg.json" ]; then
        echo "[$(date '+%F %T')] [skip] fold ${f} probe-rotation already evaluated -> ${out_dir}"
        continue
    fi
    echo "[$(date '+%F %T')] >>> probe rotation eval | fold ${f} | ckpt=${run_dir}best.pt"
    python3 scripts/eval_probe_rotation.py \
        --ckpt "${run_dir}best.pt" \
        --out_dir "${out_dir}" 2>&1 | tee "${LOG_DIR}/probe_rot_fold${f}.log"
done

# --------------------------------------------------------------------------- #
# Step 3: aggregate 5 folds into a markdown + raw JSON summary
# --------------------------------------------------------------------------- #
echo "[$(date '+%F %T')] >>> aggregating 5-fold CASIA-MS summary"
python3 scripts/aggregate_5fold_fflnet.py \
    --pattern 'train_log/casia_fflnet_open_fold*_dinov2b_*' \
    --eval_subdir eval_probe_rotation \
    --out_dir train_log/_5fold_summary

echo "[$(date '+%F %T')] pipeline complete. summary -> train_log/_5fold_summary/table2_casia_open_set_5fold_summary.md"
