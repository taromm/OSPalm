# OpenSpecPalm

> **Open-set cross-spectral palmprint recognition with foundation-model adaptation**
> DINOv2 ViT-B/14 (frozen) + LoRA + APA + Cross-Spectral Contrastive (CSC).
> Only ~1.30% of the parameters are trainable.

## Abstract

Cross-spectral palmprint recognition is fundamentally an open-set fine-grained representation problem in which identity must remain stable across drastically different physical sensing mechanisms: visible light records surface lines and creases, whereas near-infrared (NIR) imaging exposes subcutaneous vein patterns, often making cross-spectral observations of the same palm more dissimilar than impostor pairs within a single spectrum. Existing VIS–NIR methods, typically trained from scratch on small multispectral corpora, lack a reusable spectrum-robust visual prior, supervise the open-set descriptor only indirectly, and underuse the strongest available cue, namely synchronous multi-wavelength captures of the same hand.

We recast this task as a foundation-model adaptation problem and propose **OpenSpecPalm (OSPalm)**, a spectrum-invariant descriptor learning framework. OSPalm keeps a DINOv2 ViT backbone frozen to preserve its transferable visual prior and adapts it through three coordinated mechanisms: (i) Rank-8 LoRA adapters that inject palmprint-specific ridge, crease and vein sensitivity; (ii) an Angular Palmprint Alignment (APA) head that replaces point prototypes with batch-estimated hyperspherical identity hulls, directly optimizing the cosine geometry used at open-set matching; and (iii) a Cross-Spectral Contrastive (CSC) objective that turns synchronous multispectral acquisition into explicit invariance supervision.

By updating only **1.30%** of model parameters, OSPalm attains **90.37%** and **96.70%** mean Rank-1 on CASIA-MS-PalmprintV1 and PolyU-HS, reaches near-ceiling **99.48%** Rank-1 on PolyU-MS after B/G/R/NIR fusion, and transfers to unseen datasets without target-domain fine-tuning, demonstrating that acquisition-structured adaptation of a self-supervised vision foundation model outperforms training dedicated recognizers from scratch on small cross-spectral biometric corpora. Code is available at [https://github.com/PC1-99/OpenSpecPalm](https://github.com/PC1-99/OpenSpecPalm).

**Index Terms** — Cross-spectral image representation, palmprint recognition, vision foundation models, low-rank adaptation, contrastive learning, open-set evaluation.

---

This directory contains the full implementation of the model proposed in the paper, together with the protocol-faithful reproduction scripts for the CASIA-MS open-set Rank-1 comparison over 16 VIS↔NIR directions.

---

## 1. Directory Layout

```text
OpenSpecPalm/
├── README.md                                  # This document
├── requirements.txt                           # Python dependencies
├── src/                                       # OpenSpecPalm model core
│   ├── model.py                               #   DINOv2 + LoRA + APA + Projection
│   ├── lora.py                                #   Lightweight LoRA (injected into ViT attn.qkv)
│   ├── losses.py                              #   APA hull loss + Cross-Spectral Contrastive
│   ├── dataset.py                             #   CASIA-MS dataset + identity-level split
│   ├── sampler.py                             #   PK identity-balanced sampler
│   ├── metrics.py                             #   EER / Rank-1 / TAR@FAR
│   └── utils.py                               #   Logging / config / DDP / checkpointing
├── scripts/                                   # Scripts related to the CASIA-MS protocol
│   ├── prepare_splits_casia_fflnet.py         #   FFLNet-aligned 5-fold open-set splits
│   ├── train.py                               #   Per-fold training (DDP-friendly)
│   ├── evaluate.py                            #   Per-fold Protocol A/B/C evaluation
│   ├── eval_probe_rotation.py                 #   6-way probe-rotation evaluation
│   ├── aggregate_5fold_fflnet.py              #   5-fold CASIA-MS aggregation
│   ├── export_tensorrt.py                     #   ONNX export + TensorRT FP16 engine build (+ optional benchmark)
│   └── run_table2_pipeline.sh                 #   End-to-end driver script
├── configs/                                   # FFLNet-aligned 5-fold training configs
│   ├── casia_fflnet_open_fold0.yaml
│   ├── casia_fflnet_open_fold1.yaml
│   ├── casia_fflnet_open_fold2.yaml
│   ├── casia_fflnet_open_fold3.yaml
│   └── casia_fflnet_open_fold4.yaml
└── splits_casia_fflnet_open_fold{0..4}/       # Split JSONs for the 5 folds (seed 42, fixed)
    ├── train.json   # 160 palm identities
    ├── val.json     # 40 palm identities (equivalent to test, prevents leakage)
    ├── test.json    # 40 palm identities
    └── splits_meta.json
```

---

## 2. Environment

```bash
pip install -r requirements.txt
```

- Python ≥ 3.10
- PyTorch ≥ 2.0 + CUDA
- Used in the paper: PyTorch 2.9.1 + timm 1.0.22 + 4× NVIDIA L20 (46 GB)

Optional, only required for the deployment script `scripts/export_tensorrt.py`:

```bash
pip install onnx \
    "tensorrt-cu12-bindings==10.13.3.9" \
    "tensorrt-cu12-libs==10.13.3.9" \
    "tensorrt-cu12==10.13.3.9"
```

> The exact TensorRT pin matches the version used to produce the L20 numbers
> in the paper's appendix (CUDA 12 driver line). Any TensorRT ≥ 10.0 with a
> compatible CUDA driver should also work.

---

## 3. Data Preparation: CASIA-MS-PalmprintV1

`data.root` (default `/data/home/haixiaogao/CASIA_ROI`) should point to the following layout:

```text
/path/to/CASIA/
├── CASIA-460/    l_1_1.jpg ... r_100_6.jpg   (1200 images)
├── CASIA-630/    ...
├── CASIA-700/    ...
├── CASIA-850/    ...
├── CASIA-940/    ...
└── CASIA-WHT/    ...
```

The file name `{l|r}_{ID}_{idx}.jpg` encodes the identity (`l`/`r` × 100 = 200 palms) and the acquisition index (`idx` 1–6, where 1–3 = session1 and 4–6 = session2).

---

## 4. CASIA-MS Reproduction Protocol

**Open-set 5-fold + 6-way probe rotation**, strictly aligned with the 16 VIS↔NIR directions of FFLNet 2024 (TIFS Table IV).

For each fold:
- The 200 palm identities are shuffled with seed 42 and split into 80 / 20;
- Training set = all 6 idx × 6 spectra of the 160 palms, totalling 5,760 images;
- Test set = 40 palms; for each cross-spectral direction `(s_g, s_p)`, the probe idx is rotated 6 times over `{1..6}`, and the gallery is the remaining 5 idx of the same palm under `s_g` (1:5 ratio);
- 5 folds × 6 probe rotations = 30 repetitions, then averaged.

### 4.1 Generate Splits for the 5 Folds (already shipped, regeneration is optional)

`splits_casia_fflnet_open_fold{0..4}/` are pre-generated (with the fixed seed 42). To regenerate:

```bash
for f in 0 1 2 3 4; do
  python3 scripts/prepare_splits_casia_fflnet.py \
    --root /path/to/CASIA \
    --out_dir ./splits_casia_fflnet_open_fold${f} \
    --mode open --fold ${f} --n_folds 5 --seed 42
done
```

### 4.2 Training (5 folds, 60 epochs each)

One-shot training per fold (the default config files already contain hyperparameters consistent with the paper):

```bash
# Single fold (2-GPU DDP)
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29500 \
  scripts/train.py --config configs/casia_fflnet_open_fold0.yaml
```

Or run the full 5-fold + evaluation + aggregation pipeline in one go:

```bash
CASIA_ROOT=/path/to/CASIA GPUS=0,1 NPROC_PER_NODE=2 \
  bash scripts/run_table2_pipeline.sh
```

> The paper uses 4×L20 (effective batch = 16×4×4 = 256). The driver script defaults to 2 GPUs and can be adjusted via `NPROC_PER_NODE`.

### 4.3 Evaluation: 6-way Probe Rotation (run for every fold)

```bash
python3 scripts/eval_probe_rotation.py \
  --ckpt train_log/casia_fflnet_open_fold0_dinov2b_*/best.pt \
  --out_dir train_log/casia_fflnet_open_fold0_dinov2b_*/eval_probe_rotation
```

Each fold writes out:
- `results_test_per_rotation.json` — All 30 directions of Protocol A/B for each of the 6 rotations;
- `results_test_rotation_avg.json` — Average of the 6 probe rotations within the same fold.

### 4.4 5-fold Aggregation

```bash
python3 scripts/aggregate_5fold_fflnet.py \
  --pattern 'train_log/casia_fflnet_open_fold*_dinov2b_*' \
  --eval_subdir eval_probe_rotation \
  --out_dir train_log/_5fold_summary
```

Outputs:

- `train_log/_5fold_summary/table2_casia_open_set_5fold_summary.md` — A 16-direction markdown table (mean ± std) for the CASIA-MS VIS↔NIR comparison, with the FFLNet baseline and the delta Δ attached for every direction.
- `train_log/_5fold_summary/table2_casia_open_set_5fold_raw.json` — Raw mean / std / n statistics for all 30 cross-spectral directions plus the 6 same-spectrum directions.

---

## 5. TensorRT Deployment Export

We ship a one-file exporter that reproduces the deployment numbers reported in
the paper's appendix (per-image feature-extraction latency on a single NVIDIA
L20). The exporter wraps the trained `backbone + bn_neck` path used at
inference time (the `bn_feat` embedding fed into cosine matching), exports it
to ONNX, and builds an NVIDIA TensorRT FP16 engine for deployment.

### 5.1 Export a trained checkpoint

```bash
python3 scripts/export_tensorrt.py \
  --ckpt train_log/casia_fflnet_open_fold0_dinov2b_*/best.pt \
  --out_dir trt_export
```

This writes

- `trt_export/openspecpalm_feat.onnx` — ONNX graph (opset 17, static shape `1×3×518×518`);
- `trt_export/openspecpalm_feat_fp16.plan` — serialized TensorRT FP16 engine (~167 MB);
- `trt_export/export_tensorrt.log` — full export log.

The script reads the LoRA rank/alpha, image size, and number of classes
directly from the checkpoint's stored config, so no extra flags are needed.

### 5.2 Optional: end-to-end benchmark on a single GPU

Add `--benchmark` to time the freshly built engine with CUDA events:

```bash
CUDA_VISIBLE_DEVICES=<idle_gpu> python3 scripts/export_tensorrt.py \
  --ckpt train_log/casia_fflnet_open_fold0_dinov2b_*/best.pt \
  --out_dir trt_export \
  --benchmark --device 0 --warmup 20 --iters 50
```

On a single, otherwise-idle NVIDIA L20 we measure:

| Setting               | mean (ms) | median (ms) | std (ms) |
|---|---|---|---|
| OpenSpecPalm, PyTorch fp32  | **15.9** | 15.89 | 0.06 |
| OpenSpecPalm, TensorRT fp16 | **3.6**  | 3.56  | 0.00 |

(batch = 1, input `1×3×518×518`, warmup 20, iters 50, fp32 has TF32 disabled.)

These are exactly the numbers reported in the appendix of the paper.

### 5.3 Useful flags

| Flag | Purpose |
|---|---|
| `--no_ckpt`        | Architecture-only export with random weights; sufficient for latency sweeps where accuracy is irrelevant. |
| `--fp32`           | Build an FP32 engine instead of FP16 (e.g. for accuracy parity checks). |
| `--skip_onnx`      | Reuse an existing `*.onnx` in `--out_dir` and only (re)build the engine. |
| `--skip_engine`    | Reuse an existing `*.plan` and only (re)run the benchmark. |
| `--opset N`        | Override the ONNX opset (default 17). |
| `--workspace_gb N` | TensorRT workspace pool, default 8 GB. |

---

## 6. Key Hyperparameters (consistent with the paper's Table I / Section IV-A)

| Category | Parameter | Default |
|---|---|---|
| Backbone | timm name | `vit_base_patch14_dinov2.lvd142m` (frozen) |
| Input resolution | `img_size` | 518 × 518 |
| LoRA | rank / alpha / injection site | 8 / 16 / `attn.qkv` |
| APA | scale `s` / margin `m` / radius `η` / `τ_r` | 30 / 0.5 / 1.0 / 0.05 |
| CSC | weight λ / temperature τ / positives | 1.0 / 0.1 / synchronous-orbit |
| Sampling | spectrum-aware PK (P, K) | 16, 4 (per rank) |
| Optimizer | AdamW | lr_LoRA=1e-4, lr_head=1e-3, wd=0.05 |
| Training | epochs / warmup / precision | 60 / 3 / fp32 |
| Gradient clipping | ‖·‖₂ | 1.0 |

> `xspec_strict_pair: true` is the paper default. Set it to `false` only for the dense identity-orbit CSC ablation.

---

## 7. Code-to-Paper Mapping

| Paper Section | Code Location |
|---|---|
| Sec. III-B (DINOv2 + LoRA) | `src/model.py::CrossSpectralDINOv2` + `src/lora.py` |
| Sec. III-C (APA head, Projection MLP) | `src/losses.py::AngularPalmprintAlignmentLoss`, `src/model.py::ProjectionMLP` |
| Sec. III-D (CSC loss, synchronous-orbit / identity-orbit ablation) | `src/losses.py::CrossSpectralContrastiveLoss` |
| Sec. III-E (PK sampler P=16, K=4) | `src/sampler.py::IdentityBalancedSampler` |
| Sec. IV-A (FFLNet-aligned 5-fold open-set protocol) | `scripts/prepare_splits_casia_fflnet.py` |
| Sec. IV-A (Training pipeline) | `scripts/train.py` |
| Sec. IV-A (6-way probe rotation) | `scripts/eval_probe_rotation.py` |
| **CASIA-MS VIS↔NIR comparison** — 16 directions, mean ± std | `scripts/aggregate_5fold_fflnet.py` |
| Eq. (16) `L = L_id + λ L_xspec` | Weighted in `scripts/train.py::train_one_epoch` |
| Appendix — TensorRT FP16 deployment table (L20) | `scripts/export_tensorrt.py` |

---

## 8. Output Files

After training, `train_log/casia_fflnet_open_fold{0..4}_dinov2b_<timestamp>/` contains:

```text
config.yaml          # The final effective config
train.log            # Training log
metrics.jsonl        # Per-epoch train/val metrics
best.pt              # Checkpoint with the best validation score (lowest cross-spectrum mean EER)
last.pt              # Checkpoint of the last epoch
summary.json         # best_score + run_dir
eval_probe_rotation/
├── results_test_per_rotation.json
└── results_test_rotation_avg.json
```

After 5-fold aggregation, `train_log/_5fold_summary/`:

```text
table2_casia_open_set_5fold_summary.md   # CASIA-MS markdown summary
table2_casia_open_set_5fold_raw.json     # Raw data
```
