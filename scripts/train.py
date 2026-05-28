"""Training entry point for the OpenSpecPalm cross-spectral palmprint model.

Single-GPU usage::

    python3 scripts/train.py --config configs/casia_fflnet_open_fold0.yaml

Multi-GPU (DDP, e.g. 2 x L20 used in the paper)::

    torchrun --nproc_per_node=2 scripts/train.py \
        --config configs/casia_fflnet_open_fold0.yaml

Outputs land under ``train_log/<exp_name>_<timestamp>/`` (controlled by the
``output_dir`` field in the config):

    - ``train.log``     : full training log (rank-0 only)
    - ``config.yaml``   : the resolved config (after CLI overrides)
    - ``best.pt``       : checkpoint with the best validation cross-spectrum EER
    - ``last.pt``       : last epoch checkpoint
    - ``metrics.jsonl`` : per-epoch metrics (one JSON object per line)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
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
from src.losses import AngularPalmprintAlignmentLoss, CrossSpectralContrastiveLoss, id_loss  # noqa: E402
from src.metrics import evaluate_match, extract_embeddings  # noqa: E402
from src.model import CrossSpectralDINOv2, LoRAConfig  # noqa: E402
from src.sampler import IdentityBalancedSampler  # noqa: E402
from src.utils import (  # noqa: E402
    DistInfo,
    barrier,
    cleanup_distributed,
    count_parameters,
    deep_update,
    env_summary,
    init_distributed,
    load_yaml,
    make_run_dir,
    parse_overrides,
    reduce_mean,
    save_checkpoint,
    set_seed,
    setup_logger,
)


SEP_LINE = "=" * 78
SUB_LINE = "-" * 78


def build_spectrum_to_idx(spectra) -> Dict[str, int]:
    """Build a stable mapping for the configured spectra (used in CSC loss)."""
    return {str(s): i for i, s in enumerate(spectra)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--override", nargs="*", default=[])
    p.add_argument("--resume", default=None, help="path to a checkpoint to resume from")
    return p.parse_args()


def build_dataloaders(cfg, dist_info: DistInfo, logger):
    data_cfg = cfg["data"]

    train_tf = default_transforms(data_cfg["img_size"], train=True)
    eval_tf = default_transforms(data_cfg["img_size"], train=False)

    train_ids = load_split(data_cfg["splits_dir"], "train")
    val_ids = load_split(data_cfg["splits_dir"], "val")
    train_idxs = data_cfg.get("train_idxs")
    train_ds = CASIAMSPalmprint(
        root=data_cfg["root"], identities=train_ids,
        spectra=data_cfg["spectra"], transform=train_tf,
        idx_filter=train_idxs,
    )
    val_ds = CASIAMSPalmprint(
        root=data_cfg["root"], identities=val_ids,
        spectra=data_cfg["spectra"], transform=eval_tf,
    )
    logger.info(f"[data] train: {len(train_ds)} samples / {len(train_ds.class_ids)} identities")
    logger.info(f"[data] val  : {len(val_ds)} samples / {len(val_ds.class_ids)} identities")

    sampler = IdentityBalancedSampler(
        train_ds,
        ids_per_batch=cfg["train"]["ids_per_batch"],
        samples_per_id=cfg["train"]["samples_per_id"],
        num_batches=cfg["train"].get("steps_per_epoch"),
        seed=cfg.get("seed", 42),
        rank=dist_info.rank,
        world_size=dist_info.world_size,
        spectrum_aware=cfg["train"].get("spectrum_aware_sampler", False),
    )
    eff_batch = sampler.batch_size * dist_info.world_size
    logger.info(
        f"[loader] per-rank batch={sampler.batch_size} (P={cfg['train']['ids_per_batch']} "
        f"x K={cfg['train']['samples_per_id']}) | world_size={dist_info.world_size} | "
        f"effective batch={eff_batch} | steps/epoch (per rank)={sampler.num_batches} | "
        f"spectrum_aware={sampler.spectrum_aware}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=data_cfg["num_workers"],
        pin_memory=True,
        collate_fn=collate_dict,
        persistent_workers=data_cfg["num_workers"] > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["eval"]["batch_size"],
        num_workers=data_cfg["num_workers"],
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_dict,
        persistent_workers=data_cfg["num_workers"] > 0,
    )
    return train_loader, val_loader, train_ds.class_ids, sampler


def build_model(cfg, num_classes, logger):
    mcfg = cfg["model"]
    lora_cfg = LoRAConfig(
        enable=mcfg["lora"]["enable"],
        rank=mcfg["lora"]["rank"],
        alpha=mcfg["lora"]["alpha"],
        dropout=mcfg["lora"].get("dropout", 0.0),
    )
    model = CrossSpectralDINOv2(
        backbone=mcfg["backbone"],
        pretrained=mcfg.get("pretrained", True),
        num_classes=num_classes,
        img_size=cfg["data"]["img_size"],
        proj_dim=mcfg.get("proj_dim", 128),
        freeze_backbone=mcfg.get("freeze_backbone", True),
        lora=lora_cfg,
        apa_s=cfg["loss"]["apa_s"],
        apa_m=cfg["loss"]["apa_m"],
    )
    trainable, total = count_parameters(model)
    logger.info(
        f"[model] {mcfg['backbone']} | embed_dim={model.embed_dim} | "
        f"params trainable/total = {trainable:,}/{total:,} ({100*trainable/total:.2f}%) | "
        f"lora_modules={len(model.lora_modules)}"
    )
    return model


def build_optimizer(model, cfg):
    tcfg = cfg["train"]
    groups = model.trainable_param_groups(
        lr_lora=tcfg["lr_lora"],
        lr_head=tcfg["lr_head"],
        weight_decay=tcfg["weight_decay"],
    )
    if tcfg["optimizer"].lower() == "adamw":
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    elif tcfg["optimizer"].lower() == "sgd":
        opt = torch.optim.SGD(groups, momentum=0.9, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer {tcfg['optimizer']!r}")
    return opt


def build_scheduler(optimizer, cfg, steps_per_epoch):
    tcfg = cfg["train"]
    total_steps = max(1, tcfg["epochs"] * steps_per_epoch)
    warmup_steps = max(0, tcfg["warmup_epochs"] * steps_per_epoch)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        if tcfg["scheduler"].lower() == "cosine":
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def resolve_amp(cfg, device: torch.device) -> Tuple[bool, Optional[torch.dtype]]:
    if not cfg["train"].get("amp", False):
        return False, None
    if device.type != "cuda":
        return False, None
    dtype_name = str(cfg["train"].get("amp_dtype", "bfloat16")).lower()
    if dtype_name in ("bfloat16", "bf16"):
        if not torch.cuda.is_bf16_supported():
            return True, torch.float16
        return True, torch.bfloat16
    if dtype_name in ("float16", "fp16", "half"):
        return True, torch.float16
    raise ValueError(f"Unknown amp_dtype: {dtype_name}")


def spectrum_to_tensor(spectra: List[str], mapping: Dict[str, int], device: torch.device) -> torch.Tensor:
    return torch.as_tensor([mapping[s] for s in spectra], dtype=torch.long, device=device)


def format_lr(opt) -> str:
    return ", ".join(f"{g.get('name', 'g'+str(i))}={g['lr']:.2e}" for i, g in enumerate(opt.param_groups))


def gather_reference_batch(tensor: torch.Tensor, dist_info: DistInfo) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Gather a same-shaped per-rank tensor for batch-level losses.

    Remote tensors are detached; the local slice is replaced with the original
    tensor so gradients still flow for anchors and local positives.
    """
    if not dist_info.enabled or dist_info.world_size == 1:
        local_idx = torch.arange(tensor.size(0), dtype=torch.long, device=tensor.device)
        return tensor, local_idx

    gathered = [torch.empty_like(tensor) for _ in range(dist_info.world_size)]
    dist.all_gather(gathered, tensor.detach().contiguous())
    gathered[dist_info.rank] = tensor
    ref = torch.cat(gathered, dim=0)
    start = dist_info.rank * tensor.size(0)
    local_idx = torch.arange(start, start + tensor.size(0), dtype=torch.long, device=tensor.device)
    return ref, local_idx


def _default_cross_pairs_for(spectra) -> List[Tuple[str, str]]:
    """3-pair sanity set on the largest CASIA-MS wavelength gaps."""
    s = [str(x) for x in spectra]
    if "WHT" in s and "850" in s and "940" in s:
        return [("460", "850"), ("460", "940"), ("WHT", "850")]
    if len(s) >= 2:
        return [(s[0], s[-1]), (s[-1], s[0])]
    return []


@torch.no_grad()
def validate(model_module, loader, device, logger, amp_dtype, spectra_in_data,
             gallery_idxs=(1, 2, 3), probe_idxs=(4, 5, 6)):
    """Compute same- and cross-spectrum metrics on the val split.

    Defaults gallery_idxs / probe_idxs match the CASIA-MS protocol used in
    the CASIA-MS protocol (6 captures per palm).
    """
    model_module.eval()
    bundle = extract_embeddings(model_module, loader, device, feature_key="bn_feat", amp_dtype=amp_dtype)
    feats = bundle["feats"]
    ids = bundle["class_ids"]
    spectra = bundle["spectra"]
    idxs = bundle["idxs"]

    g_set = np.array(list(gallery_idxs))
    p_set = np.array(list(probe_idxs))

    metrics: Dict[str, float] = {}

    same_eers, same_lines = [], []
    for s in [str(x) for x in spectra_in_data]:
        mask = spectra == s
        if mask.sum() < 2:
            continue
        sub_feats = feats[mask]
        sub_ids = ids[mask]
        sub_idxs = idxs[mask]
        gmask = np.isin(sub_idxs, g_set)
        pmask = np.isin(sub_idxs, p_set)
        if gmask.sum() == 0 or pmask.sum() == 0:
            continue
        m = evaluate_match(sub_feats[pmask], sub_ids[pmask], sub_feats[gmask], sub_ids[gmask])
        metrics[f"val_same_{s}_ACC"] = m["ACC"]
        metrics[f"val_same_{s}_EER"] = m["EER"]
        metrics[f"val_same_{s}_Rank1"] = m["Rank1"]
        same_eers.append(m["EER"])
        same_lines.append(f"{s:>5}: ACC={m['ACC']:.3f} EER={m['EER']:.4f} R@1={m['Rank1']:.3f}")
    if same_eers:
        metrics["val_same_meanEER"] = float(np.nanmean(same_eers))

    cross_pairs = _default_cross_pairs_for(spectra_in_data)
    cross_eers, cross_lines = [], []
    avail = set(np.unique(spectra).tolist())
    for g_s, p_s in cross_pairs:
        if g_s not in avail or p_s not in avail:
            continue
        gmask = (spectra == g_s) & np.isin(idxs, g_set)
        pmask = (spectra == p_s) & np.isin(idxs, p_set)
        if gmask.sum() == 0 or pmask.sum() == 0:
            continue
        m = evaluate_match(feats[pmask], ids[pmask], feats[gmask], ids[gmask])
        metrics[f"val_cross_{g_s}->{p_s}_ACC"] = m["ACC"]
        metrics[f"val_cross_{g_s}->{p_s}_EER"] = m["EER"]
        metrics[f"val_cross_{g_s}->{p_s}_Rank1"] = m["Rank1"]
        cross_eers.append(m["EER"])
        cross_lines.append(f"{g_s}->{p_s}: ACC={m['ACC']:.3f} EER={m['EER']:.4f} R@1={m['Rank1']:.3f}")
    if cross_eers:
        metrics["val_cross_meanEER"] = float(np.nanmean(cross_eers))

    score = metrics.get("val_cross_meanEER", metrics.get("val_same_meanEER", float("inf")))

    logger.info(SUB_LINE)
    logger.info("[val] same-spectrum  | " + "  ".join(same_lines) +
                (f"  | mean_EER={metrics['val_same_meanEER']:.4f}" if same_eers else ""))
    if cross_lines:
        logger.info("[val] cross-spectrum | " + "  ".join(cross_lines) +
                    f"  | mean_EER={metrics['val_cross_meanEER']:.4f}")
    return metrics, score


def train_one_epoch(
    model,
    model_module,
    loader,
    optimizer,
    scheduler,
    scaler,
    device,
    epoch,
    total_epochs,
    cfg,
    logger,
    hull_loss: AngularPalmprintAlignmentLoss,
    hull_weight: float,
    contrastive_loss: CrossSpectralContrastiveLoss,
    xspec_weight: float,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
    dist_info: DistInfo,
    spec_to_idx: Dict[str, int],
):
    model.train()
    t0 = time.time()
    log_interval = cfg["train"]["log_interval"]
    grad_clip = cfg["train"].get("grad_clip", 0.0)
    total = len(loader)

    running = {"loss": 0.0, "loss_id": 0.0, "loss_hull": 0.0, "loss_xspec": 0.0, "acc": 0.0}
    seen = 0

    for step, batch in enumerate(loader):
        x = batch["image"].to(device, non_blocking=True)
        y = batch["class_id"].to(device, non_blocking=True)
        idxs = batch["idx"].to(device, non_blocking=True)
        spec = spectrum_to_tensor(batch["spectrum"], spec_to_idx, device)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, labels=y)
                l_id = id_loss(out["logits"], y)
                if xspec_weight > 0:
                    l_xs = contrastive_loss(out["proj"], y, idxs, spec)
                else:
                    l_xs = torch.zeros((), device=device)
                if hull_weight > 0:
                    ref_feat, ref_indices = gather_reference_batch(out["bn_feat"], dist_info)
                    ref_y, _ = gather_reference_batch(y, dist_info)
                    ref_spec, _ = gather_reference_batch(spec, dist_info)
                    l_hull = hull_loss(
                        out["bn_feat"], y, spec,
                        reference_descriptors=ref_feat,
                        reference_labels=ref_y,
                        reference_spectra=ref_spec,
                        anchor_ref_indices=ref_indices,
                    )
                else:
                    l_hull = torch.zeros((), device=device)
                loss = l_id + hull_weight * l_hull + xspec_weight * l_xs
        else:
            out = model(x, labels=y)
            l_id = id_loss(out["logits"], y)
            if xspec_weight > 0:
                l_xs = contrastive_loss(out["proj"], y, idxs, spec)
            else:
                l_xs = torch.zeros((), device=device)
            if hull_weight > 0:
                ref_feat, ref_indices = gather_reference_batch(out["bn_feat"], dist_info)
                ref_y, _ = gather_reference_batch(y, dist_info)
                ref_spec, _ = gather_reference_batch(spec, dist_info)
                l_hull = hull_loss(
                    out["bn_feat"], y, spec,
                    reference_descriptors=ref_feat,
                    reference_labels=ref_y,
                    reference_spectra=ref_spec,
                    anchor_ref_indices=ref_indices,
                )
            else:
                l_hull = torch.zeros((), device=device)
            loss = l_id + hull_weight * l_hull + xspec_weight * l_xs

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
            optimizer.step()
        scheduler.step()

        with torch.no_grad():
            cos_logits = model_module.classifier.cosine(out["bn_feat"]).float()
            acc = (cos_logits.argmax(dim=1) == y).float().mean().item()

        bs = x.size(0)
        running["loss"] += loss.item() * bs
        running["loss_id"] += l_id.item() * bs
        running["loss_hull"] += float(l_hull.item()) * bs
        running["loss_xspec"] += float(l_xs.item()) * bs
        running["acc"] += acc * bs
        seen += bs

        if (step + 1) % log_interval == 0 or (step + 1) == total:
            cur_lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"[train] ep{epoch:03d} step {step+1:>4d}/{total:<4d} "
                f"lr={cur_lr:.2e}  "
                f"loss={running['loss']/seen:.4f}  "
                f"L_id={running['loss_id']/seen:.4f}  "
                f"L_hull={running['loss_hull']/seen:.4f}  "
                f"L_xspec={running['loss_xspec']/seen:.4f}  "
                f"acc@1={running['acc']/seen:.3f}  "
                f"({(step+1)/(time.time()-t0):.2f} it/s)"
            )

    avg = {k: v / max(1, seen) for k, v in running.items()}
    avg = {k: reduce_mean(v, dist_info.world_size, device) for k, v in avg.items()}
    avg["epoch_time"] = time.time() - t0
    return avg


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    if args.override:
        cfg = deep_update(cfg, parse_overrides(args.override))

    dist_info = init_distributed("nccl")
    set_seed(cfg.get("seed", 42) + dist_info.rank)
    device = torch.device(f"cuda:{dist_info.local_rank}" if torch.cuda.is_available() else "cpu")

    # only rank 0 creates the run directory; everyone else picks up the path via broadcast
    run_dir: Optional[Path] = None
    if dist_info.is_main:
        run_dir = make_run_dir(cfg["output_dir"], cfg.get("exp_name", "run"))
    barrier()
    if dist_info.enabled:
        path_list = [str(run_dir) if run_dir is not None else ""]
        dist.broadcast_object_list(path_list, src=0)
        run_dir = Path(path_list[0])

    logger = setup_logger("train", run_dir if dist_info.is_main else None,
                          log_filename="train.log", is_main=dist_info.is_main)

    if dist_info.is_main:
        logger.info(SEP_LINE)
        logger.info(f" OpenSpecPalm  |  exp={cfg.get('exp_name', 'run')}")
        logger.info(SEP_LINE)
        logger.info(f"[env] {env_summary()}")
        if dist_info.enabled:
            logger.info(f"[ddp] enabled | rank={dist_info.rank} local_rank={dist_info.local_rank} "
                        f"world_size={dist_info.world_size}")
        else:
            logger.info("[ddp] disabled (single-process)")
        logger.info(f"[run] outputs -> {run_dir}")
        with open(run_dir / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    train_loader, val_loader, class_ids, sampler = build_dataloaders(cfg, dist_info, logger)
    num_classes = max(class_ids) + 1
    spec_to_idx = build_spectrum_to_idx(cfg["data"]["spectra"])
    if dist_info.is_main:
        logger.info(f"[model] label space size = {num_classes}")
        logger.info(f"[data] dataset=casia  spectra={list(spec_to_idx.keys())}")

    model_module = build_model(cfg, num_classes=num_classes, logger=logger).to(device)
    if dist_info.enabled:
        model = DDP(
            model_module,
            device_ids=[dist_info.local_rank],
            output_device=dist_info.local_rank,
            find_unused_parameters=cfg["train"].get("find_unused_parameters", False),
        )
    else:
        model = model_module

    optimizer = build_optimizer(model_module, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    hull = AngularPalmprintAlignmentLoss(
        scale=cfg["loss"].get("hull_s", cfg["loss"]["apa_s"]),
        margin=cfg["loss"].get("hull_m", cfg["loss"]["apa_m"]),
        eta=cfg["loss"].get("hull_eta", cfg["loss"].get("apa_eta", 1.0)),
        tau_r=cfg["loss"].get("hull_tau_r", cfg["loss"].get("apa_tau_r", 0.05)),
    )
    contrastive = CrossSpectralContrastiveLoss(
        temperature=cfg["loss"]["xspec_temperature"],
        strict_pair=cfg["loss"]["xspec_strict_pair"],
    )
    hull_weight = float(cfg["loss"].get("hull_weight", 0.0))
    xspec_weight = float(cfg["loss"]["xspec_weight"])
    if dist_info.is_main:
        logger.info(f"[loss] angular head scale={cfg['loss']['apa_s']} margin={cfg['loss']['apa_m']}")
        logger.info(
            f"[loss] hull_weight={hull_weight} scale={hull.scale} margin={hull.margin} "
            f"eta={hull.eta} tau_r={hull.tau_r} ddp_gather={dist_info.enabled}"
        )
        logger.info(f"[loss] xspec_weight={xspec_weight} strict_pair={contrastive.strict_pair} "
                    f"tau={contrastive.temperature}")

    use_amp, amp_dtype = resolve_amp(cfg, device)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None
    if dist_info.is_main:
        if use_amp:
            logger.info(f"[amp] enabled dtype={amp_dtype} (set train.amp=false for fp32)")
        else:
            logger.info("[amp] disabled -> fp32 training (more stable, slightly slower)")

    start_epoch = 0
    best_score = float("inf")
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model_module.load_state_dict(ckpt["model"], strict=False)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", best_score))
        if dist_info.is_main:
            logger.info(f"[resume] loaded {args.resume} -> resume from epoch {start_epoch}")
    barrier()

    metrics_jsonl = run_dir / "metrics.jsonl" if dist_info.is_main else None

    total_epochs = cfg["train"]["epochs"]
    for epoch in range(start_epoch, total_epochs):
        sampler.set_epoch(epoch)
        if dist_info.is_main:
            logger.info("")
            logger.info(SEP_LINE)
            logger.info(f" Epoch {epoch+1:03d} / {total_epochs:03d}  |  start={time.strftime('%Y-%m-%d %H:%M:%S')}")
            logger.info(SEP_LINE)

        train_stats = train_one_epoch(
            model, model_module, train_loader, optimizer, scheduler, scaler,
            device, epoch, total_epochs, cfg, logger, hull, hull_weight, contrastive, xspec_weight,
            use_amp, amp_dtype, dist_info, spec_to_idx,
        )

        val_metrics: Optional[Dict[str, float]] = None
        score = float("inf")
        if dist_info.is_main:
            logger.info(SUB_LINE)
            logger.info(
                f"[summary] epoch {epoch+1:03d}/{total_epochs:03d} train  "
                f"loss={train_stats['loss']:.4f}  "
                f"L_id={train_stats['loss_id']:.4f}  "
                f"L_hull={train_stats['loss_hull']:.4f}  "
                f"L_xspec={train_stats['loss_xspec']:.4f}  "
                f"acc@1={train_stats['acc']:.3f}  "
                f"lr=[{format_lr(optimizer)}]  "
                f"time={train_stats['epoch_time']:.1f}s"
            )

            do_val = (epoch + 1) % cfg["train"]["val_interval"] == 0 or (epoch + 1) == total_epochs
            if do_val:
                val_gallery = tuple(cfg["data"].get("val_gallery_idxs", (1, 2, 3)))
                val_probe = tuple(cfg["data"].get("val_probe_idxs", (4, 5, 6)))
                val_metrics, score = validate(
                    model_module, val_loader, device, logger, amp_dtype, cfg["data"]["spectra"],
                    gallery_idxs=val_gallery, probe_idxs=val_probe,
                )

            is_best = val_metrics is not None and score < best_score
            if is_best:
                prev = best_score
                best_score = score
                logger.info(
                    f"[ckpt]  *** new best (cross_meanEER={best_score:.4f}, previous="
                    f"{('inf' if prev == float('inf') else f'{prev:.4f}')}) -> saved best.pt ***"
                )

            ckpt_state = {
                "epoch": epoch,
                "model": model_module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config": cfg,
                "best_score": best_score,
                "score": score,
                "metrics": val_metrics,
            }
            save_checkpoint(ckpt_state, run_dir / "last.pt")
            if is_best:
                save_checkpoint(ckpt_state, run_dir / "best.pt")

            record = {"epoch": epoch + 1, **train_stats, **(val_metrics or {})}
            with open(metrics_jsonl, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        barrier()

    if dist_info.is_main:
        logger.info("")
        logger.info(SEP_LINE)
        logger.info(f" Training done. best cross_meanEER={best_score:.4f} | run={run_dir}")
        logger.info(SEP_LINE)
        from src.utils import dump_json
        dump_json({"best_score": best_score, "run_dir": str(run_dir)}, run_dir / "summary.json")
    cleanup_distributed()


if __name__ == "__main__":
    main()
