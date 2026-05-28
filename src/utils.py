"""Common utilities: config, seeding, logging, checkpoint, distributed."""
from __future__ import annotations

import json
import logging
import os
import random
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.distributed as dist
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_overrides(overrides: list[str]) -> Dict[str, Any]:
    """Turn ``["a.b=1", "c=foo"]`` into a nested dict ``{"a": {"b": 1}, "c": "foo"}``.

    Values are parsed with ``yaml.safe_load`` so ints/floats/bools/strings work
    without manual casting.
    """
    result: Dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Bad override (need key=value): {item!r}")
        key, value = item.split("=", 1)
        try:
            value = yaml.safe_load(value)
        except yaml.YAMLError:
            pass
        ref = result
        parts = key.split(".")
        for p in parts[:-1]:
            ref = ref.setdefault(p, {})
        ref[parts[-1]] = value
    return result


def setup_logger(
    name: str,
    log_dir: str | Path | None = None,
    log_filename: str = "train.log",
    is_main: bool = True,
) -> logging.Logger:
    """Set up a console + file logger. Non-main ranks get a logger that drops everything."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.propagate = False
    if not is_main:
        logger.setLevel(logging.WARNING)
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / log_filename)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------


@dataclass
class DistInfo:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(backend: str = "nccl") -> DistInfo:
    """Initialise ``torch.distributed`` from torchrun env vars; return a ``DistInfo``.

    If ``RANK`` is not set we run in single-process mode (no init).
    """
    if "RANK" not in os.environ:
        return DistInfo(enabled=False, rank=0, local_rank=0, world_size=1)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return DistInfo(enabled=True, rank=rank, local_rank=local_rank, world_size=world_size)


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def reduce_mean(value: float, world_size: int, device: torch.device) -> float:
    """All-reduce a Python float to the mean across processes (no-op if world_size <= 1)."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item() / world_size)


def make_run_dir(base: str | Path, name: str) -> Path:
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = base / f"{name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_checkpoint(state: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def count_parameters(module: torch.nn.Module) -> tuple[int, int]:
    """Return ``(trainable, total)`` parameter counts."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return trainable, total


def dump_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def env_summary() -> str:
    parts = [
        f"torch={torch.__version__}",
        f"cuda={torch.cuda.is_available()}",
        f"device_count={torch.cuda.device_count()}",
    ]
    if torch.cuda.is_available():
        parts.append(f"device0={torch.cuda.get_device_name(0)}")
    return ", ".join(parts)
