"""Lightweight LoRA implementation for ViT-style attention layers.

Reference: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022.

We wrap an existing ``nn.Linear`` (e.g. the fused ``qkv`` projection in a
``timm`` ViT block) with a low-rank delta:

    y = W x + (B A) x * (alpha / r)

The original ``W`` is frozen and only ``A``, ``B`` are trainable.
"""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps an existing ``nn.Linear`` and adds a trainable low-rank delta."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank must be > 0")
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.lora_A = nn.Parameter(torch.zeros(r, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def extra_repr(self) -> str:
        return f"in={self.base.in_features}, out={self.base.out_features}, r={self.r}, alpha={self.alpha}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.lora_dropout(x) @ self.lora_A.t()
        delta = delta @ self.lora_B.t()
        return out + delta * self.scaling


def inject_lora_into_vit_attention(
    model: nn.Module,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    target_substr: str = ".attn.qkv",
) -> List[str]:
    """Replace every ``attn.qkv`` ``nn.Linear`` in ``model`` with a ``LoRALinear``.

    Works for ``timm`` ViT blocks where the attention's QKV projection lives
    at ``block.attn.qkv``. Returns the list of replaced module paths.
    """
    replaced: List[str] = []
    targets = []
    for name, module in model.named_modules():
        if name.endswith(target_substr) and isinstance(module, nn.Linear):
            targets.append(name)

    for name in targets:
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        original = getattr(parent, attr)
        wrapped = LoRALinear(original, r=rank, alpha=alpha, dropout=dropout)
        setattr(parent, attr, wrapped)
        replaced.append(name)
    return replaced


def freeze_non_lora(model: nn.Module) -> None:
    """Freeze every parameter except those that belong to ``LoRALinear``."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)
        else:
            for p in module.parameters(recurse=False):
                p.requires_grad_(False)
