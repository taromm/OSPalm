"""OpenSpecPalm: open-set cross-spectral palmprint recognition.

Pipeline::

                       x  (any spectrum, 1ch -> 3ch)
                       |
                       v
                +--------------+
                |  DINOv2 ViT  |  (frozen + LoRA on attn.qkv)
                +--------------+
                       |
                CLS token f  in R^D
                       |
                  BatchNorm-neck
                       |
                       v
              +---------+----------+
              |                    |
              v                    v
           APA head       Projection MLP
        (train only)       (q in R^P, L2-norm)
              |                    |
            L_id              L_xspec (CSC)

At inference time only the BN-neck feature is used for cosine matching.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import inject_lora_into_vit_attention


@dataclass
class LoRAConfig:
    enable: bool = True
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.0


class APAHead(nn.Module):
    """Trainable identity head used during training.

    The head is discarded at inference time; open-set matching uses only the
    BN-neck descriptor. Keeping this supervised path is important for stable
    LoRA adaptation on CASIA's small identity set.
    """

    def __init__(self, in_features: int, num_classes: int, s: float = 30.0, m: float = 0.5) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

        self._cos_m = math.cos(m)
        self._sin_m = math.sin(m)
        self._th = math.cos(math.pi - m)
        self._mm = math.sin(math.pi - m) * m

    def cosine(self, features: torch.Tensor) -> torch.Tensor:
        return F.linear(F.normalize(features, dim=-1), F.normalize(self.weight, dim=-1))

    def forward(self, features: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        cosine = self.cosine(features).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        if labels is None:
            return cosine * self.s

        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=0.0))
        phi = cosine * self._cos_m - sine * self._sin_m
        phi = torch.where(cosine > self._th, phi, cosine - self._mm)

        one_hot = torch.zeros_like(cosine).scatter_(1, labels.view(-1, 1), 1.0)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.s


class ProjectionMLP(nn.Module):
    """Two-layer projection MLP that outputs L2-normalised embeddings."""

    def __init__(self, in_dim: int, hidden_dim: Optional[int] = None, out_dim: int = 128) -> None:
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, dim=-1)


class CrossSpectralDINOv2(nn.Module):
    """OpenSpecPalm: DINOv2 backbone + LoRA + BN-neck + heads.

    Parameters
    ----------
    backbone : str
        timm model name (default ``vit_base_patch14_dinov2.lvd142m``).
    num_classes : int
        Number of training identity classes for the train-only angular head.
    img_size : int
        Input resolution (must be divisible by patch size 14). Default 518.
    proj_dim : int
        Output dimensionality of the projection MLP for ``L_xspec``.
    freeze_backbone : bool
        If True, the original backbone weights are frozen and only LoRA + heads train.
    lora : LoRAConfig
        LoRA hyper-parameters. Set ``enable=False`` for linear probe.
    """

    def __init__(
        self,
        backbone: str = "vit_base_patch14_dinov2.lvd142m",
        pretrained: bool = True,
        num_classes: int = 200,
        img_size: int = 518,
        proj_dim: int = 128,
        freeze_backbone: bool = True,
        lora: Optional[LoRAConfig] = None,
        apa_s: float = 30.0,
        apa_m: float = 0.5,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.img_size = img_size
        try:
            self.backbone = timm.create_model(
                backbone,
                pretrained=pretrained,
                num_classes=0,
                img_size=img_size,
            )
        except TypeError:
            self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.embed_dim = int(self.backbone.num_features)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        self.lora_cfg = lora or LoRAConfig()
        self.lora_modules: List[str] = []
        if self.lora_cfg.enable:
            self.lora_modules = inject_lora_into_vit_attention(
                self.backbone,
                rank=self.lora_cfg.rank,
                alpha=self.lora_cfg.alpha,
                dropout=self.lora_cfg.dropout,
            )

        self.bn_neck = nn.BatchNorm1d(self.embed_dim)
        nn.init.constant_(self.bn_neck.bias, 0.0)
        self.bn_neck.bias.requires_grad_(False)

        self.classifier = APAHead(self.embed_dim, num_classes, s=apa_s, m=apa_m)
        self.projector = ProjectionMLP(self.embed_dim, hidden_dim=self.embed_dim, out_dim=proj_dim)

    def trainable_param_groups(self, lr_lora: float, lr_head: float, weight_decay: float = 0.0) -> List[Dict]:
        """Return param groups suitable for AdamW: LoRA at lr_lora, heads at lr_head."""
        lora_params, head_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in name:
                lora_params.append(p)
            else:
                head_params.append(p)
        groups = []
        if lora_params:
            groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": weight_decay, "name": "lora"})
        if head_params:
            groups.append({"params": head_params, "lr": lr_head, "weight_decay": weight_decay, "name": "heads"})
        return groups

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        feat = self.forward_features(x)
        bn_feat = self.bn_neck(feat)
        proj = self.projector(feat)
        if labels is not None:
            logits = self.classifier(bn_feat, labels)
        else:
            logits = self.classifier(bn_feat)
        return {
            "feat": feat,
            "bn_feat": bn_feat,
            "proj": proj,
            "logits": logits,
        }

    @torch.no_grad()
    def extract_embedding(self, x: torch.Tensor, mode: str = "bn_feat") -> torch.Tensor:
        """Convenience: return the embedding used for matching at evaluation time.

        ``mode`` is one of ``feat``, ``bn_feat`` (default), or ``proj``. The
        returned tensor is L2-normalised so cosine similarity reduces to dot.
        """
        out = self.forward(x, labels=None)
        emb = out[mode]
        return F.normalize(emb, dim=-1)
