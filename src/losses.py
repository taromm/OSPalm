"""Loss functions for OpenSpecPalm training.

The current paper uses two batch-defined objectives:

    - ``AngularPalmprintAlignmentLoss`` (APA): estimates spectrum-balanced
      hyperspherical identity hulls from the mini-batch and applies a
      boundary-aware angular softmax. It does not keep persistent class
      prototypes.
    - ``CrossSpectralContrastiveLoss`` (CSC): collapses acquisition orbits by
      pulling same-identity, same-capture, different-spectrum samples together
      in the projection space.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def id_loss(logits: torch.Tensor, labels: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    """Identity supervision = cross-entropy over identity logits."""
    return F.cross_entropy(logits, labels, label_smoothing=label_smoothing)


class AngularPalmprintAlignmentLoss(nn.Module):
    """Non-parametric Angular Palmprint Alignment (APA) loss.

    For every identity present in the batch, APA estimates a spectrum-balanced
    center and a soft angular hull radius on the unit hypersphere. Each anchor
    is then scored against the farthest admissible genuine boundary and the
    nearest impostor boundaries, matching the cosine geometry used at
    deployment time.
    """

    def __init__(
        self,
        scale: float = 30.0,
        margin: float = 0.5,
        eta: float = 1.0,
        tau_r: float = 0.05,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if scale <= 0:
            raise ValueError("scale must be positive")
        if tau_r <= 0:
            raise ValueError("tau_r must be positive")
        self.scale = float(scale)
        self.margin = float(margin)
        self.eta = float(eta)
        self.tau_r = float(tau_r)
        self.eps = float(eps)

    def _angle(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        cos = (a * b).sum(dim=-1).clamp(-1.0 + self.eps, 1.0 - self.eps)
        return torch.acos(cos)

    def _center_radius(
        self,
        u: torch.Tensor,
        labels: torch.Tensor,
        spectra: torch.Tensor,
        class_id: torch.Tensor,
        exclude: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = labels.eq(class_id)
        if exclude is not None:
            mask[exclude] = False
        positions = torch.nonzero(mask, as_tuple=False).flatten()
        if positions.numel() == 0:
            raise ValueError("cannot estimate APA hull from an empty identity set")

        spec_ids = torch.unique(spectra[positions], sorted=True)
        spec_means = []
        for sid in spec_ids:
            spec_pos = positions[spectra[positions].eq(sid)]
            spec_means.append(u[spec_pos].mean(dim=0))
        center_raw = torch.stack(spec_means, dim=0).sum(dim=0)
        center = F.normalize(center_raw, dim=0)

        angles = self._angle(u[positions], center.unsqueeze(0))
        radius = self.tau_r * (torch.logsumexp(angles / self.tau_r, dim=0) - math.log(positions.numel()))
        return center, radius, positions

    def forward(
        self,
        descriptors: torch.Tensor,
        labels: torch.Tensor,
        spectra: torch.Tensor,
        reference_descriptors: Optional[torch.Tensor] = None,
        reference_labels: Optional[torch.Tensor] = None,
        reference_spectra: Optional[torch.Tensor] = None,
        anchor_ref_indices: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ):
        if descriptors.dim() != 2:
            raise ValueError(f"descriptors must be 2D, got shape {tuple(descriptors.shape)}")
        if labels.dim() != 1 or spectra.dim() != 1:
            raise ValueError("labels and spectra must be 1D tensors")
        if descriptors.size(0) != labels.numel() or labels.numel() != spectra.numel():
            raise ValueError("descriptors, labels and spectra must have matching batch size")

        u = F.normalize(descriptors.float(), dim=-1)
        labels = labels.to(device=u.device)
        spectra = spectra.to(device=u.device)

        if reference_descriptors is None:
            ref_u = u
            ref_labels = labels
            ref_spectra = spectra
            if anchor_ref_indices is None:
                anchor_ref_indices = torch.arange(u.size(0), dtype=torch.long, device=u.device)
        else:
            if reference_labels is None or reference_spectra is None:
                raise ValueError("reference labels/spectra are required when reference descriptors are provided")
            ref_u = F.normalize(reference_descriptors.float(), dim=-1)
            ref_labels = reference_labels.to(device=u.device)
            ref_spectra = reference_spectra.to(device=u.device)
            if ref_u.size(0) != ref_labels.numel() or ref_labels.numel() != ref_spectra.numel():
                raise ValueError("reference descriptors, labels and spectra must have matching batch size")
            if anchor_ref_indices is not None:
                anchor_ref_indices = anchor_ref_indices.to(device=u.device)

        classes = torch.unique(ref_labels, sorted=True)
        if classes.numel() < 2:
            zero = u.new_zeros(())
            if return_logits:
                return zero, u.new_zeros((u.size(0), 0)), labels.new_zeros((u.size(0),))
            return zero

        centers, radii = [], []
        for class_id in classes:
            center, radius, _ = self._center_radius(ref_u, ref_labels, ref_spectra, class_id)
            centers.append(center)
            radii.append(radius)
        centers_t = torch.stack(centers, dim=0)
        radii_t = torch.stack(radii, dim=0)

        logits_rows = []
        target_rows = []
        for i in range(u.size(0)):
            class_pos = torch.nonzero(classes.eq(labels[i]), as_tuple=False).flatten()
            if class_pos.numel() != 1:
                continue
            target_pos = int(class_pos.item())

            # Leave-one-out target hull prevents an anchor from shrinking its
            # own genuine boundary.
            exclude_ref = None
            if anchor_ref_indices is not None:
                exclude_ref = int(anchor_ref_indices[i].item())
            if ref_labels.eq(labels[i]).sum() > 1 and exclude_ref is not None:
                target_center, target_radius, _ = self._center_radius(
                    ref_u, ref_labels, ref_spectra, labels[i], exclude=exclude_ref
                )
            else:
                target_center = centers_t[target_pos]
                target_radius = radii_t[target_pos]

            theta = self._angle(u[i].unsqueeze(0), centers_t).squeeze(0)
            impostor_phi = torch.cos(torch.clamp(theta - self.eta * radii_t, min=0.0))

            target_theta = self._angle(u[i].unsqueeze(0), target_center.unsqueeze(0)).squeeze(0)
            target_phi = torch.cos(target_theta + self.margin + self.eta * target_radius)

            row = impostor_phi.clone()
            row[target_pos] = target_phi
            logits_rows.append(row * self.scale)
            target_rows.append(target_pos)

        if not logits_rows:
            zero = u.new_zeros(())
            if return_logits:
                return zero, u.new_zeros((0, classes.numel())), labels.new_zeros((0,))
            return zero

        logits = torch.stack(logits_rows, dim=0)
        targets = torch.as_tensor(target_rows, dtype=torch.long, device=u.device)
        loss = F.cross_entropy(logits, targets)
        if return_logits:
            return loss, logits, targets
        return loss


class CrossSpectralContrastiveLoss(nn.Module):
    """Cross-Spectral Contrastive (CSC) loss with two acquisition-structured
    positive-set definitions.

    For an anchor :math:`i` with embedding :math:`z_i` (L2-normalised), the
    loss is

    .. math::
        L_i = -\\frac{1}{|P(i)|} \\sum_{p \\in P(i)} \\log
                \\frac{\\exp(z_i \\cdot z_p / \\tau)}{\\sum_{a \\in A(i)} \\exp(z_i \\cdot z_a / \\tau)}

    where :math:`A(i)` is every other sample in the batch and :math:`P(i)`
    is the acquisition-structured positive set:

    - ``strict_pair=True`` (default, synchronous-orbit CSC): same identity,
      same idx, **different** spectrum -- only simultaneously acquired
      multispectral twins observed by the sensor.
    - ``strict_pair=False`` (dense identity-orbit variant): same identity, any
      spectrum / idx -- useful only as an auxiliary ablation.
    """

    def __init__(self, temperature: float = 0.1, strict_pair: bool = True) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.strict_pair = strict_pair

    def forward(
        self,
        features: torch.Tensor,
        class_ids: torch.Tensor,
        idxs: Optional[torch.Tensor] = None,
        spectra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if features.dim() != 2:
            raise ValueError(f"features must be 2D, got shape {tuple(features.shape)}")
        device = features.device
        bsz = features.size(0)

        # Run the loss in fp32 -- numerically much safer under bf16/fp16 autocast.
        features = F.normalize(features.float(), dim=-1)
        sim = features @ features.t() / self.temperature

        self_mask = torch.eye(bsz, dtype=torch.bool, device=device)
        labels = class_ids.view(-1, 1)
        same_id = labels.eq(labels.t())

        if self.strict_pair:
            if idxs is None or spectra is None:
                raise ValueError("strict_pair=True requires idxs and spectra tensors")
            same_idx = idxs.view(-1, 1).eq(idxs.view(1, -1))
            diff_spec = ~spectra.view(-1, 1).eq(spectra.view(1, -1))
            pos_mask = same_id & same_idx & diff_spec
        else:
            pos_mask = same_id & ~self_mask

        # numerically-stable log-softmax over all non-self entries
        sim_max = sim.masked_fill(self_mask, float("-inf")).max(dim=-1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim - sim_max)
        exp_sim = exp_sim.masked_fill(self_mask, 0.0)
        denom = exp_sim.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        log_prob = (sim - sim_max) - torch.log(denom)

        pos_per_anchor = pos_mask.sum(dim=-1)
        valid = pos_per_anchor > 0
        if not valid.any():
            return features.new_zeros(())

        per_anchor = -(log_prob * pos_mask.float()).sum(dim=-1) / pos_per_anchor.clamp(min=1).float()
        return per_anchor[valid].mean()
