"""Identity-balanced (PK) batch sampler.

Each batch contains ``P`` identities and ``K`` samples per identity, drawn from
``dataset.by_class``. This guarantees that every anchor has positive samples
inside the batch. When synchronous CSC is enabled, ``spectrum_aware=True``
draws same-capture cross-spectrum pairs so each anchor has a strict positive.
"""
from __future__ import annotations

import random
from typing import Iterator, List, Optional

from torch.utils.data import Sampler


class IdentityBalancedSampler(Sampler[List[int]]):
    """Yields batches of size ``ids_per_batch * samples_per_id``.

    Parameters
    ----------
    dataset :
        Anything exposing ``dataset.by_class : dict[class_id, list[index]]``
        (the ``CASIAMSPalmprint`` class in this repo).
    ids_per_batch :
        Number of distinct identities ``P`` per batch.
    samples_per_id :
        Number of samples ``K`` per identity per batch (sampled with
        replacement if a class has fewer than ``K`` items).
    num_batches :
        Optional override for the number of batches per epoch. Defaults to
        ``len(class_ids) // ids_per_batch``.
    seed :
        Base RNG seed; combined with ``set_epoch`` for shuffling.
    """

    def __init__(
        self,
        dataset,
        ids_per_batch: int = 16,
        samples_per_id: int = 4,
        num_batches: Optional[int] = None,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        spectrum_aware: bool = False,
    ) -> None:
        if not hasattr(dataset, "by_class"):
            raise AttributeError("dataset is expected to expose `.by_class` (see CASIAMSPalmprint).")
        if world_size < 1 or rank < 0 or rank >= world_size:
            raise ValueError(f"invalid rank/world_size: rank={rank} world_size={world_size}")
        self.dataset = dataset
        self.ids_per_batch = ids_per_batch
        self.samples_per_id = samples_per_id
        self.batch_size = ids_per_batch * samples_per_id
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.spectrum_aware = bool(spectrum_aware)
        self.epoch = 0

        self.class_ids: List[int] = sorted(dataset.by_class.keys())
        if len(self.class_ids) < ids_per_batch:
            raise ValueError(
                f"Need at least ids_per_batch={ids_per_batch} identities, got {len(self.class_ids)}"
            )
        if num_batches is None:
            total_samples = sum(len(v) for v in dataset.by_class.values())
            eff_batch = self.batch_size * self.world_size
            num_batches = max(1, total_samples // eff_batch)
        self.num_batches = max(1, int(num_batches))

    def _sample_plain(self, rng: random.Random, cid: int) -> List[int]:
        pool = self.dataset.by_class[cid]
        if len(pool) >= self.samples_per_id:
            return rng.sample(pool, self.samples_per_id)
        return [rng.choice(pool) for _ in range(self.samples_per_id)]

    def _sample_spectrum_aware(self, rng: random.Random, cid: int) -> List[int]:
        """Draw same-idx, different-spectrum pairs for strict CSC positives."""
        if not hasattr(self.dataset, "by_class_idx") or self.samples_per_id < 2:
            return self._sample_plain(rng, cid)

        groups = [
            list(v)
            for (class_id, _idx), v in sorted(self.dataset.by_class_idx.items())
            if class_id == cid and len(v) > 0
        ]
        if not groups:
            return self._sample_plain(rng, cid)

        rng.shuffle(groups)
        picks: List[int] = []
        cursor = 0
        while len(picks) + 1 < self.samples_per_id:
            group = groups[cursor % len(groups)]
            cursor += 1
            if len(group) >= 2:
                by_spec = {}
                for sample_idx in group:
                    sample = self.dataset.samples[sample_idx]
                    by_spec.setdefault(str(sample.spectrum), []).append(sample_idx)
                if len(by_spec) >= 2:
                    spec_a, spec_b = rng.sample(list(by_spec.keys()), 2)
                    pair = [rng.choice(by_spec[spec_a]), rng.choice(by_spec[spec_b])]
                else:
                    pair = rng.sample(group, 2)
            else:
                pair = [group[0], group[0]]
            picks.extend(pair)

        if len(picks) < self.samples_per_id:
            pool = self.dataset.by_class[cid]
            picks.append(rng.choice(pool))
        return picks[: self.samples_per_id]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        # rank-aware seeding so different ranks see disjoint draws but same coverage
        rng = random.Random(self.seed + self.epoch * 1009 + self.rank * 7919)
        all_ids = list(self.class_ids)
        rng.shuffle(all_ids)

        cursor = 0
        for _ in range(self.num_batches):
            if cursor + self.ids_per_batch > len(all_ids):
                rng.shuffle(all_ids)
                cursor = 0
            id_chunk = all_ids[cursor : cursor + self.ids_per_batch]
            cursor += self.ids_per_batch

            batch: List[int] = []
            for cid in id_chunk:
                if self.spectrum_aware:
                    picks = self._sample_spectrum_aware(rng, cid)
                else:
                    picks = self._sample_plain(rng, cid)
                batch.extend(picks)
            yield batch

    def __len__(self) -> int:
        return self.num_batches
