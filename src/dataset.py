"""CASIA Multi-Spectral PalmprintV1 dataset and per-identity splits.

Filename convention: ``{l|r}_{ID}_{idx}.jpg`` where
    - ``l|r``  : left / right hand
    - ``ID``   : 1..100 (subject id)
    - ``idx``  : 1..6   (collection index, 1-3 = session1, 4-6 = session2)

Class id encoding: 200 identities = 100 subjects x {l, r}.
We assign ``class_id = (pid - 1) * 2 + (1 if hand == 'r' else 0)`` so the
first half (0..99) is left-hand and the second half (100..199) is right-hand.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


SPECTRA_ALL: Tuple[str, ...] = ("460", "630", "700", "850", "940", "WHT")
FILENAME_RE = re.compile(r"^([lr])_(\d+)_(\d+)\.jpg$", re.IGNORECASE)


def encode_class_id(hand: str, pid: int) -> int:
    if hand.lower() not in ("l", "r"):
        raise ValueError(f"hand must be 'l' or 'r', got {hand!r}")
    return (pid - 1) * 2 + (1 if hand.lower() == "r" else 0)


def decode_class_id(class_id: int) -> Tuple[str, int]:
    pid = class_id // 2 + 1
    hand = "r" if class_id % 2 else "l"
    return hand, pid


def parse_filename(name: str) -> Optional[Tuple[str, int, int]]:
    m = FILENAME_RE.match(name)
    if not m:
        return None
    hand = m.group(1).lower()
    pid = int(m.group(2))
    idx = int(m.group(3))
    return hand, pid, idx


def list_identities(root: Union[str, Path], reference_spectrum: str = "460") -> List[Tuple[str, int]]:
    """Return sorted list of all ``(hand, pid)`` identities found in the data root."""
    folder = Path(root) / f"CASIA-{reference_spectrum}"
    if not folder.is_dir():
        raise FileNotFoundError(f"Spectrum folder not found: {folder}")
    ids: set[Tuple[str, int]] = set()
    for f in folder.iterdir():
        meta = parse_filename(f.name)
        if meta is None:
            continue
        hand, pid, _idx = meta
        ids.add((hand, pid))
    return sorted(ids)


def load_split(splits_dir: Union[str, Path], split: str) -> List[Tuple[str, int]]:
    path = Path(splits_dir) / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    with open(path, "r") as f:
        items = json.load(f)
    return [(it["hand"].lower(), int(it["pid"])) for it in items]


@dataclass(frozen=True)
class Sample:
    path: Path
    hand: str
    pid: int
    idx: int
    spectrum: str
    class_id: int


def build_samples(
    root: Union[str, Path],
    identities: Sequence[Tuple[str, int]],
    spectra: Sequence[str] = SPECTRA_ALL,
    idx_filter: Optional[Sequence[int]] = None,
) -> List[Sample]:
    """Materialise the ``Sample`` list for a given subset of identities/spectra."""
    root = Path(root)
    id_set = {(h.lower(), int(p)) for h, p in identities}
    keep_idx = set(int(i) for i in idx_filter) if idx_filter is not None else None
    samples: List[Sample] = []
    for spec in spectra:
        folder = root / f"CASIA-{spec}"
        if not folder.is_dir():
            raise FileNotFoundError(f"Spectrum folder not found: {folder}")
        for f in folder.iterdir():
            meta = parse_filename(f.name)
            if meta is None:
                continue
            hand, pid, idx = meta
            if (hand, pid) not in id_set:
                continue
            if keep_idx is not None and idx not in keep_idx:
                continue
            samples.append(
                Sample(
                    path=f,
                    hand=hand,
                    pid=pid,
                    idx=idx,
                    spectrum=str(spec),
                    class_id=encode_class_id(hand, pid),
                )
            )
    samples.sort(key=lambda s: (s.class_id, s.idx, s.spectrum))
    return samples


def default_transforms(img_size: int = 518, train: bool = True) -> transforms.Compose:
    """Standard DINOv2-friendly preprocessing.

    Inputs are grayscale palms; we replicate to 3 channels and apply ImageNet
    normalisation (DINOv2 was trained with that). For training we add mild
    geometric / photometric augs that respect identity and spectrum.
    """
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    if train:
        ops = [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(int(img_size * 1.10), antialias=True),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))],
                p=0.5,
            ),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
        ]
    else:
        ops = [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(img_size, antialias=True),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    return transforms.Compose(ops)


class CASIAMSPalmprint(Dataset):
    """Single-image CASIA-MS-PalmprintV1 dataset.

    Each item returns a dict::

        {
          "image":     Tensor (C, H, W),
          "class_id":  int,
          "idx":       int,
          "spectrum":  str,
          "hand":      str,
          "pid":       int,
          "path":      str,
        }
    """

    def __init__(
        self,
        root: Union[str, Path],
        identities: Sequence[Tuple[str, int]],
        spectra: Sequence[str] = SPECTRA_ALL,
        transform: Optional[transforms.Compose] = None,
        img_size: int = 518,
        train: bool = False,
        idx_filter: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.spectra = tuple(str(s) for s in spectra)
        self.transform = transform if transform is not None else default_transforms(img_size, train)
        self.samples: List[Sample] = build_samples(
            self.root, identities, self.spectra, idx_filter=idx_filter,
        )
        if len(self.samples) == 0:
            raise RuntimeError("No samples were found. Check data root, splits and spectra.")
        self._build_indices()

    def _build_indices(self) -> None:
        self.by_class: Dict[int, List[int]] = defaultdict(list)
        self.by_class_idx: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        self.by_class_spectrum: Dict[Tuple[int, str], List[int]] = defaultdict(list)
        for i, s in enumerate(self.samples):
            self.by_class[s.class_id].append(i)
            self.by_class_idx[(s.class_id, s.idx)].append(i)
            self.by_class_spectrum[(s.class_id, s.spectrum)].append(i)
        self.class_ids: List[int] = sorted(self.by_class.keys())

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, sample: Sample) -> torch.Tensor:
        img = Image.open(sample.path).convert("L")
        return self.transform(img)

    def __getitem__(self, index: int) -> Dict:
        s = self.samples[index]
        image = self._load(s)
        return {
            "image": image,
            "class_id": int(s.class_id),
            "idx": int(s.idx),
            "spectrum": s.spectrum,
            "hand": s.hand,
            "pid": int(s.pid),
            "path": str(s.path),
        }


def collate_dict(batch: List[Dict]) -> Dict[str, torch.Tensor | List]:
    """Default collate that stacks tensors and keeps strings/ints as lists/tensors."""
    out: Dict[str, torch.Tensor | List] = {}
    for k in batch[0].keys():
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            out[k] = torch.stack(vals, dim=0)
        elif isinstance(vals[0], int):
            out[k] = torch.as_tensor(vals, dtype=torch.long)
        else:
            out[k] = vals
    return out
