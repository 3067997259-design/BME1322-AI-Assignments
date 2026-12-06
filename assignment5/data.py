"""Data loading, deterministic transforms, nested subsets, and spatial mask probes for DermaMNIST."""

from __future__ import annotations

import hashlib
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

for _env_key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import numpy as np
import torch
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler
from torch.utils.data._utils.worker import _generate_state
from torchvision import transforms

CLASSES: Tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
CLASS_NAMES_EN: Dict[str, str] = {
    "akiec": "actinic keratoses",
    "bcc": "basal cell carcinoma",
    "bkl": "benign keratosis",
    "df": "dermatofibroma",
    "mel": "melanoma",
    "nv": "melanocytic nevus",
    "vasc": "vascular lesion",
}
CLASS_NAMES_ZH: Dict[str, str] = {
    "akiec": "光化性角化病",
    "bcc": "基底细胞癌",
    "bkl": "良性角化病",
    "df": "皮肤纤维瘤",
    "mel": "黑色素瘤",
    "nv": "黑色素细胞痣",
    "vasc": "血管性病变",
}

# Fixed training-split per-channel statistics (0-1 scale), specified in handout §2.2.
NORM_MEAN: Tuple[float, float, float] = (0.7631, 0.5381, 0.5614)
NORM_STD: Tuple[float, float, float] = (0.1366, 0.1543, 0.1692)

MEL_INDEX: int = 4
NV_INDEX: int = 5
EXPECTED_SPLITS: Dict[str, int] = {"train": 7007, "val": 1003, "test": 2005}


def default_data_path() -> Path:
    """Locate assignment5-data/dermamnist_28.npz relative to the repository root."""
    return Path(__file__).resolve().parent.parent / "assignment5-data" / "dermamnist_28.npz"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SpatialMaskTransform:
    """Picklable tensor mask transform for §4.8 input mask probes.

    Applied after augmentation and channel normalization so masked regions are
    strictly zero in model input space and cannot leak across borders via crops.
    """

    def __init__(self, mode: str, border_width: int = 4):
        if mode not in ("border", "center"):
            raise ValueError(f"Unsupported mask mode: {mode}")
        self.mode = mode
        self.border_width = int(border_width)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        out = tensor.clone()
        b = self.border_width
        _, h, w = out.shape
        if self.mode == "border":
            # Keep outer 4-pixel ring; zero out interior 20x20.
            out[:, b : h - b, b : w - b] = 0.0
        else:
            # Keep interior 20x20; zero out outer 4-pixel ring.
            out[:, :b, :] = 0.0
            out[:, h - b :, :] = 0.0
            out[:, :, :b] = 0.0
            out[:, :, w - b :] = 0.0
        return out


def build_transforms(
    train: bool = False,
    mean: Sequence[float] = NORM_MEAN,
    std: Sequence[float] = NORM_STD,
    mask_mode: Optional[str] = None,
) -> transforms.Compose:
    """Build exact §2.3 preprocessing/augmentation pipeline."""
    ops = []
    if train:
        ops.extend(
            [
                transforms.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
            ]
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize(tuple(mean), tuple(std))])
    if mask_mode is not None:
        ops.append(SpatialMaskTransform(mask_mode, border_width=4))
    return transforms.Compose(ops)


class DermaDataset(Dataset):
    """DermaMNIST 28x28 RGB dataset wrapper."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        train: bool = False,
        mean: Sequence[float] = NORM_MEAN,
        std: Sequence[float] = NORM_STD,
        mask_mode: Optional[str] = None,
    ):
        if len(images) != len(labels):
            raise ValueError(f"Image/label length mismatch: {len(images)} vs {len(labels)}")
        self.images = images
        self.labels = labels
        self.train = bool(train)
        self.mask_mode = mask_mode
        self.tf = build_transforms(train=train, mean=mean, std=std, mask_mode=mask_mode)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.fromarray(self.images[idx])
        return self.tf(img), int(self.labels[idx])


def load_dermamnist(path: Optional[Path | str] = None) -> Dict[str, np.ndarray]:
    """Load and validate official DermaMNIST splits without re-splitting."""
    npz_path = Path(path) if path is not None else default_data_path()
    if not npz_path.is_file():
        raise FileNotFoundError(f"DermaMNIST dataset not found: {npz_path}")
    data = np.load(npz_path)
    out: Dict[str, np.ndarray] = {}
    for split, expected_n in EXPECTED_SPLITS.items():
        imgs = data[f"{split}_images"].astype(np.uint8)
        lbls = data[f"{split}_labels"].ravel().astype(np.int64)
        if imgs.shape != (expected_n, 28, 28, 3):
            raise ValueError(f"Unexpected {split}_images shape: {imgs.shape}")
        if lbls.shape != (expected_n,):
            raise ValueError(f"Unexpected {split}_labels shape: {lbls.shape}")
        if lbls.min() < 0 or lbls.max() >= len(CLASSES):
            raise ValueError(f"Unexpected label range in {split}: [{lbls.min()}, {lbls.max()}]")
        out[f"{split}_x"] = imgs
        out[f"{split}_y"] = lbls
    return out


def compute_train_channel_stats(train_images: np.ndarray) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Compute per-channel RGB mean and std on [0, 1] scale from training images only."""
    arr = train_images.astype(np.float64) / 255.0
    mean = tuple(float(arr[..., c].mean()) for c in range(3))
    std = tuple(float(arr[..., c].std()) for c in range(3))
    return mean, std


def nested_subset_indices(labels: np.ndarray, fraction: float, seed: int = 0) -> np.ndarray:
    """Create deterministic stratified nested subset indices for §4.8 data-size curves.

    For fixed (labels, seed), fractions f1 < f2 satisfy subset(f1) ⊂ subset(f2),
    and every class retains at least 1 sample while preserving class ratios.
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction >= 1.0:
        return np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = []
    for cls_idx in range(len(CLASSES)):
        cls_pos = np.where(labels == cls_idx)[0]
        perm = rng.permutation(cls_pos)
        k = max(1, int(round(len(cls_pos) * fraction)))
        chosen.append(perm[:k])
    idx = np.sort(np.concatenate(chosen))
    return idx.astype(np.int64)


class ExactWorkerDataLoader:
    """In-process DataLoader reproducing PyTorch's exact N-worker epoch RNG semantics.

    On Windows, PyTorch DataLoader(num_workers=4, persistent_workers=False) spawns
    4 new Python/CUDA processes every epoch (~17-33s/epoch spawn overhead plus
    OpenBLAS virtual-commit pressure), whereas persistent_workers=True skips PyTorch's
    per-epoch `_base_seed` re-seeding and perturbs single-seed reproduction by ~0.01-0.02.
    This loader follows the exact `_BaseDataLoaderIter` + `_worker_loop` seeding order
    in-process so Windows runs stay fast and bitwise-matched to native num_workers=4.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 128,
        num_workers: int = 4,
        drop_last: bool = True,
        pin_memory: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.drop_last = bool(drop_last)
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return math.ceil(n / self.batch_size)

    def __iter__(self):
        batch_sampler = BatchSampler(RandomSampler(self.dataset), self.batch_size, self.drop_last)
        sampler_iter = iter(batch_sampler)
        base_seed = torch.empty((), dtype=torch.int64).random_().item()
        batches = list(sampler_iter)

        main_torch = torch.get_rng_state()
        main_py = random.getstate()
        main_np = np.random.get_state()

        worker_states = []
        for worker_id in range(self.num_workers):
            seed = base_seed + worker_id
            torch.default_generator.manual_seed(seed)
            random.seed(seed)
            np.random.seed(_generate_state(base_seed, worker_id))
            worker_states.append((torch.get_rng_state(), random.getstate(), np.random.get_state()))

        torch.set_rng_state(main_torch)
        random.setstate(main_py)
        np.random.set_state(main_np)

        for batch_idx, indices in enumerate(batches):
            worker_id = batch_idx % self.num_workers
            mt, mp, mn = torch.get_rng_state(), random.getstate(), np.random.get_state()
            wt, wp, wn = worker_states[worker_id]
            torch.set_rng_state(wt)
            random.setstate(wp)
            np.random.set_state(wn)
            items = [self.dataset[i] for i in indices]
            worker_states[worker_id] = (torch.get_rng_state(), random.getstate(), np.random.get_state())
            torch.set_rng_state(mt)
            random.setstate(mp)
            np.random.set_state(mn)

            xs = torch.stack([it[0] for it in items], dim=0)
            ys = torch.tensor([it[1] for it in items], dtype=torch.long)
            yield xs, ys


def make_dataloaders(
    arrays: Dict[str, np.ndarray],
    batch_size: int = 128,
    eval_batch_size: int = 256,
    num_workers: int = 4,
    pin_memory: bool = True,
    mean: Sequence[float] = NORM_MEAN,
    std: Sequence[float] = NORM_STD,
    mask_mode: Optional[str] = None,
    train_indices: Optional[np.ndarray] = None,
) -> Tuple[Any, DataLoader, DataLoader]:
    """Create train, val, and test DataLoaders aligned with §2.3 protocol."""
    tr_x, tr_y = arrays["train_x"], arrays["train_y"]
    if train_indices is not None:
        tr_x = tr_x[train_indices]
        tr_y = tr_y[train_indices]

    train_ds = DermaDataset(tr_x, tr_y, train=True, mean=mean, std=std, mask_mode=mask_mode)
    val_ds = DermaDataset(
        arrays["val_x"], arrays["val_y"], train=False, mean=mean, std=std, mask_mode=mask_mode
    )
    test_ds = DermaDataset(
        arrays["test_x"], arrays["test_y"], train=False, mean=mean, std=std, mask_mode=mask_mode
    )

    drop_last = len(train_ds) >= batch_size
    if os.name == "nt" and num_workers > 0:
        train_loader: Any = ExactWorkerDataLoader(
            train_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=drop_last,
            pin_memory=pin_memory,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=drop_last,
            pin_memory=pin_memory,
        )
    # Val/test have no random augmentation or shuffling; num_workers=0 avoids
    # Windows spawn overhead while matching _BaseDataLoaderIter RNG draw count.
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def make_split_loader(
    arrays: Dict[str, np.ndarray],
    split: str,
    batch_size: int = 256,
    num_workers: int = 0,
    pin_memory: bool = False,
    mean: Sequence[float] = NORM_MEAN,
    std: Sequence[float] = NORM_STD,
    mask_mode: Optional[str] = None,
) -> DataLoader:
    """Create a deterministic evaluation DataLoader for a single split."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unsupported split: {split}")
    ds = DermaDataset(
        arrays[f"{split}_x"],
        arrays[f"{split}_y"],
        train=False,
        mean=mean,
        std=std,
        mask_mode=mask_mode,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
