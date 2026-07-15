from __future__ import annotations

import pickle
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .utils import ensure_dir, worker_count

CIFAR10_URLS = (
    "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz",
)
CIFAR10_ARCHIVE = "cifar-10-python.tar.gz"
CIFAR10_FOLDER = "cifar-10-batches-py"
CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


@dataclass(frozen=True)
class DataConfig:
    data_dir: Path = Path("data")
    batch_size: int = 128
    val_size: int = 5_000
    num_workers: int = worker_count()
    seed: int = 42
    limit_train: int | None = None
    limit_val: int | None = None
    limit_test: int | None = None


class CIFAR10Dataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, images: np.ndarray, labels: list[int], split: Literal["train", "val", "test"]) -> None:
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.split = split
        self.mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
        self.std = torch.tensor(CIFAR10_STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = self.images[index]
        if self.split in {"train", "val"} and self.split == "train":
            image = self._augment(image)
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().div(255.0)
        tensor = (tensor - self.mean) / self.std
        return tensor, int(self.labels[index])

    @staticmethod
    def _augment(image: np.ndarray) -> np.ndarray:
        padded = np.pad(image, ((4, 4), (4, 4), (0, 0)), mode="reflect")
        top = np.random.randint(0, 9)
        left = np.random.randint(0, 9)
        cropped = padded[top : top + 32, left : left + 32, :]
        if np.random.rand() < 0.5:
            cropped = np.fliplr(cropped)
        return cropped


def download_and_extract_cifar10(data_dir: str | Path) -> Path:
    data_dir = ensure_dir(data_dir)
    extracted_dir = data_dir / CIFAR10_FOLDER
    if extracted_dir.exists():
        return extracted_dir

    archive_path = data_dir / CIFAR10_ARCHIVE
    if archive_path.exists() and not _is_valid_tarball(archive_path):
        archive_path.unlink()
    if not archive_path.exists():
        _download_from_mirrors(archive_path)

    print(f"Extracting {archive_path} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=data_dir)
    return extracted_dir


def _is_valid_tarball(path: Path) -> bool:
    try:
        with tarfile.open(path, "r:gz") as tar:
            return any(member.name.startswith(CIFAR10_FOLDER) for member in tar.getmembers())
    except (tarfile.TarError, OSError, EOFError):
        return False


def _download_from_mirrors(archive_path: Path) -> None:
    temp_path = archive_path.with_suffix(".tmp")
    if temp_path.exists():
        temp_path.unlink()
    last_error: Exception | None = None
    for url in CIFAR10_URLS:
        try:
            print(f"Downloading CIFAR-10 from {url} ...", flush=True)
            urllib.request.urlretrieve(url, temp_path)
            if not _is_valid_tarball(temp_path):
                raise RuntimeError(f"Downloaded file from {url} is not a valid CIFAR-10 archive.")
            temp_path.replace(archive_path)
            return
        except Exception as error:  # noqa: BLE001 - mirror fallback should catch network/archive failures.
            last_error = error
            if temp_path.exists():
                temp_path.unlink()
            print(f"Download failed from {url}: {error}", flush=True)
    raise RuntimeError("Could not download CIFAR-10 from any configured mirror.") from last_error


def _load_batch(path: Path) -> tuple[np.ndarray, list[int]]:
    with path.open("rb") as handle:
        batch = pickle.load(handle, encoding="latin1")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = batch["labels"]
    return images, labels


def load_cifar10_arrays(data_dir: str | Path) -> tuple[np.ndarray, list[int], np.ndarray, list[int]]:
    root = download_and_extract_cifar10(data_dir)
    train_images: list[np.ndarray] = []
    train_labels: list[int] = []
    for batch_id in range(1, 6):
        images, labels = _load_batch(root / f"data_batch_{batch_id}")
        train_images.append(images)
        train_labels.extend(labels)
    test_images, test_labels = _load_batch(root / "test_batch")
    return np.concatenate(train_images, axis=0), train_labels, test_images, test_labels


def _limited_subset(dataset: Dataset[tuple[torch.Tensor, int]], limit: int | None) -> Dataset[tuple[torch.Tensor, int]]:
    if limit is None or limit >= len(dataset):
        return dataset
    return Subset(dataset, range(limit))


def build_dataloaders(config: DataConfig) -> dict[str, DataLoader[tuple[torch.Tensor, int]]]:
    train_images, train_labels, test_images, test_labels = load_cifar10_arrays(config.data_dir)
    rng = np.random.default_rng(config.seed)
    indices = rng.permutation(len(train_labels))
    val_size = min(config.val_size, len(indices) - 1)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset = CIFAR10Dataset(train_images[train_indices], [train_labels[i] for i in train_indices], "train")
    val_dataset = CIFAR10Dataset(train_images[val_indices], [train_labels[i] for i in val_indices], "val")
    test_dataset = CIFAR10Dataset(test_images, test_labels, "test")

    train_dataset = _limited_subset(train_dataset, config.limit_train)
    val_dataset = _limited_subset(val_dataset, config.limit_val)
    test_dataset = _limited_subset(test_dataset, config.limit_test)

    return {
        "train": DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
