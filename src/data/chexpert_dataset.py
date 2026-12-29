"""CheXpert multi-label chest X-ray dataset loader.

Patient-separated training and internal validation, with the official
expert cohort reserved for final evaluation.

Label schema note
-----------------
danjacobellis/chexpert stores pathology columns as ClassLabel integers:

    0 = unlabeled, 1 = uncertain, 2 = absent (negative), 3 = present (positive)

Set ``dataset.hf_4class_encoding: true`` in src/configs/chexpert.yaml to interpret
labels this way. For CSV-style encodings, values are expected as
-1.0 (uncertain), 0.0 (absent), 1.0 (present); set the flag to false.
"""

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
from datasets import load_dataset
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from src import config as settings
from .patient_split import partition

# 5 CheXpert competition labels used by the base paper's benchmark.
LABEL_NAMES: list[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
]

# danjacobellis/chexpert 4-class integer encoding.
_HF_UNLABELED: float = 0.0
_HF_UNCERTAIN: float = 1.0
_HF_ABSENT: float = 2.0
_HF_PRESENT: float = 3.0


class CheXpertDataset(Dataset):
    """PyTorch Dataset wrapper for HuggingFace CheXpert splits."""

    def __init__(
        self,
        hf_dataset: Any,
        transforms: Any | None = None,
        label_names: Sequence[str] | None = None,
        uncertainty_policy: str = "u_zeros",
        hf_4class_encoding: bool = True,
    ) -> None:
        """Wraps a HuggingFace CheXpert split into a PyTorch Dataset.

        Args:
            hf_dataset: HuggingFace Dataset split.
            transforms: Optional torchvision or callable transform pipeline.
            label_names: Ordered sequence of target pathology label names.
            uncertainty_policy: Policy for remapping uncertain annotations.
                Must be 'u_zeros' (maps to 0.0) or 'u_ones' (maps to 1.0).
            hf_4class_encoding: Whether labels use the 4-class integer encoding
                (0=unlabeled, 1=uncertain, 2=absent, 3=present).
        """
        if uncertainty_policy not in ("u_zeros", "u_ones"):
            raise ValueError(
                f"uncertainty_policy must be 'u_zeros' or 'u_ones', got {uncertainty_policy!r}"
            )
        self.hf_dataset: Any = hf_dataset
        self.transforms: Any | None = transforms
        self.label_names: list[str] = list(label_names) if label_names is not None else LABEL_NAMES
        self.uncertainty_policy: str = uncertainty_policy
        self.hf_4class_encoding: bool = hf_4class_encoding

    def __len__(self) -> int:
        """Returns the total number of samples in the dataset split."""
        return len(self.hf_dataset)

    def _remap_label(self, val: float | int | None) -> float:
        """Remaps a raw CheXpert annotation to a binary {0.0, 1.0} label.

        Handles both the HuggingFace 4-class integer encoding
        (0=unlabeled, 1=uncertain, 2=absent, 3=present) and the CSV encoding
        (-1.0=uncertain, 0.0=absent, 1.0=present). Uncertain values are resolved
        according to the configured uncertainty policy.

        Args:
            val: Raw annotation value from the dataset record.

        Returns:
            Remapped binary label as a float (0.0 or 1.0).
        """
        if val is None:
            return 0.0
        val_float: float = float(val)
        if math.isnan(val_float):
            return 0.0

        if self.hf_4class_encoding:
            if val_float == _HF_PRESENT:
                return 1.0
            if val_float == _HF_UNCERTAIN:
                return 0.0 if self.uncertainty_policy == "u_zeros" else 1.0
            # unlabeled (0) and absent (2) both map to negative
            return 0.0

        if val_float == -1.0:
            return 0.0 if self.uncertainty_policy == "u_zeros" else 1.0
        return val_float

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Retrieves and transforms an image and its label vector.

        Args:
            idx: Integer index of the sample to retrieve.

        Returns:
            Dictionary with 'pixel_values' tensor and 'labels' float tensor.
        """
        item: dict[str, Any] = self.hf_dataset[idx]
        image_data: Any = item.get("image", item.get("img"))
        if not isinstance(image_data, Image.Image):
            image_obj: Image.Image = Image.fromarray(image_data)
        else:
            image_obj = image_data
        image_rgb: Image.Image = image_obj.convert("RGB")

        pixel_values: torch.Tensor = (
            self.transforms(image_rgb) if self.transforms is not None else image_rgb
        )

        labels: torch.Tensor = torch.tensor(
            [self._remap_label(item.get(name, 0.0)) for name in self.label_names],
            dtype=torch.float32,
        )

        return {"pixel_values": pixel_values, "labels": labels}


def _filter_frontal(split: Any) -> Any:
    """Filters a split to frontal views if a view column is present.

    Args:
        split: HuggingFace Dataset split.

    Returns:
        Filtered split. An unknown schema raises an error.
    """
    if "Frontal/Lateral" in split.column_names:
        # danjacobellis/chexpert: ClassLabel 0 = Frontal, 1 = Lateral.
        return split.filter(lambda v: v in (0, "Frontal", "0Frontal"), input_columns=["Frontal/Lateral"])
    if "view" in split.column_names:
        return split.filter(lambda v: v == "Frontal", input_columns=["view"])
    raise ValueError("Cannot identify frontal images")


def build_chexpert_dataloaders(
    config: dict[str, Any],
    train_transforms: Any,
    val_transforms: Any,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Loads CheXpert and builds train/val/test DataLoaders.

    Returns training, internal validation and expert evaluation loaders.
    All three partitions are patient-disjoint.
    """
    dataset_cfg: dict[str, Any] = config.get("dataset", {})
    subset_cfg: dict[str, Any] = config.get("subset", {})
    training_cfg: dict[str, Any] = config.get("training", {})

    repo_name: str = dataset_cfg.get("hf_repo", "danjacobellis/chexpert")
    uncertainty_policy: str = dataset_cfg.get("uncertainty_policy", settings.UNCERTAINTY_POLICY)
    hf_4class: bool = bool(dataset_cfg.get("hf_4class_encoding", True))
    label_names: list[str] = list(dataset_cfg.get("label_names", LABEL_NAMES))
    frontal_only: bool = bool(dataset_cfg.get("frontal_only", True))

    train_subset_size: int | None = subset_cfg.get("train_size", settings.CHEXPERT_BUDGET)
    fraction = float(subset_cfg.get("validation_fraction", settings.VALIDATION_FRACTION))
    seed: int = int(subset_cfg.get("seed", settings.SPLIT_SEED))

    batch_size: int = int(training_cfg.get("batch_size", settings.BATCH_SIZE))
    num_workers: int = int(training_cfg.get("num_workers", settings.WORKERS))
    pin_memory: bool = bool(training_cfg.get("pin_memory", True))

    dataset_dict: Any = load_dataset(repo_name, revision=dataset_cfg.get("revision"))
    train_split: Any = dataset_dict["train"]
    val_split: Any = dataset_dict.get("validation") or dataset_dict.get("val")

    if frontal_only:
        train_split = _filter_frontal(train_split)
        val_split = _filter_frontal(val_split)

    train_idx, val_idx, audit = partition(
        list(train_split["Path"]), list(val_split["Path"]), train_subset_size, fraction, seed
    )
    test_split = val_split
    val_split = train_split.select(val_idx)
    train_split = train_split.select(train_idx)

    train_dataset: CheXpertDataset = CheXpertDataset(
        hf_dataset=train_split,
        transforms=train_transforms,
        label_names=label_names,
        uncertainty_policy=uncertainty_policy,
        hf_4class_encoding=hf_4class,
    )
    val_dataset: CheXpertDataset = CheXpertDataset(
        hf_dataset=val_split,
        transforms=val_transforms,
        label_names=label_names,
        uncertainty_policy=uncertainty_policy,
        hf_4class_encoding=hf_4class,
    )
    test_dataset: CheXpertDataset = CheXpertDataset(
        hf_dataset=test_split,
        transforms=val_transforms,
        label_names=label_names,
        uncertainty_policy=uncertainty_policy,
        hf_4class_encoding=hf_4class,
    )

    for ds in (train_dataset, val_dataset, test_dataset):
        ds.audit = audit

    train_loader: DataLoader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader: DataLoader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader: DataLoader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader
