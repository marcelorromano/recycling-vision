# training/data/waste_datamodule.py
"""
WasteDataModule for YOLO-format waste detection datasets.

Expects the standard Ultralytics layout:
    <data_dir>/train/images/*.jpg  + labels/*.txt
    <data_dir>/valid/images/*.jpg  + labels/*.txt

The `valid` split is divided in half (fixed seed) into `val` and `test` so the
split ids are reproducible across runs.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader
from ultralytics.utils import LOGGER

from training.data.waste_dataset import WasteDataset


# --------------------------------------------------------------------------- #
# Collate function (shared contract with the training pipeline)
# --------------------------------------------------------------------------- #
def yolo_collate_fn(batch):
    """
    Collate (image, targets) into (images, dict{batch_idx, cls, bboxes}).

    Args:
        batch: List of (img (C,H,W), targets (N,5) [cls, xc, yc, w, h])

    Returns:
        (images (B,C,H,W), dict with batch_idx, cls, bboxes)
    """
    images = []
    batch_idx_list = []
    cls_list = []
    bboxes_list = []

    for i, (img, targets) in enumerate(batch):
        images.append(img.unsqueeze(0))
        if len(targets) > 0:
            batch_idx_list.append(torch.full((targets.shape[0],), i, dtype=torch.float32))
            cls_list.append(targets[:, 0].to(torch.float32))
            bboxes_list.append(targets[:, 1:5])

    images_tensor = torch.cat(images, dim=0)

    if len(batch_idx_list) > 0:
        batch_idx = torch.cat(batch_idx_list, dim=0)
        cls = torch.cat(cls_list, dim=0)
        bboxes = torch.cat(bboxes_list, dim=0)
    else:
        batch_idx = torch.empty((0,), dtype=torch.float32)
        cls = torch.empty((0,), dtype=torch.float32)
        bboxes = torch.empty((0, 4), dtype=torch.float32)

    return images_tensor, {"batch_idx": batch_idx, "cls": cls, "bboxes": bboxes}


class WasteDataModule(pl.LightningDataModule):
    """
    LightningDataModule for YOLO-format waste detection datasets.

    Args:
        data_dir: Root directory containing `train/` and `valid/` splits
        img_size: Target image size as (height, width)
        batch_size: Samples per batch
        num_workers: Parallel workers for data loading
        augment: Apply augmentation to training data
        seed: Seed for the deterministic val/test split
        class_names: List of class names (index == class id)
        pin_memory: Pin memory for GPU transfer
        persistent_workers: Keep workers alive between epochs
    """

    def __init__(
        self,
        data_dir: str = "data/waste_detection_dataset",
        img_size: Tuple[int, int] = (640, 640),
        batch_size: int = 16,
        num_workers: int = 4,
        augment: bool = True,
        seed: int = 42,
        class_names: Optional[List[str]] = None,
        pin_memory: bool = True,
        persistent_workers: bool = False,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.augment = augment
        self.seed = seed
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.class_names = list(class_names) if class_names else []

        # Datasets (initialized in setup())
        self.train_dataset: Optional[WasteDataset] = None
        self.val_dataset: Optional[WasteDataset] = None
        self.test_dataset: Optional[WasteDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        """Build train/val/test datasets with a fixed (seeded) val/test split."""
        train_imgs = self.data_dir / "train" / "images"
        train_lbls = self.data_dir / "train" / "labels"
        valid_imgs = self.data_dir / "valid" / "images"
        valid_lbls = self.data_dir / "valid" / "labels"

        image_exts = {".jpg", ".jpeg", ".png"}

        def _image_names(directory: Path) -> List[str]:
            return sorted(
                p.name
                for p in directory.iterdir()
                if p.is_file() and p.suffix.lower() in image_exts
            )

        train_names = _image_names(train_imgs)
        valid_names = _image_names(valid_imgs)

        # Deterministic split of valid -> val / test (half each)
        generator = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(len(valid_names), generator=generator).tolist()
        half = len(valid_names) // 2
        val_names = [valid_names[i] for i in perm[:half]]
        test_names = [valid_names[i] for i in perm[half:]]

        self.train_dataset = WasteDataset(
            train_imgs,
            train_lbls,
            train_names,
            img_size=self.img_size,
            augment=self.augment,
            class_names=self.class_names,
        )
        self.val_dataset = WasteDataset(
            valid_imgs,
            valid_lbls,
            val_names,
            img_size=self.img_size,
            augment=False,
            class_names=self.class_names,
        )
        self.test_dataset = WasteDataset(
            valid_imgs,
            valid_lbls,
            test_names,
            img_size=self.img_size,
            augment=False,
            class_names=self.class_names,
        )

        LOGGER.info("=" * 50)
        LOGGER.info("WasteDataModule setup complete")
        LOGGER.info(
            f"Train: {len(self.train_dataset)} | Val: {len(self.val_dataset)} | "
            f"Test: {len(self.test_dataset)}"
        )
        LOGGER.info(f"Classes: {self.class_names}")
        LOGGER.info("=" * 50)

    def _build_loader(self, dataset: WasteDataset, shuffle: bool) -> DataLoader:
        """Create a DataLoader with the shared collate function."""
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=yolo_collate_fn,
            persistent_workers=(
                self.persistent_workers if self.num_workers > 0 else False
            ),
        )

    def train_dataloader(self) -> DataLoader:
        return self._build_loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._build_loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._build_loader(self.test_dataset, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        """Prediction uses the test split."""
        return self.test_dataloader()
