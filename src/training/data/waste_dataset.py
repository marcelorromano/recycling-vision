# training/data/waste_dataset.py
"""
Waste Dataset for YOLO-format datasets (images/ + labels/*.txt).

Supports datasets laid out like:
    <root>/train/images/*.jpg
    <root>/train/labels/*.txt       (cls xc yc w h, normalized)
    <root>/valid/images/*.jpg
    <root>/valid/labels/*.txt

Applies letterboxing and optional augmentation, returning the same tensor
format expected by the training pipeline (yolo_collate_fn).
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from ultralytics.utils import LOGGER


class WasteDataset(Dataset):
    """
    PyTorch Dataset for YOLO-format waste detection datasets.

    Args:
        images_dir: Directory containing the images
        labels_dir: Directory containing the YOLO .txt labels
        image_names: List of image file names (with extension) for this split
        img_size: Target size (height, width) for letterboxing
        augment: Whether to apply data augmentation (horizontal flip)
        class_names: Optional list of class names (index == class id)
    """

    def __init__(
        self,
        images_dir: Union[str, Path],
        labels_dir: Union[str, Path],
        image_names: List[str],
        img_size: Tuple[int, int] = (640, 640),
        augment: bool = False,
        class_names: Optional[List[str]] = None,
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_names = list(image_names)
        self.img_size = img_size  # (height, width)
        self.augment = augment
        self.class_names = list(class_names) if class_names else []
        self.num_classes = len(self.class_names) if class_names else 1

        LOGGER.info(
            f"WasteDataset: {len(self.image_names)} images from {self.images_dir}"
        )

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load image + YOLO labels, apply letterbox, return tensors."""
        name = self.image_names[idx]
        img = self._load_image(name)
        targets = self._load_labels(name)

        if self.augment:
            img, targets = self._augment(img, targets)

        img, targets = self._letterbox(img, targets, self.img_size)

        # Normalize pixels to [0, 1]
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()
        targets_tensor = torch.from_numpy(targets).float()
        return img_tensor, targets_tensor

    # ------------------------------------------------------------------ #
    # Loading helpers
    # ------------------------------------------------------------------ #
    def _load_image(self, name: str) -> np.ndarray:
        """Load an image as RGB uint8 [0, 255]."""
        img_path = self.images_dir / name
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _load_labels(self, name: str) -> np.ndarray:
        """Read a YOLO .txt label file: lines of `cls xc yc w h` (normalized)."""
        label_path = self.labels_dir / (Path(name).stem + ".txt")
        if not label_path.exists():
            return np.zeros((0, 5), dtype=np.float32)

        rows = []
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) >= 5:
                try:
                    cls = float(parts[0])
                    xc, yc, w, h = (float(p) for p in parts[1:5])
                except ValueError:
                    continue
                rows.append([cls, xc, yc, w, h])

        if not rows:
            return np.zeros((0, 5), dtype=np.float32)
        return np.array(rows, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Geometry / augmentation helpers (reused from TacoDataset)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _coco_to_yolo(
        bbox: List[float], img_width: int, img_height: int
    ) -> List[float]:
        """Convert [x, y, width, height] (pixels) to [xc, yc, w, h] (normalized)."""
        x, y, width, height = bbox
        x_center = (x + width / 2.0) / img_width
        y_center = (y + height / 2.0) / img_height
        width = width / img_width
        height = height / img_height

        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))

        return [x_center, y_center, width, height]

    def _letterbox(
        self,
        img: np.ndarray,
        targets: np.ndarray,
        target_size: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resize with gray padding while adjusting bounding boxes."""
        target_h, target_w = target_size
        h, w = img.shape[:2]

        scale = min(target_h / h, target_w / w)
        new_h = max(1, int(h * scale))
        new_w = max(1, int(w * scale))

        img_resized = cv2.resize(
            img, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )
        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)

        pad_y = (target_h - new_h) // 2
        pad_x = (target_w - new_w) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = img_resized

        if len(targets) > 0:
            adjusted_targets = []
            for target in targets:
                class_id = int(target[0])
                x_center, y_center, width, height = target[1:5]

                # Denormalize to original pixels
                x_center_abs = x_center * w
                y_center_abs = y_center * h
                width_abs = width * w
                height_abs = height * h

                x1 = x_center_abs - width_abs / 2
                y1 = y_center_abs - height_abs / 2
                x2 = x_center_abs + width_abs / 2
                y2 = y_center_abs + height_abs / 2

                # Scale + pad
                x1 = x1 * scale + pad_x
                y1 = y1 * scale + pad_y
                x2 = x2 * scale + pad_x
                y2 = y2 * scale + pad_y

                x1_clipped = max(0, x1)
                y1_clipped = max(0, y1)
                x2_clipped = min(target_w, x2)
                y2_clipped = min(target_h, y2)

                new_width = x2_clipped - x1_clipped
                new_height = y2_clipped - y1_clipped

                if new_width > 0 and new_height > 0:
                    yolo_bbox = self._coco_to_yolo(
                        [x1_clipped, y1_clipped, new_width, new_height],
                        target_w,
                        target_h,
                    )
                    adjusted_targets.append(
                        [
                            float(class_id),
                            yolo_bbox[0],
                            yolo_bbox[1],
                            yolo_bbox[2],
                            yolo_bbox[3],
                        ]
                    )

            if len(adjusted_targets) > 0:
                targets = np.array(adjusted_targets, dtype=np.float32)
            else:
                targets = np.zeros((0, 5), dtype=np.float32)

        return canvas, targets

    def _augment(
        self, img: np.ndarray, targets: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Horizontal flip with 50% probability (before letterbox)."""
        if np.random.random() > 0.5:
            img = np.fliplr(img).copy()
            if len(targets) > 0:
                targets[:, 1] = 1.0 - targets[:, 1]
        return img, targets

    def get_class_names(self) -> List[str]:
        """Return the class names (index == class id)."""
        return list(self.class_names)
