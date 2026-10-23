# training/module/module.py
"""
Base PyTorch Lightning Module for Object Detection.

This module provides a reusable training component that works with
any detector model that implements the required interface:
- forward()
- compute_loss()
- extract_predictions()
- export_onnx()
- save()
"""

import math
from typing import Any, Dict, List, Tuple

import pytorch_lightning as pl
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision


class DetectorModule(pl.LightningModule):
    """
    Reusable LightningModule for object detection training.
    
    This module handles the training loop, validation, logging, and
    optimization for any detector model that provides the required methods.
    
    Args:
        model: Any detector model implementing forward, compute_loss,
               extract_predictions, export_onnx, and save
        num_classes: Number of classes for the detection head
        img_size: Input image size (assumed square)
        learning_rate: Initial learning rate for the optimizer
        weight_decay: Weight decay for the optimizer
        scheduler_patience: Patience for ReduceLROnPlateau scheduler
    """
    
    def __init__(
        self,
        model: Any,
        num_classes: int = 4,
        img_size: int = 640,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0005,
        scheduler_patience: int = 10,
        warmup_epochs: int = 0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        
        # Configure the model for the target number of classes and image size.
        # set_num_classes actually rebuilds the detection head (80 -> num_classes).
        if hasattr(model, "set_num_classes"):
            model.set_num_classes(num_classes)
        else:
            model.num_classes = num_classes
        model.img_size = img_size
        
        self.model = model
        
        # Caches for validation and test predictions/targets
        self._val_preds = []
        self._val_targets = []
        self._test_preds = []
        self._test_targets = []
        
        # Metrics
        self.val_map = MeanAveragePrecision(
            iou_type="bbox",
            class_metrics=True,
        )
        self.test_map = MeanAveragePrecision(
            iou_type="bbox",
            class_metrics=True,
        )
    
    def forward(self, x: torch.Tensor) -> Any:
        """
        Forward pass through the detector model.
        
        Args:
            x: Input image tensor (B, C, H, W)
            
        Returns:
            Model outputs (format depends on the specific detector)
        """
        return self.model(x)
    
    def training_step(
        self, 
        batch: Tuple[torch.Tensor, torch.Tensor], 
        batch_idx: int
    ) -> torch.Tensor:
        """
        Single training step.
        
        Args:
            batch: (images, targets) where targets are in YOLO format
            batch_idx: Batch index
            
        Returns:
            Loss tensor
        """
        images, targets = batch
        
        # Compute loss using model-specific method
        loss, loss_components = self.model.compute_loss(images, targets)
        
        # Log metrics
        self.log(
            "train_loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        
        # Log per-component losses (box, cls, dfl) for diagnostics
        for name, comp in zip(
            ["train_box_loss", "train_cls_loss", "train_dfl_loss"],
            loss_components,
        ):
            self.log(name, comp, on_step=False, on_epoch=True, sync_dist=True)
        
        # Log learning rate
        if self.trainer is not None:
            current_lr = self.trainer.optimizers[0].param_groups[0]["lr"]
            self.log(
                "learning_rate",
                current_lr,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )
        
        return loss
    
    def validation_step(
        self, 
        batch: Tuple[torch.Tensor, torch.Tensor], 
        batch_idx: int
    ) -> torch.Tensor:
        """
        Single validation step.
        
        Args:
            batch: (images, targets) where targets are in YOLO format
            batch_idx: Batch index
            
        Returns:
            Loss tensor
        """
        images, targets = batch
        
        # Compute loss
        loss, loss_components = self.model.compute_loss(images, targets)
        
        # Log per-component losses (box, cls, dfl) for diagnostics
        for name, comp in zip(
            ["val_box_loss", "val_cls_loss", "val_dfl_loss"],
            loss_components,
        ):
            self.log(name, comp, on_step=False, on_epoch=True, sync_dist=True)
        
        # Forward pass for prediction extraction (inference mode, no gradient)
        outputs = self(images)
        
        # Extract predictions for metric computation
        preds = self.model.extract_predictions(outputs, num_images=images.shape[0])
        
        # Store for epoch-end metric computation
        self._val_preds.append(preds)
        self._val_targets.append(targets)
        
        # Log validation loss
        self.log(
            "val_loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        
        return loss
    
    def test_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor],
        batch_idx: int
    ) -> torch.Tensor:
        """
        Single test step.
        
        Args:
            batch: (images, targets) where targets is a collated YOLO dict
            batch_idx: Batch index
            
        Returns:
            Loss tensor
        """
        images, targets = batch

        # Compute loss
        loss, _ = self.model.compute_loss(images, targets)

        # Forward pass for prediction extraction
        outputs = self(images)

        # Extract predictions for metric computation
        preds = self.model.extract_predictions(outputs, num_images=images.shape[0])

        # Store for epoch-end metric computation
        self._test_preds.append(preds)
        self._test_targets.append(targets)

        # Log test loss
        self.log(
            "test_loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        return loss

    def on_test_epoch_end(self) -> None:
        """
        Compute and log metrics at the end of the test epoch.
        """
        # Mirrors on_validation_epoch_end, but uses the test caches and logs
        # under the "test_" prefix instead of "val_".
        if not self._test_preds:
            return

        preds = self._format_predictions(self._test_preds)
        targets = self._format_targets(self._test_targets)

        self.test_map.update(preds, targets)
        metrics = self.test_map.compute()

        self.log("test_map", metrics["map"], prog_bar=True, sync_dist=True)

        if "map_per_class" in metrics:
            per_class = metrics["map_per_class"]
            valid = per_class[torch.isfinite(per_class) & (per_class > 0)]
            map_per_class = valid.mean() if valid.numel() > 0 else torch.tensor(
                0.0, device=per_class.device
            )
            self.log("test_map_per_class", map_per_class, sync_dist=True)

        self.test_map.reset()
        self._test_preds = []
        self._test_targets = []

    def on_validation_epoch_end(self) -> None:
        """
        Compute and log metrics at the end of validation epoch.
        """
        if not self._val_preds:
            return
        
        # Format predictions and targets for torchmetrics
        preds = self._format_predictions(self._val_preds)
        targets = self._format_targets(self._val_targets)
        
        # Compute mAP
        self.val_map.update(preds, targets)
        metrics = self.val_map.compute()
        
        # Log mAP
        self.log("val_map", metrics["map"], prog_bar=True, sync_dist=True)
        
        # Log per-class mAP (average across classes)
        if "map_per_class" in metrics:
            # Average per-class mAP across all classes, ignoring NaN/zero classes
            per_class = metrics["map_per_class"]
            valid = per_class[torch.isfinite(per_class) & (per_class > 0)]
            map_per_class = valid.mean() if valid.numel() > 0 else torch.tensor(
                0.0, device=per_class.device
            )
            self.log("val_map_per_class", map_per_class, sync_dist=True)
        
        # Reset metrics for next epoch
        self.val_map.reset()
        
        # Clear cache
        self._val_preds = []
        self._val_targets = []
    
    def _format_predictions(self, preds_list: List[List[torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
        """
        Format predictions for torchmetrics.
        
        Args:
            preds_list: List of predictions from each batch
            
        Returns:
            List of dictionaries with 'boxes' and 'scores' and 'labels'
        """
        formatted = []
        
        for batch_preds in preds_list:
            for pred in batch_preds:
                if len(pred) == 0:
                    formatted.append({
                        "boxes": torch.empty((0, 4), device=self.device),
                        "scores": torch.empty(0, device=self.device),
                        "labels": torch.empty(0, dtype=torch.long, device=self.device),
                    })
                else:
                    # pred: [x1, y1, x2, y2, conf, class_id]
                    boxes = pred[:, :4]
                    scores = pred[:, 4]
                    labels = pred[:, 5].long()
                    
                    formatted.append({
                        "boxes": boxes,
                        "scores": scores,
                        "labels": labels,
                    })
        
        return formatted
    
    def _format_targets(self, targets_list: List[Dict[str, torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
        """
        Format targets for torchmetrics.

        Targets are collated YOLO dicts with keys batch_idx, cls, bboxes (xywh).
        Splits them back into per-image dictionaries expected by torchmetrics.

        Args:
            targets_list: List of target dicts from yolo_collate_fn

        Returns:
            List of dictionaries with 'boxes' and 'labels'
        """
        formatted = []

        for batch in targets_list:
            if batch is None:
                continue

            batch_idx = batch.get("batch_idx")
            cls = batch.get("cls")
            bboxes = batch.get("bboxes")

            if batch_idx is None or len(batch_idx) == 0:
                continue

            batch_size = int(batch_idx.max().item()) + 1

            for i in range(batch_size):
                mask = batch_idx == i
                img_cls = cls[mask]
                img_bboxes = bboxes[mask]

                if len(img_bboxes) == 0:
                    formatted.append({
                        "boxes": torch.empty((0, 4), device=self.device),
                        "labels": torch.empty(0, dtype=torch.long, device=self.device),
                    })
                else:
                    # bboxes are xywh normalized -> convert to xyxy
                    x_center = img_bboxes[:, 0]
                    y_center = img_bboxes[:, 1]
                    width = img_bboxes[:, 2]
                    height = img_bboxes[:, 3]

                    x1 = x_center - width / 2
                    y1 = y_center - height / 2
                    x2 = x_center + width / 2
                    y2 = y_center + height / 2

                    boxes = torch.stack([x1, y1, x2, y2], dim=1)
                    labels = img_cls.long()

                    formatted.append({
                        "boxes": boxes,
                        "labels": labels,
                    })

        return formatted
    
    def configure_optimizers(self) -> Dict[str, Any]:
        """
        Configure optimizer and learning rate scheduler.
        
        Returns:
            Dictionary with optimizer and scheduler configurations
        """
        # Optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )

        # Warmup + cosine schedule (mirrors Ultralytics defaults: lr0, warmup, lrf).
        # ReduceLROnPlateau was cutting the LR too early on a plateauing val_loss,
        # which froze the freshly initialized classification head.
        warmup_epochs = int(getattr(self.hparams, "warmup_epochs", 0))
        trainer = getattr(self, "_trainer", None)
        total_epochs = trainer.max_epochs if trainer is not None else 100

        if warmup_epochs > 0:
            def _lr_lambda(epoch: int) -> float:
                if epoch < warmup_epochs:
                    # linear warmup: 10% -> 100% of base lr
                    return 0.1 + 0.9 * (epoch / max(1, warmup_epochs))
                t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
                # cosine decay down to 1% of base lr (like ultralytics lrf=0.01)
                return 0.01 + 0.99 * (1 + math.cos(math.pi * min(1.0, t))) / 2

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=self.hparams.scheduler_patience,
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }
    
    def export_onnx(self, path: str = "model.onnx") -> None:
        """
        Export the model to ONNX format.
        
        Args:
            path: Output path for the ONNX model
        """
        self.model.export_onnx(path)
    
    def save_model(self, path: str) -> None:
        """
        Save the underlying model to a file.
        
        Args:
            path: Output path for the model file
        """
        self.model.save(path)