# training/module/models/yolov8.py
"""
YOLOv8 Model Adapter for Waste Detection.

This module wraps the Ultralytics YOLOv8 internal DetectionModel to provide a
consistent interface for the DetectorModule. It avoids using the high-level YOLO
class which has its own training loop that conflicts with PyTorch Lightning.
"""

import os
import shutil
import types
from typing import Any, List, Optional

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.utils.loss import v8DetectionLoss


def _ensure_args_namespace(model) -> None:
    """
    Ensure model.args is an object with attributes (Namespace-like).

    v8DetectionLoss expects model.args.hyp.box / .cls / .dfl as attributes,
    but `load_checkpoint` may leave it as a dict or None.

    Args:
        model: The DetectionModel instance
    """
    args = getattr(model, "args", None)
    if args is None or isinstance(args, dict):
        model.args = types.SimpleNamespace(
            box=7.5,  # default YOLOv8 box loss gain
            cls=0.5,  # default YOLOv8 cls loss gain
            dfl=1.5,  # default YOLOv8 dfl loss gain
        )


class YOLOv8Model(torch.nn.Module):
    """
    YOLOv8 model adapter using the internal DetectionModel.
    
    Uses the raw DetectionModel (not the high-level YOLO wrapper) to avoid
    conflicts with PyTorch Lightning's training loop.
    
    Args:
        model_name: YOLOv8 variant (yolov8n.pt, yolov8s.pt, etc.)
    """
    
    def __init__(
        self,
        model_name: str = "yolov8n.pt",
    ):
        super().__init__()
        self.model_name = model_name
        
        # These will be set by the DetectorModule
        self.num_classes: Optional[int] = None
        self.img_size: Optional[int] = None
        
        # Load the internal DetectionModel directly (not the high-level YOLO wrapper)
        # This avoids conflicts with YOLO.train() when Lightning calls model.eval()
        self._yolo = None  # Keep a reference to YOLO for export/save (not tracked by nn.Module)
        model, ckpt = load_checkpoint(model_name)
        self.model = model.to(torch.float32)

        # Ensure model.args is a Namespace-like object (v8DetectionLoss expects attributes)
        _ensure_args_namespace(self.model)

        # Ensure all parameters require gradients (load_checkpoint may freeze them)
        for param in self.model.parameters():
            param.requires_grad = True
        self.model.train()

        # Loss function (lazy initialized on first compute_loss call)
        self._loss_fn = None

    def set_num_classes(self, num_classes: int) -> None:
        """
        Reconfigure the detection head for a new number of classes.

        Rebuilds the DetectionModel from the YOLOv8 architecture with the target
        number of classes and loads the pretrained weights whose shapes are
        compatible (backbone + box/DFL heads). The classification head is left
        randomly initialized because its output size changed.

        Args:
            num_classes: Target number of classes
        """
        if num_classes == self.num_classes:
            return

        detect = self.model.model[-1]
        if detect.nc == num_classes:
            self.num_classes = num_classes
            return

        yaml_path = os.path.join(
            os.path.dirname(ultralytics.__file__), "cfg", "models", "v8", "yolov8.yaml"
        )
        new_model = DetectionModel(yaml_path, nc=num_classes, verbose=False)

        # Load only weights whose shapes match; the classification head is
        # intentionally re-initialized (output channels changed).
        old_state = self.model.state_dict()
        new_state = new_model.state_dict()
        compatible = {
            k: v
            for k, v in old_state.items()
            if k in new_state and v.shape == new_state[k].shape
        }
        new_model.load_state_dict(compatible, strict=False)

        device = next(self.model.parameters()).device
        new_model.to(device)
        _ensure_args_namespace(new_model)
        for param in new_model.parameters():
            param.requires_grad = True

        self.model = new_model
        self.num_classes = num_classes
        self._loss_fn = None  # rebuild on next compute_loss (nc changed)
        self.model.train()

    def forward(self, x: torch.Tensor) -> Any:
        """
        Forward pass through the internal DetectionModel for inference.
        
        Returns raw model outputs (not decoded predictions).
        
        Args:
            x: Input image tensor (B, C, H, W)
            
        Returns:
            Raw model predictions
        """
        return self.model(x)
    
    def compute_loss(self, images: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute loss using YOLO's internal detection model.
        
        Args:
            images: Input images (B, C, H, W)
            targets: Ground truth in YOLO format [class_id, xc, yc, w, h]
        
        Returns:
            Loss tensor (scalar)
        """
        # Initialize loss function lazily on first call
        if self._loss_fn is None:
            self._loss_fn = v8DetectionLoss(self.model)
        
        # Forward pass through the internal DetectionModel (raw features)
        preds = self.model(images)
        
        # Compute loss using YOLO's internal loss function
        # v8DetectionLoss returns (loss * batch_size, loss_detach)
        # where loss has 3 components (box, cls, dfl) -> sum to get scalar
        loss_result = self._loss_fn(preds, targets)
        if isinstance(loss_result, (tuple, list)):
            loss = loss_result[0]   # (3,) vector [box, cls, dfl] (scaled by batch)
            loss_sum = loss.sum()   # scalar total
        else:
            loss_sum = loss_result
            loss = loss_sum
        # Return the scalar loss plus the per-component breakdown (box, cls, dfl)
        # so the trainer can log each term separately for diagnostics.
        return loss_sum, loss.detach()
    
    def extract_predictions(
        self,
        outputs: Any,
        num_images: Optional[int] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
    ) -> List[torch.Tensor]:
        """
        Decode raw model outputs into detections via non-maximum suppression.

        Args:
            outputs: Raw model outputs from forward pass (eval mode tuple or tensor)
            num_images: Number of images in the batch (optional, more reliable)
            conf_thres: Confidence threshold for NMS
            iou_thres: IoU threshold for NMS
            max_det: Maximum detections kept per image

        Returns:
            List of tensors, each containing [x1, y1, x2, y2, conf, class_id]
            for each image in the batch. Box coordinates are normalized to [0, 1]
            (relative to img_size) to match the targets used by torchmetrics.
        """
        from ultralytics.utils.nms import non_max_suppression

        preds = non_max_suppression(
            outputs,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
        )
        if num_images is not None:
            preds = preds[:num_images]

        # NMS returns coordinates in input pixels; normalize to [0, 1] to match targets
        scale = float(self.img_size) if self.img_size else 1.0
        normalized = []
        for pred in preds:
            pred = pred.clone()
            if len(pred):
                pred[:, :4] = pred[:, :4] / scale
            normalized.append(pred)
        return normalized
    
    def export_onnx(self, path: str = "model.onnx") -> None:
        """
        Export the model to ONNX format for deployment.
        
        Args:
            path: Output path for the ONNX model
        """
        if self.img_size is None:
            raise ValueError("img_size must be set before exporting")

        # Use a fresh YOLO wrapper but REPLACE its internal model with ours.
        # (Loading our state_dict into an 80-class pretrained model would fail:
        #  the classification head has a different number of outputs.)
        self._yolo = YOLO(self.model_name)
        # The exporter expects model.args as a full dict (with 'data', etc.).
        # Use the wrapper's full args (dict) instead of our minimal
        # SimpleNamespace (needed only for v8DetectionLoss).
        full_args = dict(self._yolo.model.args)
        full_args["imgsz"] = self.img_size
        full_args["batch"] = 1
        self.model.args = full_args
        # Models built from YAML lack the convenience attributes the exporter
        # expects (present when loaded from a .pt) -> copy them from the wrapper.
        for _attr in ("task", "names", "model_name", "ckpt_path"):
            if hasattr(self._yolo.model, _attr):
                setattr(self.model, _attr, getattr(self._yolo.model, _attr))
        self._yolo.model = self.model
        self._yolo.model.eval()
        # export() saves to a default location and RETURNS the path (API 8.4.53).
        exported = self._yolo.export(format="onnx", imgsz=self.img_size)
        if os.path.abspath(str(exported)) != os.path.abspath(str(path)):
            os.makedirs(os.path.dirname(os.path.abspath(str(path))) or ".", exist_ok=True)
            shutil.move(str(exported), str(path))
        return str(path)
    
    def save(self, path: str) -> None:
        """
        Save the model to a file.
        
        Args:
            path: Output path for the model file
        """
        # Save as a YOLO-compatible checkpoint
        ckpt = {
            "model": self.model.half() if self.model.dtype != torch.float32 else self.model,
            "epoch": 0,
        }
        torch.save(ckpt, path)
    
    def __call__(self, x: torch.Tensor) -> Any:
        """Alias for forward() to support model(x) syntax."""
        return self.forward(x)