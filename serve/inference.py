"""ONNX inference core for the waste detection model.

Reusable in any runtime: local (FastAPI), SageMaker container, etc.
Takes a BGR image (cv2 format) and returns final detections in the
coordinates of the ORIGINAL image.
"""

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import onnxruntime as ort

CLASS_NAMES = ["paper", "plastic", "glass", "metal"]
IMG_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "most_recent.onnx"
)


def load_session(model_path: Path = MODEL_PATH) -> ort.InferenceSession:
    """Load (or reload) an ONNX Runtime session on CPU."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])


def get_model_version(session: ort.InferenceSession) -> str:
    """Return the model_version embedded in the ONNX metadata, if present."""
    return session.get_modelmeta().custom_metadata_map.get("model_version", "unknown")


def letterbox(
    img: np.ndarray, new_shape: int = IMG_SIZE, color: int = 114
) -> tuple:
    """Apply letterboxing identical to the one used in training (gray padding)."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_shape, new_shape, 3), color, dtype=np.uint8)
    pad_y, pad_x = (new_shape - new_h) // 2, (new_shape - new_w) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert [xc, yc, w, h] to [x1, y1, x2, y2] (pixels)."""
    out = boxes.copy()
    out[..., 0] = boxes[..., 0] - boxes[..., 2] / 2
    out[..., 1] = boxes[..., 1] - boxes[..., 3] / 2
    out[..., 2] = boxes[..., 0] + boxes[..., 2] / 2
    out[..., 3] = boxes[..., 1] + boxes[..., 3] / 2
    return out


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    """Non-Maximum Suppression in pure numpy (removes duplicate boxes)."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return keep


def predict(
    session: ort.InferenceSession,
    image: np.ndarray,
    conf_threshold: float = CONF_THRESHOLD,
    iou_threshold: float = IOU_THRESHOLD,
) -> List[Dict]:
    """Run inference on a BGR image and return the detections.

    Each detection: {"class": str, "score": float, "box": [x1, y1, x2, y2]}
    in the coordinates of the ORIGINAL image.
    """
    orig_h, orig_w = image.shape[:2]
    letterboxed, scale, pad_x, pad_y = letterbox(image)
    blob = (letterboxed.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

    out = session.run(None, {"images": blob})[0]  # (1, 4+nc, 8400)
    pred = out[0].T  # (8400, 4+nc)

    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:]
    confs = class_scores.max(axis=1)
    class_ids = class_scores.argmax(axis=1)

    mask = confs >= conf_threshold
    if not mask.any():
        return []

    boxes_xywh = boxes_xywh[mask]
    confs = confs[mask]
    class_ids = class_ids[mask]
    boxes_xyxy = xywh2xyxy(boxes_xywh)

    detections: List[Dict] = []
    for cls_id in np.unique(class_ids):
        idx = np.where(class_ids == cls_id)[0]
        keep = _nms(boxes_xyxy[idx], confs[idx], iou_threshold)
        for k in keep:
            detections.append(
                {
                    "class": CLASS_NAMES[int(cls_id)],
                    "score": float(confs[idx][k]),
                    "box": boxes_xyxy[idx][k].tolist(),
                }
            )

    # De-letterbox: map 640x640 coordinates back to the original image
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        x1 = max(0.0, (x1 - pad_x) / scale)
        y1 = max(0.0, (y1 - pad_y) / scale)
        x2 = min(orig_w, (x2 - pad_x) / scale)
        y2 = min(orig_h, (y2 - pad_y) / scale)
        det["box"] = [round(x1), round(y1), round(x2), round(y2)]

    detections.sort(key=lambda d: d["score"], reverse=True)
    return detections
