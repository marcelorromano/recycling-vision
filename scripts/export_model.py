"""Export a trained Lightning checkpoint (.ckpt) to deployable formats.

Usage:
    .venv\\Scripts\\python.exe scripts/export_model.py <path_to_ckpt>

Produces models/most_recent.onnx (ONNX is the deploy format: works with
ONNX Runtime, TensorRT, etc.).
"""
import sys
from pathlib import Path

import onnx

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from training.module.module import DetectorModule
from training.module.models.yolov8 import YOLOv8Model

MODEL_VERSION = "1.0"  # bump this when you publish a new model
CLASS_NAMES = ["paper", "plastic", "glass", "metal"]


def embed_model_metadata(onnx_path: str) -> None:
    """Add model_version and fix the class names in the ONNX metadata.

    Ultralytics writes the COCO names (80 classes) into the exported graph;
    our head was rebuilt for 4 waste classes, so we overwrite it here.
    ``model_version`` is the single source of truth read by the inference
    servers and displayed in the web UI.
    """
    model = onnx.load(onnx_path)
    updates = {
        "model_version": MODEL_VERSION,
        "names": str({i: name for i, name in enumerate(CLASS_NAMES)}),
    }
    keep = [prop for prop in model.metadata_props if prop.key not in updates]
    del model.metadata_props[:]
    model.metadata_props.extend(keep)
    for key, value in updates.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
    onnx.save(model, onnx_path)


if len(sys.argv) < 2:
    sys.exit("Usage: python scripts/export_model.py <path_to_ckpt>")

CKPT = sys.argv[1]

print("Loading checkpoint:", CKPT)
raw = YOLOv8Model("yolov8n.pt")
module = DetectorModule.load_from_checkpoint(CKPT, model=raw)
module = module.to("cpu")  # export ONNX on CPU
module.eval()
print("Detect.nc:", module.model.model.model[-1].nc)

out_onnx = str(PROJECT_ROOT / "models" / "most_recent.onnx")
print("Exporting ONNX ->", out_onnx)
module.model.export_onnx(out_onnx)
embed_model_metadata(out_onnx)
print("Embedded model metadata (model_version, names).")
print("\nOK! Model ready for deployment:", out_onnx)