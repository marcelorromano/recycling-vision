"""Export a trained Lightning checkpoint (.ckpt) to deployable formats.

Usage:
    .venv\\Scripts\\python.exe scripts/export_model.py <path_to_ckpt>

Produces models/most_recent.onnx (ONNX is the deploy format: works with
ONNX Runtime, TensorRT, etc.).
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from training.module.module import DetectorModule
from training.module.models.yolov8 import YOLOv8Model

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
print("\nOK! Model ready for deployment:", out_onnx)