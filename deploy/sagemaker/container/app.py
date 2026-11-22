"""SageMaker BYOC inference server.

Implements the SageMaker inference contract:
    GET  /ping         -> 200 when the model is ready
    POST /invocations  -> accepts raw image bytes, returns detections as JSON

The model is loaded from /opt/ml/model (where SageMaker mounts the S3 artifact),
with a fallback to the local models/most_recent.onnx for local tests.
"""

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, Response

# Allow importing the shared inference core (serve/inference.py).
# In the container it lives at /opt/program/serve; in the repo at <repo>/serve.
_here = Path(__file__).resolve().parent
for _candidate in (_here / "serve", _here.parent.parent.parent / "serve"):
    if (_candidate / "inference.py").exists():
        sys.path.insert(0, str(_candidate))
        break
else:
    raise ImportError("Could not locate serve/inference.py for import")

from inference import get_model_version, load_session, predict  # noqa: E402

MODEL_DIR_ENV = "SAGEMAKER_MODEL_DIR"
DEFAULT_MODEL_DIR = "/opt/ml/model"

# Local fallback (repo layout: <repo>/models/most_recent.onnx)
_LOCAL_MODELS = [
    _here.parent.parent.parent / "models" / "most_recent.onnx",
]


def _resolve_model_path() -> Path:
    """Prefer the SageMaker-mounted model, fall back to the local canary.

    The env var is read on every call (not at import time) so the resolution is
    testable and never depends on import order.
    """
    model_dir = Path(os.environ.get(MODEL_DIR_ENV, DEFAULT_MODEL_DIR))
    candidates = [
        model_dir / "model.onnx",
        model_dir / "most_recent.onnx",
        *_LOCAL_MODELS,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No model found. Checked: {[str(c) for c in candidates]}")


_session = None


def get_session():
    """Load the ONNX session once and cache it."""
    global _session
    if _session is None:
        _session = load_session(_resolve_model_path())
    return _session


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the model before serving requests.

    lifespan replaces the deprecated on_event("startup"); loading here means the
    model is in memory before SageMaker issues its first /ping.
    """
    get_session()
    yield


app = FastAPI(
    title="Waste Detection SageMaker Container",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/ping")
def ping():
    """SageMaker health check: only 200 when the model can be loaded."""
    try:
        get_session()
    except Exception as exc:  # noqa: BLE001 - report any load failure as unhealthy
        return Response(content=str(exc), status_code=503)
    return Response(status_code=200)


@app.post("/invocations")
async def invocations(request: Request):
    """Receive raw image bytes and return detections as JSON."""
    body = await request.body()
    img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return Response(
            content=json.dumps({"error": "Invalid image or unsupported format"}),
            status_code=400,
            media_type="application/json",
        )

    session = get_session()
    detections = predict(session, img)
    return Response(
        content=json.dumps({"detections": detections, "model_version": get_model_version(session)}),
        media_type="application/json",
    )