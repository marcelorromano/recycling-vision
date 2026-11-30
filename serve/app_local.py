"""FastAPI inference API for the waste detection model.

Endpoints:
    GET  /health   -> service status
    POST /predict  -> accepts an image, returns detections as JSON

Run locally:
    cd serve
    uvicorn app_local:app --reload --port 8000
"""

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from inference import get_model_version, load_session, predict

app = FastAPI(title="Waste Detection API", version="1.0.0")

_session = None


def get_session():
    """Load the ONNX session once and cache it."""
    global _session
    if _session is None:
        _session = load_session()
    return _session


@app.get("/health")
def health():
    return {"status": "ok", "model": "most_recent.onnx", "model_version": get_model_version(get_session())}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """Accept an image upload and return waste detections."""
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse(
            {"error": "Invalid image or unsupported format"}, status_code=400
        )

    session = get_session()
    detections = predict(session, img)
    return {"detections": detections, "model_version": get_model_version(session)}
