"""Public edge entrypoint for the waste detection model.

This Lambda is a *thin proxy*: it validates the incoming request, forwards the
raw image to the SageMaker Serverless endpoint and returns the detections as
JSON. The model itself never runs here.

Why a proxy instead of running ONNX inside the Lambda?
    The endpoint gives us managed model versioning, traffic shifting and
    autoscaling - and it keeps the front-end free of any AWS credential: this
    function authenticates with its own short-lived IAM role (STS), which is
    scoped to sagemaker:InvokeEndpoint on one specific endpoint resource.

Environment variables (set by deploy_edge.py):
    SAGEMAKER_ENDPOINT_NAME  SageMaker endpoint to invoke
    ALLOWED_ORIGIN           value returned in Access-Control-Allow-Origin
    MAX_IMAGE_BYTES          payloads above this size get a 413
"""

import base64
import binascii
import json
import os
import time
from typing import Any, Dict

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    ReadTimeoutError,
)

ENDPOINT_NAME = os.environ.get("SAGEMAKER_ENDPOINT_NAME", "waste-detection-endpoint")
ALLOWED_ORIGIN = os.environ.get("ALLOWED_ORIGIN", "*")
MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", 5 * 1024 * 1024))

# Built once per execution container and reused by warm invocations: creating
# the client inside the handler would re-resolve credentials on every request.
_RUNTIME = boto3.client(
    "sagemaker-runtime",
    config=Config(read_timeout=60, retries={"max_attempts": 2, "mode": "standard"}),
)


def _response(status: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    """HTTP API (payload v2) response with the CORS headers browsers require."""
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": ALLOWED_ORIGIN,
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Methods": "OPTIONS,POST,GET",
        },
        "body": json.dumps(payload),
    }


def _decode_image(body: Dict[str, Any]) -> bytes:
    """Pull the image bytes out of the JSON payload."""
    encoded = body.get("image_base64")
    if not encoded:
        raise ValueError("missing 'image_base64' field")

    # Accept a raw base64 string or a data URL (data:image/jpeg;base64,...)
    if encoded.lstrip().startswith("data:") and "," in encoded:
        encoded = encoded.split(",", 1)[1]

    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"'image_base64' is not valid base64: {exc}") from exc


def _detect(image: bytes) -> Dict[str, Any]:
    """Send the image to SageMaker and normalise the response."""
    started = time.perf_counter()
    result = _RUNTIME.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="image/jpeg",
        Body=image,
    )
    endpoint_ms = (time.perf_counter() - started) * 1000
    payload = json.loads(result["Body"].read())

    return {
        "detections": payload.get("detections", []),
        "model": ENDPOINT_NAME,
        "model_version": payload.get("model_version", "unknown"),
        "endpoint_ms": round(endpoint_ms, 1),
        "endpoint_request_id": result["ResponseMetadata"].get("RequestId"),
    }


def handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """Handle GET /health and POST /detect from the API Gateway."""
    route = event.get("routeKey") or "POST /detect"

    if route.startswith("GET"):
        return _response(
            200,
            {
                "status": "ok",
                "endpoint": ENDPOINT_NAME,
                "region": _RUNTIME.meta.region_name,
            },
        )

    started = time.perf_counter()
    raw_body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        raw_body = base64.b64decode(raw_body).decode("utf-8")

    if not raw_body:
        return _response(400, {"error": "empty request body"})

    try:
        body = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        return _response(400, {"error": f"body must be JSON: {exc}"})

    try:
        image = _decode_image(body)
    except ValueError as exc:
        return _response(400, {"error": str(exc)})

    if not image:
        return _response(400, {"error": "decoded image is empty"})
    if len(image) > MAX_IMAGE_BYTES:
        return _response(
            413,
            {
                "error": "image too large",
                "max_bytes": MAX_IMAGE_BYTES,
                "received_bytes": len(image),
            },
        )

    try:
        result = _detect(image)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        # 503 => retryable (endpoint throttled / model still warming up)
        status = 503 if code in {
            "ModelNotReadyException",
            "ServiceUnavailable",
            "ThrottlingException",
            "InternalFailure",
        } else 502
        return _response(status, {"error": "inference backend error", "code": code})
    except (ConnectTimeoutError, ReadTimeoutError) as exc:
        return _response(504, {"error": "inference backend timeout", "detail": str(exc)})
    except BotoCoreError as exc:
        # Unexpected infrastructure failure (credentials, networking, ...).
        # Log it for CloudWatch but never leak internals to the public caller.
        print(f"ERROR invoking {ENDPOINT_NAME}: {type(exc).__name__}: {exc}")
        return _response(500, {"error": "internal error"})

    result["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    result["detections"] = sorted(
        result["detections"], key=lambda d: d["score"], reverse=True
    )
    return _response(200, result)
