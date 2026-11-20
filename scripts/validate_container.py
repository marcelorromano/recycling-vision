"""End-to-end validation of the SageMaker inference container, locally.

This script reproduces exactly what SageMaker does when it provisions the
endpoint, so failures are caught on your machine instead of as an opaque
"endpoint status: Failed" in AWS:

    1. packages the ONNX model as model.tar.gz (the ModelDataUrl artifact)
    2. builds the image from the same Dockerfile used by deploy.py
    3. extracts the artifact into a folder mounted at /opt/ml/model
    4. asserts GET /ping returns 200 and POST /invocations returns detections

Usage:
    python scripts/validate_container.py --image-path path/to/image.jpg
    python scripts/validate_container.py --image-path path/to/image.jpg --skip-build
    python scripts/validate_container.py --image-path path/to/image.jpg --keep
"""

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = REPO_ROOT / "deploy" / "sagemaker" / "container" / "Dockerfile"
DEFAULT_MODEL = REPO_ROOT / "models" / "most_recent.onnx"

IMAGE_TAG = "waste-detection:validation"
CONTAINER_NAME = "waste-detection-validation"
HOST_PORT = 18080


def run(cmd: list, **kwargs) -> subprocess.CompletedProcess:
    """Run a command, echoing it, and stop the script if it fails."""
    print(f"   $ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise SystemExit(f"Command failed: {' '.join(str(c) for c in cmd)}")
    return result


def package_model(model_path: Path, work_dir: Path) -> Path:
    """Replicate the deploy.py artifact: model.tar.gz containing model.onnx.

    Returns the directory that SageMaker would expose as /opt/ml/model.
    """
    tar_path = work_dir / "model.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(model_path, arcname="model.onnx")

    model_dir = work_dir / "model"
    model_dir.mkdir()
    with tarfile.open(tar_path) as tar:
        names = tar.getnames()
        assert names == ["model.onnx"], f"unexpected archive contents: {names}"
        tar.extractall(model_dir, filter="data")
    return model_dir


def build_image() -> None:
    """Build the exact image deploy.py pushes (context is trimmed by .dockerignore)."""
    run(["docker", "build", "-f", str(DOCKERFILE), "-t", IMAGE_TAG, str(REPO_ROOT)])


def start_container(model_dir: Path) -> None:
    """Run the container exactly the way SageMaker does.

    SageMaker invokes a custom image as `docker run <image> serve`, so the
    trailing argument overrides the image CMD. Testing this instead of the
    default CMD is what catches errors like:
        Model entrypoint executable "serve" was not found in container PATH
    """
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True, text=True)
    run([
        "docker", "run", "-d", "--name", CONTAINER_NAME,
        "-p", f"{HOST_PORT}:8080",
        "-v", f"{model_dir}:/opt/ml/model",
        IMAGE_TAG,
        "serve",  # <- the argument SageMaker passes to custom containers
    ])


def check_serve_entrypoint() -> bool:
    """Verify an executable named 'serve' is reachable on the image PATH."""
    result = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "which", IMAGE_TAG, "serve"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return False
    print(f"   serve -> {result.stdout.strip()}")
    return True


def wait_for_ping(timeout_s: int = 60) -> bool:
    """Poll /ping the way SageMaker does before declaring the endpoint healthy."""
    url = f"http://localhost:{HOST_PORT}/ping"
    deadline = time.time() + timeout_s
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                print(f"   /ping attempt {attempt}: {resp.status}")
                if resp.status == 200:
                    return True
        except urllib.error.HTTPError as exc:
            print(f"   /ping attempt {attempt}: {exc.code} (model not ready)")
        except Exception as exc:  # noqa: BLE001 - container still booting
            print(f"   /ping attempt {attempt}: {type(exc).__name__} (booting)")
        time.sleep(3)
    return False


def post_invocations(image_bytes: bytes) -> tuple:
    """POST raw image bytes to /invocations; return (status, payload)."""
    req = urllib.request.Request(
        f"http://localhost:{HOST_PORT}/invocations",
        data=image_bytes,
        headers={"Content-Type": "image/jpeg"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")[:200]
def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the SageMaker inference container locally")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument("--image-path", required=True, help="Path to a JPEG image for the /invocations smoke test")
    parser.add_argument("--skip-build", action="store_true", help="Reuse an existing image")
    parser.add_argument("--keep", action="store_true", help="Keep the container running")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    image_path = Path(args.image_path)
    for path in (model_path, image_path, DOCKERFILE):
        if not path.exists():
            raise SystemExit(f"Required file not found: {path}")

    failures = []
    work_dir = Path(tempfile.mkdtemp(prefix="sagemaker-model-"))

    try:
        print("1/4 Packaging the model as model.tar.gz (the format SageMaker requires)...")
        model_dir = package_model(model_path, work_dir)
        print(f"   would be /opt/ml/model -> {[p.name for p in model_dir.iterdir()]}")

        if args.skip_build:
            print("2/4 Skipping image build (--skip-build)")
        else:
            print("2/4 Building the inference image...")
            build_image()

        print("   Checking the SageMaker BYOC entrypoint ('serve' on PATH)...")
        if not check_serve_entrypoint():
            failures.append(
                "'serve' is not on the image PATH - SageMaker would fail with "
                "'Model entrypoint executable \"serve\" was not found in container PATH'"
            )

        print("3/4 Starting the container with the artifact mounted at /opt/ml/model...")
        start_container(model_dir)

        print("   Waiting for /ping (exactly what SageMaker does when provisioning)...")
        if not wait_for_ping():
            failures.append("GET /ping never returned 200")
        else:
            print("   /ping -> 200 OK")

        print("4/4 POST /invocations with a real image...")
        status, payload = post_invocations(image_path.read_bytes())
        if status != 200:
            failures.append(f"POST /invocations returned {status}: {payload}")
        else:
            detections = payload.get("detections", [])
            print(f"   /invocations -> 200 ({len(detections)} detection(s))")
            for det in detections:
                print(f"      {det['class']:8s} score={det['score']:.3f} box={det['box']}")

        status, _ = post_invocations(b"not an image")
        if status != 400:
            failures.append(f"invalid payload should return 400, got {status}")
        else:
            print("   invalid payload -> 400 (container stays up)")

        print()
        print("--- container logs ---")
        logs = subprocess.run(["docker", "logs", CONTAINER_NAME], capture_output=True, text=True)
        print((logs.stdout + logs.stderr).strip())
    finally:
        if not args.keep:
            subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True, text=True)
        shutil.rmtree(work_dir, ignore_errors=True)

    print()
    if failures:
        print("VALIDATION FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        sys.exit(1)

    print("VALIDATION PASSED: the container behaves exactly as SageMaker expects.")
    print("Next: python deploy/sagemaker/deploy.py --s3-bucket <bucket> --role-arn <role>")


if __name__ == "__main__":
    main()

