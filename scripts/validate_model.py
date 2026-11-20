"""Validate an exported ONNX model before deployment.

Checks the input/output shapes expected by our inference code and runs a
smoke inference. Used by the GitHub Actions CI/CD pipeline.

Usage:
    python scripts/validate_model.py models/most_recent.onnx
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort


def validate(model_path: str) -> None:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    inputs = session.get_inputs()
    outputs = session.get_outputs()

    assert len(inputs) == 1, f"Expected 1 input, got {len(inputs)}"
    assert len(outputs) == 1, f"Expected 1 output, got {len(outputs)}"

    input_shape = list(inputs[0].shape)
    output_shape = list(outputs[0].shape)

    # Our pipeline: 640x640 RGB image in, 4+4 (boxes+classes) x 8400 anchors out
    assert input_shape == [1, 3, 640, 640], (
        f"Unexpected input shape {input_shape}, expected [1, 3, 640, 640]"
    )
    assert output_shape == [1, 8, 8400], (
        f"Unexpected output shape {output_shape}, expected [1, 8, 8400] "
        "(4 boxes + 4 classes)"
    )

    # Smoke inference to make sure the graph actually runs
    x = np.random.randn(1, 3, 640, 640).astype(np.float32)
    out = session.run(None, {inputs[0].name: x})[0]
    assert out.shape == tuple(output_shape), (
        f"Runtime output shape {out.shape} does not match {output_shape}"
    )

    print(f"Model validation OK: {path} (input {input_shape}, output {output_shape})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    validate(sys.argv[1])
