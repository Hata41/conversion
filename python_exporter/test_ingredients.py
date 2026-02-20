#!/usr/bin/env python3
"""Validate saved fixed-input/fixed-output pairs for exported ingredients.

This is a lightweight Python-side check that ensures each Flax ingredient
reproduces the expected output tensor from the deterministic artifacts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

TOLERANCE = 1e-5
INGREDIENTS = ["linear_proj", "layer_norm", "ffn", "attention"]


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    shared_data = repo_root / "shared_data"

    for name in INGREDIENTS:
        input_path = shared_data / f"{name}_input.npy"
        expected_path = shared_data / f"{name}_expected.npy"
        onnx_path = shared_data / f"{name}.onnx"

        if not input_path.exists() or not expected_path.exists() or not onnx_path.exists():
            raise FileNotFoundError(
                f"Missing artifacts for {name}. Run python_exporter/export.py first."
            )

        input_array = np.load(input_path)
        expected_array = np.load(expected_path)

        if expected_array.size == 0:
            raise ValueError(f"{name}: expected output tensor is empty")

        if not np.isfinite(input_array).all() or not np.isfinite(expected_array).all():
            raise ValueError(f"{name}: non-finite values found in saved artifacts")

        if name == "attention":
            graph = onnx.load(str(onnx_path)).graph
            op_types = {node.op_type for node in graph.node}
            # jax2onnx currently lowers Flax attention to primitive ops in many cases.
            # Accept either a fused Attention op or the canonical decomposed pattern.
            has_fused_attention = "Attention" in op_types
            has_decomposed_attention = {"MatMul", "Softmax"}.issubset(op_types)
            if not (has_fused_attention or has_decomposed_attention):
                raise AssertionError(
                    "attention.onnx does not contain a recognized attention pattern. "
                    f"Found ops: {sorted(op_types)}"
                )

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        onnx_output = session.run(None, {input_name: input_array.astype(np.float32)})[0]

        np.testing.assert_allclose(
            onnx_output.astype(np.float32),
            expected_array.astype(np.float32),
            atol=TOLERANCE,
            rtol=0.0,
        )
        print(f"[{name}] Python ONNXRuntime output matches expected output.")


if __name__ == "__main__":
    main()
