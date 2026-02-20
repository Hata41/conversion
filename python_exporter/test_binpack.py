#!/usr/bin/env python3
"""Validate BinPack ONNX model against deterministic expected output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

TOLERANCE = 1e-4


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    shared_data = repo_root / "shared_data"

    input_paths = [
        shared_data / "binpack_item_dims.npy",
        shared_data / "binpack_item_features.npy",
        shared_data / "binpack_group_counts.npy",
        shared_data / "binpack_item_mask.npy",
        shared_data / "binpack_ems_dims.npy",
        shared_data / "binpack_ems_mask.npy",
        shared_data / "binpack_action_mask.npy",
    ]
    expected_path = shared_data / "binpack_expected.npy"
    onnx_path = shared_data / "binpack.onnx"

    required = input_paths + [expected_path, onnx_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing BinPack artifacts. Run python_exporter/export_binpack.py first. "
            f"Missing: {missing}"
        )

    inputs = [np.load(path).astype(np.float32) for path in input_paths]
    expected = np.load(expected_path).astype(np.float32)

    if expected.shape != (7500,):
        raise AssertionError(f"Unexpected expected output shape: {expected.shape}, expected (7500,)")

    graph = onnx.load(str(onnx_path)).graph
    if len(graph.input) != 7:
        raise AssertionError(f"binpack.onnx must expose 7 inputs, found {len(graph.input)}")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    session_inputs = session.get_inputs()
    if len(session_inputs) != 7:
        raise AssertionError(f"ONNX Runtime session should expose 7 inputs, found {len(session_inputs)}")

    feed = {}
    for info, array in zip(session_inputs, inputs, strict=True):
        feed[info.name] = array

    onnx_output = session.run(None, feed)[0].astype(np.float32)
    if onnx_output.shape != (7500,):
        raise AssertionError(f"Unexpected ONNX output shape: {onnx_output.shape}, expected (7500,)")

    np.testing.assert_allclose(onnx_output, expected, atol=TOLERANCE, rtol=0.0)
    print("[binpack] Python ONNXRuntime output matches expected output.")


if __name__ == "__main__":
    main()
