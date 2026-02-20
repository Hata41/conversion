#!/usr/bin/env bash
set -euo pipefail

# End-to-end convertibility pipeline:
# 1) Python exports JAX/Flax model + tensors to shared_data/
# 2) Rust imports ONNX with burn-import and validates inference numerically

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARED_DIR="$ROOT_DIR/shared_data"
PY_DIR="$ROOT_DIR/python_exporter"
RUST_DIR="$ROOT_DIR/rust_importer"
VENV_DIR="$ROOT_DIR/.venv"
PY_REQ_IN="$PY_DIR/requirements.in"
PY_REQ_LOCK="$PY_DIR/requirements.lock"

mkdir -p "$SHARED_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required but was not found in PATH." >&2
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
  uv venv "$VENV_DIR"
fi

if [[ ! -f "$PY_REQ_LOCK" ]]; then
  uv pip compile "$PY_REQ_IN" -o "$PY_REQ_LOCK"
fi

uv pip sync --python "$VENV_DIR/bin/python" "$PY_REQ_LOCK"

export JAX_ENABLE_X64=1
"$VENV_DIR/bin/python" "$PY_DIR/export.py"
"$VENV_DIR/bin/python" "$PY_DIR/test_ingredients.py"
"$VENV_DIR/bin/python" "$PY_DIR/export_binpack.py"
"$VENV_DIR/bin/python" "$PY_DIR/test_binpack.py"

pushd "$RUST_DIR" >/dev/null
cargo test -- --nocapture
popd >/dev/null

echo "Pipeline completed successfully."
