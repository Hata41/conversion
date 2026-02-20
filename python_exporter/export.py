#!/usr/bin/env python3
"""Export transformer ingredients from Flax/JAX to ONNX and persist fixed I/O.

This script exports multiple small building blocks commonly used in
transformers, then stores one deterministic input and expected output for each
model so Rust/Burn can validate numerical equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.core import freeze
import jax2onnx

# Avoid float64 truncation warnings triggered by jax2onnx plugin internals.
jax.config.update("jax_enable_x64", True)
warnings.filterwarnings(
    "ignore",
    message=r"Explicitly requested dtype float64 requested in .*truncated to dtype float32.*",
    category=UserWarning,
)


@dataclass(frozen=True)
class IngredientSpec:
    name: str
    model: nn.Module
    input_shape: tuple[int, ...]


class LinearProjection(nn.Module):
    """Single dense projection used by Q/K/V or output projections."""

    hidden_dim: int = 16

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return nn.Dense(self.hidden_dim, name="linear_proj")(x)


class TransformerLayerNorm(nn.Module):
    """Layer normalization ingredient implemented with primitive ops."""

    epsilon: float = 1e-5

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        mean = jnp.mean(x, axis=-1, keepdims=True)
        centered = x - mean
        var = jnp.mean(centered * centered, axis=-1, keepdims=True)
        normalized = centered / jnp.sqrt(var + self.epsilon)
        return normalized


class FeedForward(nn.Module):
    """Position-wise feed-forward block (Dense -> GELU -> Dense)."""

    hidden_dim: int = 8
    output_dim: int = 8

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = nn.Dense(self.hidden_dim, name="ffn_dense_1")(x)
        x = nn.gelu(x)
        x = nn.Dense(self.output_dim, name="ffn_dense_2")(x)
        return x


class SelfAttention(nn.Module):
    """Minimal self-attention ingredient with explicit attention operation."""

    model_dim: int = 8
    num_heads: int = 2

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        head_dim = self.model_dim // self.num_heads

        q = nn.Dense(self.model_dim, use_bias=False, name="q_proj")(x)
        k = nn.Dense(self.model_dim, use_bias=False, name="k_proj")(x)
        v = nn.Dense(self.model_dim, use_bias=False, name="v_proj")(x)

        q = q.reshape((x.shape[0], x.shape[1], self.num_heads, head_dim))
        k = k.reshape((x.shape[0], x.shape[1], self.num_heads, head_dim))
        v = v.reshape((x.shape[0], x.shape[1], self.num_heads, head_dim))

        q = jnp.transpose(q, (0, 2, 1, 3))
        k = jnp.transpose(k, (0, 2, 1, 3))
        v = jnp.transpose(v, (0, 2, 1, 3))

        attn = jax.nn.dot_product_attention(q, k, v)
        attn = jnp.transpose(attn, (0, 2, 1, 3)).reshape((x.shape[0], x.shape[1], self.model_dim))

        return nn.Dense(self.model_dim, use_bias=False, name="out_proj")(attn)


def export_ingredient(spec: IngredientSpec, rng: jax.Array, shared_data: Path) -> None:
    input_rng, init_rng = jax.random.split(rng)
    dummy_input = jax.random.normal(input_rng, spec.input_shape, dtype=jnp.float32)

    variables = spec.model.init(init_rng, dummy_input)
    if "params" in variables:
        model_variables = {"params": freeze(variables["params"])}
    else:
        model_variables = {}

    expected_output = spec.model.apply(model_variables, dummy_input)

    input_np = np.asarray(dummy_input, dtype=np.float32)
    expected_np = np.asarray(expected_output, dtype=np.float32)

    np.save(shared_data / f"{spec.name}_input.npy", input_np)
    np.save(shared_data / f"{spec.name}_expected.npy", expected_np)

    def forward_fn(x: jnp.ndarray) -> jnp.ndarray:
        return spec.model.apply(model_variables, x)

    onnx_model = jax2onnx.to_onnx(forward_fn, [dummy_input])
    onnx_path = shared_data / f"{spec.name}.onnx"
    with onnx_path.open("wb") as file:
        file.write(onnx_model.SerializeToString())

    print(f"[{spec.name}] ONNX: {onnx_path}")
    print(f"[{spec.name}] Input: {shared_data / f'{spec.name}_input.npy'}")
    print(f"[{spec.name}] Expected: {shared_data / f'{spec.name}_expected.npy'}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    shared_data = repo_root / "shared_data"
    shared_data.mkdir(parents=True, exist_ok=True)

    base_rng = jax.random.PRNGKey(42)
    specs = [
        IngredientSpec("linear_proj", LinearProjection(hidden_dim=16), (2, 8)),
        IngredientSpec("layer_norm", TransformerLayerNorm(), (2, 8)),
        IngredientSpec("ffn", FeedForward(hidden_dim=16, output_dim=8), (2, 8)),
        IngredientSpec("attention", SelfAttention(model_dim=8, num_heads=2), (2, 4, 8)),
    ]

    ingredient_rngs = jax.random.split(base_rng, len(specs))
    for spec, rng in zip(specs, ingredient_rngs, strict=True):
        export_ingredient(spec, rng, shared_data)


if __name__ == "__main__":
    main()
