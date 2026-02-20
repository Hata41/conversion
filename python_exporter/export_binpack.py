#!/usr/bin/env python3
"""Export a BinPack transformer model from Flax/JAX to ONNX with fixed I/O fixtures."""

from __future__ import annotations

import math
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.core import freeze
import jax2onnx

ONNX_OPSET = 17

# Avoid float64 truncation warnings triggered by jax2onnx plugin internals.
jax.config.update("jax_enable_x64", True)
warnings.filterwarnings(
    "ignore",
    message=r"Explicitly requested dtype float64 requested in .*truncated to dtype float32.*",
    category=UserWarning,
)


class TransformerBlock(nn.Module):
    """Standard transformer block with post-layer-norm."""

    qkv_features: int = 16
    num_heads: int = 1

    def _attention_fn(self, query, key, value, bias=None, mask=None, **kwargs):
        q = jnp.transpose(query, (0, 2, 1, 3))
        k = jnp.transpose(key, (0, 2, 3, 1))
        v = jnp.transpose(value, (0, 2, 1, 3))

        scale = 1.0 / jnp.sqrt(query.shape[-1]).astype(query.dtype)
        attn_logits = jnp.matmul(q, k) * scale

        if bias is not None:
            attn_logits = attn_logits + bias

        if mask is not None:
            attn_logits = jnp.where(mask, attn_logits, jnp.asarray(-1e9, dtype=attn_logits.dtype))

        attn_weights = nn.softmax(attn_logits, axis=-1)
        attended = jnp.matmul(attn_weights, v)
        return jnp.transpose(attended, (0, 2, 1, 3))

    def _layer_norm_last_axis(self, x, epsilon=1e-5):
        feature_dim = x.shape[-1]
        mean = jnp.sum(x, axis=-1, keepdims=True) / feature_dim
        centered = x - mean
        var = jnp.sum(centered * centered, axis=-1, keepdims=True) / feature_dim
        return centered / jnp.sqrt(var + epsilon)

    @nn.compact
    def __call__(self, query, key, value, mask=None):
        h = nn.MultiHeadAttention(
            num_heads=self.num_heads,
            qkv_features=self.qkv_features,
            attention_fn=self._attention_fn,
        )(inputs_q=query, inputs_k=key, inputs_v=value, mask=mask)
        h = h + query
        h = self._layer_norm_last_axis(h)

        h_mlp = nn.Dense(self.qkv_features * 2)(h)
        h_mlp = nn.relu(h_mlp)
        h_mlp = nn.Dense(self.qkv_features)(h_mlp)

        out = self._layer_norm_last_axis(h + h_mlp)
        return out


class BinPackTransformer(nn.Module):
    """Generic Bin Packing Transformer for convertibility testing."""

    embed_dim: int = 16

    def _get_sinusoidal_encoding(self, x, d_model=8):
        scale = -(math.log(10000.0) / d_model)
        div_term = jnp.exp(jnp.arange(0, d_model, 2) * scale)
        phase = x * div_term
        return jnp.concatenate([jnp.sin(phase), jnp.cos(phase)], axis=-1)

    def _make_attention_mask(self, query_mask, key_mask):
        q = query_mask.astype(jnp.float32)
        k = key_mask.astype(jnp.float32)
        mask = (jnp.expand_dims(q, axis=-1) * jnp.expand_dims(k, axis=-2)) > 0.5
        return jnp.expand_dims(mask, axis=-3)

    @nn.compact
    def __call__(
        self,
        item_dims,
        item_features,
        group_counts,
        item_mask,
        ems_dims,
        ems_mask,
        action_mask,
    ):
        # Unbatched API externally; run internals with batch size 1 for ONNX stability.
        item_dims = jnp.expand_dims(item_dims, axis=0)
        item_features = jnp.expand_dims(item_features, axis=0)
        group_counts = jnp.expand_dims(group_counts, axis=0)
        item_mask = jnp.expand_dims(item_mask, axis=0)
        ems_dims = jnp.expand_dims(ems_dims, axis=0)
        ems_mask = jnp.expand_dims(ems_mask, axis=0)
        action_mask = jnp.expand_dims(action_mask, axis=0)

        # Convert numeric masks to bool for robust ONNX boundary typing.
        item_mask = item_mask > 0.5
        ems_mask = ems_mask > 0.5
        action_mask = action_mask > 0.5

        # ---------------------------------------------------------
        # 1. Input Adapter
        # ---------------------------------------------------------
        log_counts = jnp.log1p(group_counts)
        sin_enc = self._get_sinusoidal_encoding(group_counts, d_model=8)

        _items = jnp.concatenate([item_dims, item_features, log_counts, sin_enc], axis=-1)
        ems_embeddings = nn.Dense(self.embed_dim)(ems_dims)

        # ---------------------------------------------------------
        # 2. Data Expansion (The 6-Orientations Trick)
        # ---------------------------------------------------------
        perms = jnp.array(
            [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]],
            dtype=jnp.int32,
        )
        rotated_dims = jnp.stack([item_dims[..., p] for p in perms], axis=-2)

        others = jnp.concatenate([item_features, log_counts, sin_enc], axis=-1)
        others_expanded = jnp.repeat(others[..., None, :], 6, axis=-2)

        items_expanded = jnp.concatenate([rotated_dims, others_expanded], axis=-1)
        items_flat = items_expanded.reshape(
            *items_expanded.shape[:-3], -1, items_expanded.shape[-1]
        )
        items_embeddings = nn.Dense(self.embed_dim)(items_flat)

        items_mask_expanded = jnp.repeat(item_mask[..., None], 6, axis=-1).reshape(
            *item_mask.shape[:-1], -1
        )

        # ---------------------------------------------------------
        # 3. Transformer Torso
        # ---------------------------------------------------------
        items_self_mask = self._make_attention_mask(items_mask_expanded, items_mask_expanded)
        ems_self_mask = self._make_attention_mask(ems_mask, ems_mask)
        ems_cross_mask = self._make_attention_mask(ems_mask, items_mask_expanded)
        items_cross_mask = self._make_attention_mask(items_mask_expanded, ems_mask)

        ems_embeddings = TransformerBlock(self.embed_dim)(
            ems_embeddings, ems_embeddings, ems_embeddings, ems_self_mask
        )
        items_embeddings = TransformerBlock(self.embed_dim)(
            items_embeddings,
            items_embeddings,
            items_embeddings,
            items_self_mask,
        )

        new_ems = TransformerBlock(self.embed_dim)(
            ems_embeddings,
            items_embeddings,
            items_embeddings,
            ems_cross_mask,
        )
        new_items = TransformerBlock(self.embed_dim)(
            items_embeddings,
            ems_embeddings,
            ems_embeddings,
            items_cross_mask,
        )

        ems_embeddings = new_ems
        items_embeddings = new_items

        # ---------------------------------------------------------
        # 4. Scoring Head (Einsum & Flattening)
        # ---------------------------------------------------------
        items_embeddings = items_embeddings.reshape(
            *items_embeddings.shape[:-2], -1, 6, self.embed_dim
        )

        # Equivalent to einsum("bed,bigd->beig") lowered to matmul for ONNX/Burn compatibility.
        batch_size = items_embeddings.shape[0]
        num_ems = ems_embeddings.shape[1]
        num_items = items_embeddings.shape[1]
        num_rot = items_embeddings.shape[2]

        items_flat = items_embeddings.reshape(batch_size, num_items * num_rot, self.embed_dim)
        items_t = jnp.swapaxes(items_flat, -1, -2)
        logits = jnp.matmul(ems_embeddings, items_t).reshape(batch_size, num_ems, num_items, num_rot)
        logits = jnp.where(action_mask, logits, -1e9)
        return logits.reshape(-1)


def _save_inputs(shared_data: Path, inputs: tuple[jnp.ndarray, ...]) -> None:
    names = [
        "binpack_item_dims.npy",
        "binpack_item_features.npy",
        "binpack_group_counts.npy",
        "binpack_item_mask.npy",
        "binpack_ems_dims.npy",
        "binpack_ems_mask.npy",
        "binpack_action_mask.npy",
    ]
    for name, array in zip(names, inputs, strict=True):
        np.save(shared_data / name, np.asarray(array, dtype=np.float32))


def _to_onnx(forward_fn, inputs):
    if hasattr(jax2onnx, "convert"):
        try:
            return jax2onnx.convert(forward_fn, *inputs, opset=ONNX_OPSET)
        except TypeError:
            return jax2onnx.convert(forward_fn, inputs, opset=ONNX_OPSET)

    return jax2onnx.to_onnx(forward_fn, list(inputs), opset=ONNX_OPSET)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    shared_data = repo_root / "shared_data"
    shared_data.mkdir(parents=True, exist_ok=True)

    rng = jax.random.PRNGKey(42)
    keys = jax.random.split(rng, 8)

    item_dims = jax.random.uniform(keys[0], (25, 3), minval=0.05, maxval=2.0, dtype=jnp.float32)
    item_features = jax.random.normal(keys[1], (25, 4), dtype=jnp.float32)
    group_counts = jax.random.randint(keys[2], (25, 1), minval=0, maxval=10).astype(jnp.float32)
    item_mask = (jax.random.uniform(keys[3], (25,)) > 0.15).astype(jnp.float32)

    ems_dims = jax.random.uniform(keys[4], (50, 3), minval=0.1, maxval=5.0, dtype=jnp.float32)
    ems_mask = (jax.random.uniform(keys[5], (50,)) > 0.2).astype(jnp.float32)
    action_mask = (jax.random.uniform(keys[6], (50, 25, 6)) > 0.25).astype(jnp.float32)

    model = BinPackTransformer(embed_dim=16)
    inputs = (item_dims, item_features, group_counts, item_mask, ems_dims, ems_mask, action_mask)

    variables = model.init(keys[7], *inputs)
    model_variables = {"params": freeze(variables["params"])}

    def forward_fn(
        item_dims,
        item_features,
        group_counts,
        item_mask,
        ems_dims,
        ems_mask,
        action_mask,
    ):
        return model.apply(
            model_variables,
            item_dims,
            item_features,
            group_counts,
            item_mask,
            ems_dims,
            ems_mask,
            action_mask,
        )

    expected = forward_fn(*inputs)

    _save_inputs(shared_data, inputs)
    np.save(shared_data / "binpack_expected.npy", np.asarray(expected, dtype=np.float32))

    onnx_model = _to_onnx(forward_fn, inputs)
    onnx_path = shared_data / "binpack.onnx"
    with onnx_path.open("wb") as file:
        file.write(onnx_model.SerializeToString())

    print(f"[binpack] ONNX: {onnx_path}")
    print(f"[binpack] Expected: {shared_data / 'binpack_expected.npy'}")


if __name__ == "__main__":
    main()
