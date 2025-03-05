import functools as ft
from typing import Union

import equinox.nn
import jax
from jaxtyping import Array, Bool, Float

from equinox.nn._attention import dot_product_attention_weights


class MultiheadAttentionWeightView(equinox.nn.MultiheadAttention):
    def get_weights(
            self,
            query: Float[Array, "q_seq q_size"],
            key_: Float[Array, "kv_seq k_size"],
            mask: Union[
                None, Bool[Array, "q_seq kv_seq"], Bool[Array, "num_heads q_seq kv_seq"]
            ] = None,
    ) -> Float[Array, "q_seq o_size"]:
        """
        Calculate weights of the attention mechanism.

        Args:
            query: Query embedding. Should be a JAX array of shape
                `(query_seq_length, query_size)`.
            key_: Key embedding. Should be a JAX array of shape
                `(kv_seq_length, key_size)`.
            mask: Optional mask preventing attention to certain positions. Should either
                be a JAX array of shape `(query_seq_length, kv_seq_length)`, or (for custom
                per-head masking) `(num_heads, query_seq_length, kv_seq_length)`. A value of
                `False` at a position indicates that position should be ignored.

        Returns:
            A JAX array of shape `(query_seq_length, output_size)` representing the attention weights.
        """

        query_seq_length, _ = query.shape
        kv_seq_length, _ = key_.shape

        query_heads = self._project(self.query_proj, query)
        key_heads = self._project(self.key_proj, key_)

        if mask is not None and mask.ndim == 3:
            # Batch `mask` and `keys` down their 0-th dimension.
            attn = jax.vmap(dot_product_attention_weights, in_axes=1, out_axes=1)(
                query_heads, key_heads, mask=mask,
            )
        else:
            # Batch `keys` down its 0-th dimension.
            attn = jax.vmap(ft.partial(dot_product_attention_weights, mask=mask), in_axes=1, out_axes=1)(
                query_heads, key_heads,
            )
        attn = attn.reshape(query_seq_length, -1)

        return attn
