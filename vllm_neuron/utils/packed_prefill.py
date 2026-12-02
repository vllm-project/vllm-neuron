# SPDX-License-Identifier: Apache-2.0
"""Token spans for packed prefill (several prompts in one prefill step).

With ``max_prefills_per_batch > 1`` the runner lays the prompts of a step out
one after another, each followed by its own padding:

    [p0 real | p0 pad | p1 real | p1 pad | ...]

Two things must then follow each prompt's span instead of the whole step:

* attention: a token may only attend to tokens of its own prompt
  (``packed_attention_bounds``; the causal mask still applies inside the span);
* pooling: a prompt's first/last token are found in the padded layout
  (``packed_pooling_indices``), whichever prompt received the padding.

Numpy only, so it can be tested without Neuron hardware.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def packed_attention_bounds(
    padded_tokens_per_req: Sequence[int] | np.ndarray, total_tokens: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-token KV range ``[bound_min, bound_max)`` of the prompt each token is in.

    Args:
        padded_tokens_per_req: Tokens each request occupies in the step,
            padding included, in layout order.
        total_tokens: Length of the step. Tokens past the last request form one
            extra span of their own.

    Returns:
        ``(bound_min, bound_max)``, each ``[total_tokens]`` int32, in the form
        the attention_cte kernel takes for sequence packing.
    """
    padded = np.asarray(padded_tokens_per_req, dtype=np.int64)
    ends = np.cumsum(padded)
    used = int(ends[-1]) if ends.size else 0
    if used > total_tokens:
        raise ValueError(f"requests use {used} tokens but the step has {total_tokens}")
    starts = ends - padded
    if used < total_tokens:
        starts = np.append(starts, used)
        ends = np.append(ends, total_tokens)
        padded = np.append(padded, total_tokens - used)
    bound_min = np.repeat(starts, padded).astype(np.int32)
    bound_max = np.repeat(ends, padded).astype(np.int32)
    return bound_min, bound_max


def packed_pooling_indices(
    padded_tokens_per_req: Sequence[int] | np.ndarray,
    real_tokens_per_req: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """First and last real token of each request in the padded layout (int64)."""
    padded = np.asarray(padded_tokens_per_req, dtype=np.int64)
    real = np.asarray(real_tokens_per_req, dtype=np.int64)
    if padded.shape != real.shape or np.any(real > padded):
        raise ValueError(
            f"real tokens {real.tolist()} do not fit padded {padded.tolist()}"
        )
    starts = np.cumsum(padded) - padded
    return starts, starts + real - 1
