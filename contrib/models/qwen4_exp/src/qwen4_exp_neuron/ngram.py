# SPDX-License-Identifier: Apache-2.0
"""n-gram hash constants of the Qwen4-Exp per-layer embedding (PLE).

The n-gram id of a token is a pure function of the token and the ``ngram_size - 1`` tokens before it. The graph
computes the ids (ngram_device.py) from the step's tokens and the n-gram context that each request keeps in its
recurrent state. This module recomputes the hash constants of each PLE module.

Attribution: the n-gram hash and layout (and parts of their code) follow the Hugging Face
Transformers 5.17 reference, ``transformers/models/qwen4_exp/modeling_qwen4_exp.py`` (Copyright 2026
The Qwen Team and The HuggingFace Inc. team, Apache License 2.0).

The hash matches the checkpoint: ``layer_multipliers``, ``ngram_heads_vocab_sizes``
and ``ngram_heads_offsets`` stored in the safetensors are recomputed exactly by
:func:`build_ngram_layout`.

History rule (same as the reference): the n-gram window does not cross an EOS. A
token ``s`` positions back is used only if no EOS lies in the ``s`` positions
before the current token; otherwise, or before the start of the sequence, EOS is
used in its place.
"""

import math
from dataclasses import dataclass

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


@dataclass(frozen=True)
class NGramLayout:
    """Hash constants of one PLE module."""

    ngram_size: int
    heads_per_ngram: int
    eos_token_id: int
    multipliers: tuple[int, ...]  # one per position in the n-gram window
    head_vocab_sizes: tuple[int, ...]  # one prime per head
    head_offsets: tuple[int, ...]  # row offset of each head in the shared table
    padded_vocab_size: int  # rows of the embedding table

    @property
    def num_heads(self) -> int:
        return len(self.head_vocab_sizes)

    @property
    def context_len(self) -> int:
        return self.ngram_size - 1


def build_ngram_layout(
    vocab_size: int,
    ngram_size: int,
    heads_per_ngram: int,
    ngram_vocab_size_base: int,
    make_ngram_vocab_size_divisible_by: int,
    eos_token_id: int,
    ple_layer_index: int = 0,
    seed: int = 1234,
) -> NGramLayout:
    """Recompute the hash constants of the ``ple_layer_index``-th PLE module."""
    half_bound = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = tuple(
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(ngram_size)
    )
    num_heads = (ngram_size - 1) * heads_per_ngram
    sizes, offsets, total, prime = [], [], 0, ngram_vocab_size_base - 1
    # Primes are drawn globally across PLE modules, so skip the earlier modules' heads.
    for _ in range(ple_layer_index * num_heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    for _ in range(num_heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        sizes.append(prime)
        offsets.append(total)
        total += prime
    div = make_ngram_vocab_size_divisible_by
    return NGramLayout(
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        eos_token_id=eos_token_id,
        multipliers=multipliers,
        head_vocab_sizes=tuple(sizes),
        head_offsets=tuple(offsets),
        padded_vocab_size=-(-total // div) * div,
    )

