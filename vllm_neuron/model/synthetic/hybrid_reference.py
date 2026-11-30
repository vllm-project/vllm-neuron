# SPDX-License-Identifier: Apache-2.0
"""Exact CPU reference of the synthetic hybrid model, without vLLM or torch.

The synthetic hybrid model (``hybrid.py``) has no weights. Each output token is
an exact function of the token history of the request. Thus a client can compute
the expected greedy continuation from the prompt alone. This module is that
function, in plain Python integers and separate from the tensor model. A test
that compares a served completion with :func:`expected_continuation` therefore
checks the model and each cache read and write that the runner did for it.

The semantics of token ``t`` at position ``p``:

* Each recurrent layer ``l`` keeps a hash ``h_l`` and, for each convolution
  state, the last ``W`` input tokens. The token sets
  ``h_l = (h_l + w(p) * (t + s_l)) mod 4096`` and shifts ``t`` into each
  window. ``w(p)`` is a position weight, so the hash depends on the token
  order.
* Each attention layer ``a`` keeps a digest of all cached keys:
  ``d_a = sum over q <= p of w2(q) * (tok_q + s_a) mod 4096``. The model
  calculates it again from the KV cache at each step. Thus a wrong block, a
  stale block, or a missing write changes the output.
* The output token after position ``p`` is :func:`output_token` of all hashes,
  windows, digests and ``p``. It is in ``[128, 256)``.
* A ``FAIL_TOKEN`` input poisons the request. After it, each output is
  ``FAIL_TOKEN``. The model gives ``FAIL_TOKEN`` when a cache check fails, so a
  cache defect shows as ``FAIL_TOKEN`` or as a different token.

All arithmetic stays below ``2**24`` and uses power-of-two moduli, so the
float32 tensor model is exact on each IEEE backend.

Example:
    >>> import pathlib
    >>> spec = HybridSpec.from_config(
    ...     pathlib.Path(__file__).parent / "synthetic_hybrid_config"
    ... )
    >>> out = expected_continuation(spec, [10, 11, 12], 4)
    >>> len(out), all(128 <= t < 256 for t in out)
    (4, True)
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Token IDs. The synthetic tokenizer names 6 "KV_MISMATCH".
FAIL_TOKEN = 6
PAD_TOKEN = 0
OUTPUT_TOKEN_BASE = 128
OUTPUT_TOKEN_RANGE = 128

# Hash modulus. A position-weighted term is below 4096. The tensor model sums
# the terms in blocks of a maximum of 4096 terms. It reduces each block sum mod
# 4096, so each partial sum stays below 2**24 at all context lengths.
HASH_MOD = 4096
# A key keeps its position in three bytes, so a position below 2**24 is exact.
# The limit is 2**21 - 1 (2,097,151 tokens).
MAX_POSITIONS = 2**21 - 1

# A convolution state holds tokens in bfloat16. A hash state holds the layer
# hash in float32.
_STATE_DTYPES = {"conv": "bfloat16", "hash": "float32"}
ATTENTION = "A"
RECURRENT = "R"


def mod(value: int, modulus: int) -> int:
    """Return the nonnegative remainder."""
    return value % modulus


def position_weight(position: int) -> int:
    """Return the weight of a recurrent-hash term at ``position``."""
    return mod(position * 37 + 11, 256) + 1


def attention_weight(position: int) -> int:
    """Return the weight of an attention-digest term at ``position``."""
    return mod(position * 29 + 5, 256) + 1


def recurrent_salt(layer: int) -> int:
    """Return the token salt of recurrent layer ``layer``."""
    return mod(layer * 53 + 19, 256)


def attention_salt(layer: int) -> int:
    """Return the token salt of attention layer ``layer``."""
    return mod(layer * 41 + 23, 256)


def initial_hash(layer: int) -> int:
    """Return the hash of a cold recurrent layer."""
    return mod(layer * 101 + 7, HASH_MOD)


def recurrent_term(token: int, position: int, layer: int) -> int:
    """Return the hash increment of one token in one recurrent layer."""
    return mod(position_weight(position) * (token + recurrent_salt(layer)), HASH_MOD)


def attention_term(token: int, position: int, layer: int) -> int:
    """Return the digest increment of one cached key in one attention layer."""
    return mod(attention_weight(position) * (token + attention_salt(layer)), HASH_MOD)


def hash_multiplier(layer: int) -> int:
    """Return the odd output multiplier of a layer hash."""
    return 2 * layer + 3


def window_multiplier(layer: int, state: int, tap: int) -> int:
    """Return the odd output multiplier of one convolution window tap."""
    return 2 * mod(layer * 7 + state * 5 + tap * 3, 64) + 1


def digest_multiplier(layer: int) -> int:
    """Return the odd output multiplier of an attention digest."""
    return 2 * mod(layer * 5, 64) + 1


def fold_output(mix: int) -> int:
    """Map a 12-bit mix to an output token in ``[128, 256)``."""
    y = mod(mix, HASH_MOD)
    return OUTPUT_TOKEN_BASE + mod(
        y + (y // OUTPUT_TOKEN_RANGE) * 37, OUTPUT_TOKEN_RANGE
    )


@dataclass(frozen=True)
class StateSpec:
    """One state tensor of a recurrent layer, with its global shape.

    Attributes:
        name: Unique name in the layer.
        kind: ``"conv"`` or ``"hash"``. A convolution state is a bfloat16
            ``(channels, window)`` tensor that holds the last input tokens, as
            the vLLM convolution state does. A hash state is a float32 tensor
            that holds the layer hash, with a salt pattern over each element.
        shape: Global (unsharded) shape.
        dtype: ``"bfloat16"`` for a convolution state, ``"float32"`` for a
            hash state.
        tp_dim: Dimension that tensor parallelism splits, or ``None`` for a
            replicated state.
        tp_pieces: For a ``tp_dim`` that joins sharded pieces, such as the q,
            k and v channels of a fused convolution, the global width of each
            piece. Tensor parallelism splits each piece across the ranks
            separately.
    """

    name: str
    kind: str
    shape: tuple[int, ...]
    dtype: str
    tp_dim: int | None = None
    tp_pieces: tuple[int, ...] | None = None

    @property
    def window(self) -> int:
        """Return the window length of a convolution state."""
        return self.shape[1]

    def local_shape(self, tp_size: int) -> tuple[int, ...]:
        """Return the shape on one of ``tp_size`` ranks."""
        if self.tp_dim is None or tp_size == 1:
            return self.shape
        shape = list(self.shape)
        shape[self.tp_dim] //= tp_size
        return tuple(shape)


@dataclass(frozen=True)
class HybridSpec:
    """The layer structure of the synthetic hybrid model.

    Attributes:
        layers: One entry per decoder layer: ``"A"`` for attention or ``"R"``
            for recurrent.
        states: The state tensors of each recurrent layer.
        prefill_checkpoint_alignment: The token alignment of the recurrent
            prefill checkpoints.
        num_kv_heads: Global attention KV heads. Each attention layer keeps one
            key vector per token and no value vector (MLA-like latent cache).
        head_dim: Size of the latent vector.
        hidden_size: Hidden size, which holds the per-token state for an MTP
            draft.
        vocab_size: Vocabulary size.
        wrong_draft_period: An MTP draft proposes a wrong token when the true
            token ``t`` at position ``q`` has ``(t + 3 q) mod period == 0``.
            Zero makes all drafts correct.
        name: Name of the layout, for logs.
    """

    layers: tuple[str, ...]
    states: tuple[StateSpec, ...]
    prefill_checkpoint_alignment: int = 32
    num_kv_heads: int = 1
    head_dim: int = 8
    hidden_size: int = 128
    vocab_size: int = 256
    wrong_draft_period: int = 8
    name: str = "synthetic_hybrid"

    @property
    def recurrent_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layers) if kind == RECURRENT)

    @property
    def attention_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layers) if kind == ATTENTION)

    def hidden_fields(self) -> int:
        """Return the hidden-state entries that encode the state of one token."""
        count = 4  # position low, middle and high byte, poison
        windows = sum(state.window for state in self.states if state.kind == "conv")
        count += len(self.recurrent_layers) * (2 + windows)  # hash low, high
        count += 2 * len(self.attention_layers)
        return count

    @classmethod
    def from_config(cls, config: Mapping | str | os.PathLike) -> HybridSpec:
        """Build the spec from a ``config.json`` dict, file, or directory.

        Raises:
            ValueError: If the configuration is incomplete or cannot be exact.
        """
        if isinstance(config, (str, os.PathLike)):
            path = os.fspath(config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as handle:
                config = json.load(handle)
        if hasattr(config, "to_dict"):
            config = config.to_dict()
        synthetic = config.get("synthetic_hybrid")
        if not isinstance(synthetic, Mapping):
            raise ValueError(
                "The config has no synthetic_hybrid section. Use a synthetic "
                "hybrid config directory."
            )
        num_layers = int(config["num_hidden_layers"])
        pattern = str(synthetic["layer_pattern"]).replace(" ", "")
        if not pattern or num_layers % len(pattern):
            raise ValueError(
                f"The layer pattern {pattern!r} does not tile {num_layers} "
                "layers. Use a pattern whose length divides num_hidden_layers."
            )
        recurrent = synthetic["recurrent"]
        states = tuple(
            StateSpec(
                name=state["name"],
                kind=state["kind"],
                shape=tuple(int(d) for d in state["shape"]),
                dtype=state["dtype"],
                tp_dim=state.get("tp_dim"),
                tp_pieces=(
                    tuple(int(p) for p in state["tp_pieces"])
                    if state.get("tp_pieces") is not None
                    else None
                ),
            )
            for state in recurrent["states"]
        )
        spec = cls(
            layers=tuple(pattern * (num_layers // len(pattern))),
            states=states,
            prefill_checkpoint_alignment=int(
                recurrent.get("prefill_checkpoint_alignment", 32)
            ),
            num_kv_heads=int(config.get("num_key_value_heads", 1)),
            head_dim=int(config.get("head_dim", 8)),
            hidden_size=int(config["hidden_size"]),
            vocab_size=int(config["vocab_size"]),
            wrong_draft_period=int(synthetic.get("wrong_draft_period", 8)),
            name=str(synthetic.get("layout_name", "synthetic_hybrid")),
        )
        spec.validate()
        return spec

    def validate(self, tp_size: int = 1) -> None:
        """Check that each state is exact and splits evenly across ranks.

        Raises:
            ValueError: If a declaration cannot be represented exactly.
        """
        unknown = set(self.layers) - {ATTENTION, RECURRENT}
        if unknown:
            raise ValueError(
                f"The layer pattern uses the unknown layer kinds {unknown}. Use "
                f"{ATTENTION!r} and {RECURRENT!r}."
            )
        if not self.attention_layers or not self.recurrent_layers:
            raise ValueError(
                "A synthetic hybrid model needs recurrent and attention layers."
            )
        period = self.wrong_draft_period
        if period < 0 or (period & (period - 1)):
            raise ValueError("wrong_draft_period must be zero or a power of two.")
        if self.prefill_checkpoint_alignment <= 0:
            raise ValueError("prefill_checkpoint_alignment must be positive.")
        if self.head_dim < 4:
            raise ValueError("The attention head size must be at least 4.")
        if self.vocab_size < OUTPUT_TOKEN_BASE + OUTPUT_TOKEN_RANGE:
            raise ValueError("The vocabulary must hold token IDs up to 255.")
        if not any(state.kind == "hash" for state in self.states):
            raise ValueError(
                "The recurrent layer has no hash state. Add one, so that the "
                "layer hash is stored."
            )
        names = [state.name for state in self.states]
        if len(set(names)) != len(names):
            raise ValueError("The recurrent layer repeats a state name.")
        for state in self.states:
            _validate_state(state, tp_size)
        if self.hidden_size < self.hidden_fields():
            raise ValueError(
                f"hidden_size={self.hidden_size} cannot hold the "
                f"{self.hidden_fields()} per-token state entries. Increase it."
            )


def _validate_state(state: StateSpec, tp_size: int) -> None:
    if state.kind not in _STATE_DTYPES:
        raise ValueError(f"{state.name}: kind must be one of {set(_STATE_DTYPES)}.")
    if state.dtype != _STATE_DTYPES[state.kind]:
        raise ValueError(
            f"{state.name}: a {state.kind} state has dtype "
            f"{_STATE_DTYPES[state.kind]}. Change the dtype."
        )
    if any(d <= 0 for d in state.shape):
        raise ValueError(f"{state.name}: shape must be positive.")
    if state.kind == "conv" and len(state.shape) != 2:
        raise ValueError(
            f"{state.name}: a conv state has the shape (channels, window)."
        )
    if state.tp_dim is not None:
        if state.kind == "conv" and state.tp_dim != 0:
            raise ValueError(f"{state.name}: split the channels, not the window.")
        width = state.shape[state.tp_dim]
        pieces = state.tp_pieces or (width,)
        if sum(pieces) != width:
            raise ValueError(f"{state.name}: tp_pieces {pieces} do not sum to {width}.")
        if any(piece % tp_size for piece in pieces):
            raise ValueError(
                f"{state.name}: tensor-parallel size {tp_size} does not "
                f"divide the pieces {pieces}."
            )
    if math.prod(state.shape) >= 2**24:
        raise ValueError(f"{state.name}: the state is too large to index.")


# ---------------------------------------------------------------------------
# Token-level state machine.
# ---------------------------------------------------------------------------


@dataclass
class ModelState:
    """The state of one request after some tokens."""

    hashes: dict[int, int]
    windows: dict[tuple[int, int], list[int]]
    digests: dict[int, int]
    poison: bool = False
    num_tokens: int = 0

    def copy(self) -> ModelState:
        return ModelState(
            hashes=dict(self.hashes),
            windows={key: list(value) for key, value in self.windows.items()},
            digests=dict(self.digests),
            poison=self.poison,
            num_tokens=self.num_tokens,
        )


def initial_state(spec: HybridSpec) -> ModelState:
    """Return the state before the first token of a request."""
    hashes = {layer: initial_hash(layer) for layer in spec.recurrent_layers}
    windows = {
        (layer, index): [PAD_TOKEN] * state.window
        for layer in spec.recurrent_layers
        for index, state in enumerate(spec.states)
        if state.kind == "conv"
    }
    digests = {layer: 0 for layer in spec.attention_layers}
    return ModelState(hashes=hashes, windows=windows, digests=digests)


def advance(
    spec: HybridSpec, state: ModelState, token: int, position: int
) -> ModelState:
    """Return the state after ``token`` at ``position``."""
    if not 0 <= position <= MAX_POSITIONS:
        raise ValueError(f"Position {position} is outside 0 to {MAX_POSITIONS}.")
    if not 0 <= token < 256:
        raise ValueError(f"Token {token} is outside 0 to 255.")
    nxt = state.copy()
    for layer in spec.recurrent_layers:
        nxt.hashes[layer] = mod(
            nxt.hashes[layer] + recurrent_term(token, position, layer), HASH_MOD
        )
    for key, window in nxt.windows.items():
        nxt.windows[key] = (window + [token])[1:]
    for layer in spec.attention_layers:
        nxt.digests[layer] = mod(
            nxt.digests[layer] + attention_term(token, position, layer), HASH_MOD
        )
    nxt.poison = state.poison or token == FAIL_TOKEN
    nxt.num_tokens = state.num_tokens + 1
    return nxt


def output_token(spec: HybridSpec, state: ModelState, position: int) -> int:
    """Return the greedy output after the token at ``position``."""
    if state.poison:
        return FAIL_TOKEN
    mix = 0
    for layer in spec.recurrent_layers:
        mix += mod(state.hashes[layer] * hash_multiplier(layer), HASH_MOD)
        for index, st in enumerate(spec.states):
            if st.kind != "conv":
                continue
            for tap, token in enumerate(state.windows[(layer, index)]):
                mix += mod(token * window_multiplier(layer, index, tap), HASH_MOD)
    for layer in spec.attention_layers:
        mix += mod(state.digests[layer] * digest_multiplier(layer), HASH_MOD)
    mix += mod(position * 13, HASH_MOD)
    return fold_output(mix)


def wrong_draft(spec: HybridSpec, position: int, token: int) -> bool:
    """Return whether the MTP draft of true ``token`` at ``position`` is wrong.

    The rule depends on the token, so it applies to about one draft in
    ``wrong_draft_period`` for each draft width.
    """
    period = spec.wrong_draft_period
    return period > 0 and mod(token + 3 * position, period) == 0


def wrong_token(token: int) -> int:
    """Return a normal output token that is different from ``token``."""
    return OUTPUT_TOKEN_BASE + mod(token - OUTPUT_TOKEN_BASE + 1, OUTPUT_TOKEN_RANGE)


def _as_spec(config) -> HybridSpec:
    return config if isinstance(config, HybridSpec) else HybridSpec.from_config(config)


def expected_continuation(config, prompt_ids: Sequence[int], n: int) -> list[int]:
    """Return the exact greedy continuation of ``prompt_ids``.

    Args:
        config: A :class:`HybridSpec`, a ``config.json`` dict, or a config
            file or directory.
        prompt_ids: Prompt token IDs, each in ``[0, 256)``.
        n: Number of tokens to generate.

    Returns:
        ``n`` token IDs. A run that serves the model correctly returns exactly
        these tokens, for all batching, chunking, caching, preemption and
        speculative decoding.

    Example:
        >>> spec = HybridSpec(
        ...     layers=("R", "A"),
        ...     states=(StateSpec("h", "hash", (2,), "float32"),),
        ... )
        >>> expected_continuation(spec, [9], 2) == expected_continuation(spec, [9], 3)[:2]
        True
    """
    spec = _as_spec(config)
    if not prompt_ids:
        raise ValueError("The prompt is empty. Give at least one token.")
    state = initial_state(spec)
    for position, token in enumerate(prompt_ids):
        state = advance(spec, state, int(token), position)
    out: list[int] = []
    position = len(prompt_ids) - 1
    for _ in range(n):
        token = output_token(spec, state, position)
        out.append(token)
        position += 1
        state = advance(spec, state, token, position)
    return out


def expected_drafts(config, history: Sequence[int], k: int) -> list[int]:
    """Return the ``k`` MTP drafts that the draft proposes after ``history``.

    ``history`` holds each token up to and including the bonus token, which
    the draft reads. The drafts follow the true continuation, but at a position
    where :func:`wrong_draft` applies, the draft is wrong. The next drafts
    continue from the wrong token.
    """
    spec = _as_spec(config)
    state = initial_state(spec)
    for position, token in enumerate(history):
        state = advance(spec, state, int(token), position)
    position = len(history) - 1
    drafts = []
    for _ in range(k):
        token = output_token(spec, state, position)
        if token != FAIL_TOKEN and wrong_draft(spec, position + 1, token):
            token = wrong_token(token)
        drafts.append(token)
        position += 1
        state = advance(spec, state, token, position)
    return drafts
