# SPDX-License-Identifier: Apache-2.0
"""Placement of the PLE n-gram table below TP 32: on the device when this rank's share fits, else on the host.

``QWEN4_EXP_PLE_DEVICE`` (read at import):

  unset / "auto"   on the device when the table bytes per rank are at most 2.5 GiB (``DEVICE_MAX_BYTES``), else on
                   the host
  "1"              on the device
  "0"              on the host (the placement of earlier versions)
  anything else    ValueError

TP >= 32 is not affected: the table is always on the device there. Device placement is the TP 32 path: the table is a
model parameter row-sharded over TP (``Qwen4ExpNGramEmbedding``, ``padded_vocab_size // tp`` rows per rank), looked
up in the graph and all-reduced. Host placement is ``ple_host.enable``: the table stays in host memory and every step
has a graph break for the row gather (``v2._host_ple_rows``), with the device idle until the rows are back.

The bytes per rank come from the config: the padded rows of each PLE layer's table // tp, x the row width
(``ple_embed_dim // ngram_heads``), x the element bytes of the checkpoint table (1 for an FP8 checkpoint, whose table
stays as e4m3fn bytes, else the model dtype). FP8 checkpoints at TP 8:

  Qwen4-35B-A3B        19.07 GiB in total -> 2.38 GiB per rank: device (decode step 6-7 ms, 16-20 %, shorter)
  Qwen3.8-Flash-Next   47.68 GiB in total -> 5.96 GiB per rank: host (does not fit next to the weights and KV cache)

``model_bf16.Qwen4ExpForCausalLM.__init__`` calls :func:`place` below TP 32; it logs one line with the decision.
"""

from __future__ import annotations

import logging
import os

ENV = "QWEN4_EXP_PLE_DEVICE"
VALUE = os.environ.get(ENV, "auto").strip()
DEVICE_MAX_BYTES = int(2.5 * 2**30)
_MODES = {"": "auto", "auto": "auto", "1": "device", "0": "host"}
_log = logging.getLogger(__name__)


def mode(value: str | None = None) -> str:
    """"auto" | "device" | "host" for a switch value; raises ValueError on any other value."""
    v = VALUE if value is None else value.strip()
    if v not in _MODES:
        raise ValueError(f"{ENV}={v!r}: use auto (the default), 1 (device) or 0 (host)")
    return _MODES[v]


def table_bytes_per_rank(config, tp: int) -> int:
    """Bytes of this rank's share of the PLE n-gram tables (all PLE layers), as the device placement allocates them."""
    from .ngram import build_ngram_layout

    rows = 0
    for i, _layer_idx in enumerate(config.ple_layer_indices):
        lay = build_ngram_layout(
            config.vocab_size,
            config.ngram_size,
            config.heads_per_ngram,
            config.ngram_vocab_size_base,
            config.make_ngram_vocab_size_divisible_by,
            config.eos_token_id,
            ple_layer_index=i,
            seed=config.seed,
        )
        rows += lay.padded_vocab_size // tp
    elem = 1 if config.fp8_block_size is not None else config.torch_dtype.itemsize
    return rows * (config.ple_embed_dim // config.ngram_heads) * elem


def decide(config, tp: int, value: str | None = None) -> tuple[str, int, str]:
    """(placement "device" | "host", bytes per rank, mode)."""
    m = mode(value)
    nbytes = table_bytes_per_rank(config, tp)
    if tp >= 32 or m == "device":
        return "device", nbytes, m
    if m == "host":
        return "host", nbytes, m
    return ("device" if nbytes <= DEVICE_MAX_BYTES else "host"), nbytes, m


def place(model, config, tp: int, value: str | None = None) -> str:
    """Apply the placement to a constructed (not yet loaded) model: ``ple_host.enable(model)`` for the host."""
    where, nbytes, m = decide(config, tp, value)
    _log.warning("ple_device: PLE n-gram table on the %s (mode %s, %.2f GiB per rank at TP %d, device limit %.2f GiB, "
                 "pid=%d)", where, m, nbytes / 2**30, tp, DEVICE_MAX_BYTES / 2**30, os.getpid())
    if where == "host":
        from . import ple_host

        ple_host.enable(model)
    return where


def install() -> bool:
    """Nothing to patch (model_bf16 calls :func:`place`); checks the switch value at registration."""
    return mode() != "host"
