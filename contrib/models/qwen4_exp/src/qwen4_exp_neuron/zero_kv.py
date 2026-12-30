# SPDX-License-Identifier: Apache-2.0
"""Zero the attention K / V caches and the QSA indexer caches once, before the model binds them.

decode tkg (qsa_decode_tkg.py) and verify tkg (qsa_verify_tkg.py) read V rows that the mask drops: attention_tkg
loads every table slot, so a NaN in such a row makes the whole output NaN. The V2 runner already allocates every
attention buffer with torch.zeros (``neuron_model_runner_v2.initialize_kv_cache``); this is a guard that does not
depend on that allocation path. It wraps

  - ``Qwen4ExpForCausalLM.bind_kv_cache`` (called by the runner right after the allocation): zeroes, in place and
    eagerly, the tensors of ``kv_caches[f"layers.{i}.self_attn"]`` (K, V) and ``kv_caches[f"layers.{i}.self_attn.indexer"]``
    of the target's attention layers;
  - ``Qwen4ExpMTP.bind_kv_cache``: the same for the MTP draft layer ``layers.{N}.self_attn`` (+ ``.indexer``). Its
    one-token draft steps run decode tkg too.

No traced graph changes: the zeroing runs eagerly once, before bind_kv_cache and before any trace; the tensors keep
their identity, shape, dtype, strides and storage. Recurrent state views are not touched.

On by default; ``QWEN4_EXP_ZERO_KV=0`` turns it off (read at import).
"""

import logging
import os

ENABLED = os.environ.get("QWEN4_EXP_ZERO_KV", "1") != "0"
logger = logging.getLogger(__name__)


def _zero(kv_caches, names, seen) -> int:
    nbytes = 0
    for key in names:
        for t in kv_caches.get(key, ()):
            if t is None or id(t) in seen:
                continue
            seen.add(id(t))
            t.zero_()
            nbytes += t.numel() * t.element_size()
    return nbytes


def zero_attention_caches(model, kv_caches) -> int:
    """Zero every attention K / V and indexer cache tensor of ``model`` in ``kv_caches``. Returns the bytes zeroed."""
    seen, nbytes = set(), 0
    for i, attn in model._attention_layers():
        name = f"layers.{i}.self_attn"
        nbytes += _zero(kv_caches, (name, name + ".indexer"), seen)
    return nbytes


def zero_draft_caches(mtp, kv_caches) -> int:
    """Zero the MTP draft layer's K / V and indexer cache tensors in ``kv_caches``. Returns the bytes zeroed."""
    name = mtp.attn_layer_name
    return _zero(kv_caches, (name, name + ".indexer"), set())


def _wrap(cls, zero, label: str) -> None:
    orig = cls.bind_kv_cache
    if getattr(orig, "_zero_kv_wrapped", False):
        return

    def bind_kv_cache(self, kv_caches):
        n = zero(self, kv_caches)
        logger.warning("ZERO_KV pid=%d zeroed %.2f GiB of the %s caches", os.getpid(), n / 2**30, label)
        return orig(self, kv_caches)

    bind_kv_cache._zero_kv_wrapped = True
    cls.bind_kv_cache = bind_kv_cache


def install() -> bool:
    """Wrap the target's and the MTP draft's bind_kv_cache when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    from . import model_bf16, mtp

    _wrap(model_bf16.Qwen4ExpForCausalLM, zero_attention_caches, "attention K/V/indexer")
    _wrap(mtp.Qwen4ExpMTP, zero_draft_caches, "MTP draft layer's")
    return True
