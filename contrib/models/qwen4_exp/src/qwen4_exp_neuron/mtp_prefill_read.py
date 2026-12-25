# SPDX-License-Identifier: Apache-2.0
"""MTP: the prefill graph takes its recurrent READ fields (read page, read-valid, cold) from the host.

Without MTP the prefill uses the host metadata (``resolve_recurrent_metadata``: cold = computed == 0 from the
scheduler count, read page = the block of the last computed token). With MTP, ``verify_adapter`` replaces them in the
prefill graph too by ``with_recurrent_read_page`` (device ``num_computed_tokens[slot]`` / ``read_pages_by_slot[slot]``).
For a prefill row the host values are correct by construction (no verify step runs between a request's prefill
chunks, so the host knows the accepted page), so this module keeps them. The write side (aligned write pages and
write-valid of the device helper) is unchanged.

On by default; ``QWEN4_EXP_MTP_PREFILL_READ=0`` turns it off (read at import). ``install()`` rebinds
``vllm_neuron.vllm.worker.v2.spec_decode.verify_adapter.with_recurrent_read_page`` with a dispatcher: the verify path
(``num_draft`` given) calls the original and gets its result object unchanged; the dispatcher creates no tensor op,
so the verify / draft graphs keep their ops. The prefill graphs take their read fields from graph inputs (the
device-derived read tensors become dead code). No Python state is written in traced code.
"""

from __future__ import annotations

import os

ENABLED = os.environ.get("QWEN4_EXP_MTP_PREFILL_READ", "1") != "0"
_KEYS = ("recurrent_state_read_page_ids", "recurrent_state_read_valid", "recurrent_state_cold")
_ORIG: dict = {}


def make_dispatcher(orig):
    def with_recurrent_read_page(metadata, read_pages_by_slot, num_computed_tokens, row_to_slot, slot_active_row,
                                 num_draft=None):
        out = orig(metadata, read_pages_by_slot, num_computed_tokens, row_to_slot, slot_active_row, num_draft)
        if num_draft is not None:
            return out
        if all(k in metadata for k in _KEYS):
            out = dict(out)
            for k in _KEYS:
                out[k] = metadata[k]
        return out

    with_recurrent_read_page._qwen4_exp_prefill_read = True
    return with_recurrent_read_page


def install() -> bool:
    """Rebind ``verify_adapter.with_recurrent_read_page`` when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    from vllm_neuron.vllm.worker.v2.spec_decode import verify_adapter as VA

    if not getattr(VA.with_recurrent_read_page, "_qwen4_exp_prefill_read", False):
        _ORIG["fn"] = VA.with_recurrent_read_page
        VA.with_recurrent_read_page = make_dispatcher(VA.with_recurrent_read_page)
    return True
