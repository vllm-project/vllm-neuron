# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernels of the Molmo text decoder.

``attention_tkg_qkv_in`` is the decode attention kernel on a precomputed Q, K
and V. ``decode_attention.attention_decode_qkv_in`` calls it on a Neuron
device; its torch reference is in ``decode_attention.py``. The module imports
``nki`` and ``nkilib`` on first use, so that importing this package off-device
does not need them.
"""

__all__ = ["attention_tkg_qkv_in"]


def __getattr__(name: str):
    if name == "attention_tkg_qkv_in":
        from .attention_tkg_qkv_in import attention_tkg_qkv_in

        return attention_tkg_qkv_in
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
