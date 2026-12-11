# SPDX-License-Identifier: Apache-2.0
"""NKI kernels used by the Gemma 4 contrib model that are not in the installed nkilib.

``nkilib_d256/`` holds vendored, patched copies of two nkilib 2.34 decode attention kernels (head_dim 256);
``swa_decode.py`` is the sliding-window decode attention the model calls (``GEMMA4_D256_DECODE``, on by default);
``decode.py`` is an unused sketch of a fused-QKV wrapper. See ``README.md`` for provenance and licensing.
Importing this package does not import the kernels; import ``decode`` (it needs ``nki``/``nkilib``).
"""
