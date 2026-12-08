# SPDX-License-Identifier: Apache-2.0
"""NKI kernels used by the Gemma 4 contrib model that are not in the installed nkilib.

``nkilib_d256/`` holds vendored, patched copies of two nkilib 2.34 decode attention kernels (head_dim 256);
``decode.py`` is the torch-facing wrapper around them. See ``README.md`` for provenance and licensing.
Importing this package does not import the kernels; import ``decode`` (it needs ``nki``/``nkilib``).
"""
