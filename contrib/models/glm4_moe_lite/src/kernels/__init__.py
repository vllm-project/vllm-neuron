# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NKI kernels of the Glm4MoeLite contrib model.

- ``block_kv_decode_attention``: decode attention on the paged KV cache for
  precomputed Q, K and V, on the nkilib ``attention_tkg`` kernel.
- ``router_logits_fp32``: the FP32 router matmul with FP32 accumulation.
"""
