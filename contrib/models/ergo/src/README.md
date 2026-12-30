# Ergo on Neuron: implementation notes

| File | Content |
|---|---|
| `plugin.py` | `vllm.general_plugins` entry point: registers `ErgoHFConfig` and the factory |
| `hf_config.py` | transformers config class for `model_type` `ergo` |
| `config.py` | `ErgoNeuronConfig`, the fields the model reads |
| `factory.py` | `ErgoForCausalLM`: config and engine checks, registry stubs, `from_configs` |
| `model.py` | The model |

## Base

The attention follows `vllm_neuron/model/qwen3/model.py` (dense TP, pre-RoPE
QK-norm kernels). Ergo-specific parts:

- **Interleaved RoPE.** The kernels apply half-split (rotate_half) RoPE. The
  loader permutes the `head_dim` of the Q and K weights and of the q/k norm
  weights with `[0, 2, ..., D-2, 1, 3, ..., D-1]`, which makes the two equal.
  The index tensor is created on the CPU: the model is built under
  `torch.device("meta")`, and a meta index captured by the loader closures
  turned the permuted weights into NaN.
- **Global layers** (`(i + 1) % 4 == 0`) pass `cos = 1, sin = 0` to the same
  kernels (no RoPE) and have no sliding window. Local layers use the
  512-token window.
- **Residual stream** in FP32, with sandwich norms and the learned residual
  mix `sigmoid(s) * branch + rc(s) * residual`.

## MoE

`NF.moe_cte` / `NF.moe_block_tkg` apply the affinity-weighted sum inside the
kernel and have no hook for Ergo's per-expert output RMSNorm, which comes
before the weighted sum; the decode kernel also does not take non-gated
ReLU^2. The MoE is therefore written in torch:

- The router (FP32, replicated) computes sigmoid scores, selects the top 8 by
  score + bias with an iterative argmax (`torch.topk` lowers to a sort that
  Trn2 does not support), renormalizes and scales.
- Expert parallelism runs over the TP group: each of the 64 ranks holds 4 of
  the 256 experts. Each rank runs its 4 experts on all tokens, applies the
  per-expert output norm and weights the outputs with its slice of the
  affinities. The shared expert is TP-sharded on its intermediate dimension.
- One collective (all-reduce in decode, reduce-scatter in prefill) sums the
  packed `[routed | shared]` partials; the shared expert output norm is
  applied after it.

## MXFP8 weights

The expert weights stay in HBM as `float8_e4m3fn` with a `uint8` UE8M0 scale
per 32 values along K and are dequantized to BF16 in the graph each step.
The load-time transform for Trn2 (halve every value, scale + 1) is described
in the top-level `README.md`.

## KV cache

8 KV heads over 64 ranks: each rank holds one KV head, so each KV head is
replicated on 8 ranks. BF16 and FP8 (e4m3, scale 1) are supported.
