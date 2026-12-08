# qwen4_exp (Qwen3.8-Flash-Next, hybrid linear / sparse attention MoE, text path)

vllm-neuron model implementation for `Qwen/Qwen3.8-Flash-Next` and its FP8 release (`model_type: qwen4_exp`,
architecture `Qwen4ExpForConditionalGeneration`, served on its text path; `Qwen4ExpMTP` is the MTP draft). The
model is a 48-layer hybrid decoder: gated DeltaNet ×3, then gated full attention with a block indexer ×1, repeated
12 times. Every layer has a 512-expert MoE. The model also has a 4-stream hyper-connection residual, an n-gram
per-layer embedding (PLE) and one MTP layer. The package runs on Model Runner V2.

The package also serves `Qwen/Qwen4-35B-A3B-FP8` (`model_type: qwen4_moe`, architecture
`Qwen4MoeForConditionalGeneration`): the same architecture with other sizes (40 layers, hidden size 2,048, 16
attention heads, 256 experts). Every size comes from the config, so the model code is the same.

## Module structure

| File | Purpose |
|------|---------|
| `__init__.py` | Package exports and `register()` (the `vllm.general_plugins` entry point). |
| `config.py` | HF → model config (layer pattern, DeltaNet / attention / indexer / MoE / hyper-connection / n-gram dimensions) and FP8 checkpoint detection. |
| `factory.py` | The registered model classes and the vLLM class hooks of the hybrid model. |
| `layers.py` | The model math, single rank, in PyTorch (also the CPU path), and the NKI kernel paths (each with its PyTorch fallback). |
| `model_bf16.py` | The decoder, the LM head, the weight loader (BF16 and FP8 checkpoints) and the options that the tensor-parallel degree selects at model construction. |
| `v2.py` | The Model Runner V2 interface: the KV / recurrent state cache specs, the state reads and writes, the forward of a runner step, and the MTP verify forward. |
| `mtp.py` | The MTP draft model (`Qwen4ExpMTP`): the checkpoint's one MTP layer on the hyper-connection streams. |
| `ngram.py` / `ngram_device.py` | The n-gram hash constants of each PLE layer, and the n-gram ids in the graph (int32 only, exact also where an engine computes in fp32). |
| `parallel.py` | The TP / EP layout over one TP group: attention and DeltaNet in attention groups of up to 8 ranks, experts and vocabulary rows over all ranks. |
| `ple_host.py` | The n-gram table in host memory below TP 32 (at TP 32 it is a row-sharded model parameter). |
| `platform_compat.py` | Every runtime change of vLLM / vllm-neuron objects that the model needs until the core has them. Each change checks its target first and raises a clear error for another vllm-neuron version. |
| `prefill_ctx.py` | The bucket choice of the prefill context buckets for long context (opt-in, `max_model_len > 32,768`). The runner / worker wrappers are in `platform_compat.py`. |
| `state_layout.py` | Copies of private page-layout helpers of `vllm_neuron.functional.recurrent_state` (the state kernels use them). |
| `qwen4_moe.py` | The config classes of Qwen4-35B-A3B (`model_type: qwen4_moe`), which uses the same model code. |
| `kernels/` | The model's NKI kernels. |
