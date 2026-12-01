# StarCoder2: architecture and feature status

This card describes the implementation in this folder. Everything in it comes
from `config.py`, `factory.py`, `model.py` and `mlp_limits.py`, or from the
tests in `../test/`. The model folder's `README.md` has the usage, the test
commands and the validation report.

## Architecture

`Starcoder2ForCausalLM` (bigcode/starcoder2-3b) is a dense grouped-query
decoder with three differences from Llama:

- LayerNorm with a weight and a bias (`norm_epsilon`), in place of RMSNorm.
- A non-gated MLP, `c_proj(gelu_tanh(c_fc(x) + b_fc)) + b_proj`.
- A bias on Q, K, V, O, `c_fc` and `c_proj` (`use_bias`).

The config dataclass defaults are the 3B geometry (30 layers, hidden size
3072, intermediate size 12288, 24 query heads and 2 KV heads of head size 128,
vocabulary 49152, `rope_theta` 999999.44, tied embeddings), and `from_configs`
overwrites them from the checkpoint's `config.json`. `hoist_rope_parameters`
from `vllm_neuron.model.config_utils` reads `rope_theta` out of the
transformers 5 `rope_parameters` field. The checkpoint stores FP32 weights;
the compute dtype is always BF16, and the loader casts each tensor.

| File | Contents |
| --- | --- |
| `config.py` | `Starcoder2Config` dataclass and `from_configs`. |
| `factory.py` | The `Starcoder2ForCausalLM` factory that vLLM builds. It validates the HF config and the engine config, then builds the implementation. |
| `model.py` | The fused QKV bias loader, LayerNorm, rotary embedding, attention (prefill, segmented prefill, decode), MLP, decoder layer, backbone, and the `ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `mlp_limits.py` | `max_cte_intermediate_size()`: the largest intermediate size (4,096) that one prefill call of `NF.mlp` takes with a bias. `vllm_neuron/functional/mlp.py` checks this bound in `_cte_i_tiles_fit` but exports no function for it, so this file computes it from that module's two PSUM constants. `test_max_cte_intermediate_size` checks it against `_cte_i_tiles_fit`. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

Attention shards the heads across the tensor-parallel ranks; with fewer KV
heads than ranks, each KV head is replicated (TP 4: 6 query heads and 1 KV
head per rank, 2 ranks per KV head). The row-parallel biases (O and `c_proj`)
are divided by the TP size at load time, because each rank adds its part
before the reduction. Prefill is sequence-parallel: each rank takes a slice of
the prompt, so a prefill bucket must be a multiple of the TP size and larger
than it.

- **Prefill** runs `NF.qkv_proj` with the fused bias, RoPE, a KV cache write,
  then `NF.flash_attention` over the tokens of the step, or
  `NF.segmented_attention` over the cache when segmented prefill is on. The
  KV write derives the block and the position of each slot with
  `paged_slot_indices` from `vllm_neuron.model.kv_cache`, so a padding slot
  (`-1`) goes to the null block.
- **Decode** runs the fused `NF.attention_decode` kernel (QKV with bias, RoPE,
  in-kernel KV cache write, attention and O projection with bias), then a TP
  all-reduce.
- **MLP** calls `NF.mlp` with `skip_gate=True` and the GELU tanh activation.
  The intermediate part of a rank is split into the fewest equal chunks of at
  most `max_cte_intermediate_size()`, with one kernel call per chunk; only the
  first call adds the `c_proj` bias, and the partial sums add in FP32. The
  `c_fc` weight is stored chunk-major, `[num_chunks, hidden, chunk]`. TP 4
  has one chunk of 3,072; TP 2 has two chunks of 3,072; TP 1 has three chunks
  of 4,096. When NKI kernels cannot run (CPU mode), `_torch_mlp` computes the
  same arithmetic.
- **Sliding window.** `get_kv_spec` reports full attention
  (`sliding_window_size=None`). The factory refuses a model length above the
  4,096-token window, so every earlier position of a sequence is inside it.

## Feature status

"Device" means that a run on Trn2 with vLLM Neuron 0.32.0.1.3.0 covers it:
the integration test, or the `vllm serve` smokes of the validation report in
`../README.md`. "CPU" means a unit test in `../test/unit/` runs it without
Neuron hardware. "Not run" means the code path exists, but no test runs it.

| Feature | Status |
| --- | --- |
| BF16 compute of the FP32 checkpoint | Device: `test_model_accuracy[1-4096]` and `[4-4096]`. CPU: the tiny end-to-end tests, the checkpoint mapping and shape tests, and the 4-rank CPU load of the checkpoint (`test_full_checkpoint_load[4]`). |
| Tensor parallelism | Device: TP 4 at LNC 1 (both integration cases and the `vllm serve` smokes). CPU: TP 4 end to end; TP 1, 2, 4 and 8 constructed; per-rank weight shapes at TP 4 and TP 2. |
| Context up to 4,096 tokens | Device: two 4,064-token prompts plus 16 decode tokens in both integration cases, and a 3,771-token prompt plus 256 decode tokens in the `vllm serve` long-prompt smoke. |
| Single-step prefill (`NF.flash_attention`) | Device: both integration cases and the `vllm serve` smokes (one 4,096-token prefill bucket). CPU: `test_tp4_logits_match_hf[single_step]`. |
| Chunked prefill with segmented prefill (`NF.segmented_attention`) | CPU only: `test_tp4_logits_match_hf[segmented]` (a 700-token prompt in two 512-token steps). |
| Decode batch 1 and 4 | Device: `[1-4096]` (batch 1) and `[4-4096]` (batch 4). |
| Padding slots in the prefill KV write | CPU: `test_prefill_kv_write_padding_slot`; both tiny end-to-end cases pad a prefill bucket. |
| MLP intermediate chunks (TP 1 and TP 2) | CPU only: `test_torch_mlp_matches_hf`, `test_kernel_mlp_chunks` (with a stand-in for the kernel), and the TP 2 `c_fc` loader in `test_weight_loader_transforms`. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and on-device greedy sampling | Device: the integration test uses both. |
| Registration through the plugin entry point | Device: the `vllm serve` smokes, after `pip install -e`. CPU: `test_registration_contract` calls `register()` from `plugin.py`. |
| Prefix caching | Not run. Every test and command disables it. |
| Speculative decoding | Not run. `forward` returns `rejection_sampler(...)` when it gets `spec_decode_metadata`. |
| Sliding-window attention beyond 4,096 tokens | Not implemented; the factory refuses the model length. |
| Quantization, FP8 KV cache | Not implemented; the factory refuses both. |
| LoRA, prompt embeddings, multimodal input | Not implemented. `forward` refuses `inputs_embeds`. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`Starcoder2ForCausalLM._validate_config` raises `ValueError` for:

- a checkpoint dtype other than FP32 or BF16;
- a `neuron_config` quantization other than none or `"bf16"`;
- a `hidden_act` other than `gelu_pytorch_tanh`, `gelu_new` or `gelu_fast`
  (the GELU tanh approximation);
- `use_bias=False`;
- a RoPE type other than `default`;
- a number of query heads that is not a multiple of the KV heads;
- an FP8 KV cache (`--kv-cache-dtype fp8*`);
- a `max_model_len` above the sliding window;
- a `max_num_batched_tokens` below `max_model_len` while segmented prefill is
  off (the decision of `vllm_neuron.utils.bucket_utils.segmented_prefill_enabled`).

The attention and the MLP constructors raise `ValueError` for a TP size that
does not divide the query heads, the KV heads (or a multiple of them) or the
intermediate size.
