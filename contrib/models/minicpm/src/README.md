# MiniCPM (`MiniCPMForCausalLM`)

This directory holds the native (`neuron_native`) implementation of MiniCPM
for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`openbmb/MiniCPM-2B-sft-bf16` (revision
`4ec16344ac13e6ef5010aeecaa533369ac8eb53c`).

MiniCPM is a dense, text-only decoder with the Llama layout and the Llama
checkpoint tensor names, plus three scale factors. `model.py` follows the
structure of the plugin's Qwen3 model (`vllm_neuron/model/qwen3/model.py` in
vLLM Neuron 0.32.0.1.3.0) with the BF16 and TP code only. `config.py` reads
the MiniCPM config, `factory.py` refuses the settings that the code does not
implement, and `bin_checkpoint.py` loads the checkpoint's `.bin` weights.

## Architecture

| Item | Value (MiniCPM-2B-sft-bf16) |
|---|---|
| Registry name | `MiniCPMForCausalLM` |
| Decoder layers | 40 |
| Hidden size | 2304 |
| Attention | MHA, 36 heads (36 KV heads), head dimension 64 (`hidden_size // num_attention_heads`), no bias |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 5760, no bias |
| Normalization | RMSNorm (eps 1e-5): variance in FP32, cast to BF16, then times the weight |
| Position embedding | RoPE, theta 10,000, no scaling, 4096 positions |
| Scale factors | Embeddings times `scale_emb` (12); each residual branch times `scale_depth / sqrt(num_hidden_layers)` (1.4 / sqrt(40)); final hidden states divided by `hidden_size / dim_model_base` (2304 / 256 = 9) before the LM head |
| Vocabulary | 122753, LM head tied to the embedding |
| Dtype | BF16 (one `pytorch_model.bin`, about 5.4 GB) |

## Differences from the Qwen3 model

- No QK-norm. The three MiniCPM scale factors are applied in
  `MiniCPMModel.forward`, `MiniCPMDecoderLayer.forward` and
  `MiniCPMForCausalLM.forward`.
- MHA: with 36 KV heads, each rank at TP 2 holds 18 KV heads. Decode reads
  the 4D KV cache through a per-head block table
  (`build_per_head_block_table`) on the NKI path, and writes the new K/V with
  `scatter_new_kv`, both from `vllm_neuron.model.kv_cache`.
- No sequence parallelism: every rank holds all tokens, and attention and the
  MLP end in an all-reduce.
- Tied, padded LM head. 122753 does not divide by the TP size, so the
  embedding and the LM head are padded to `ceil(V / TP) * TP` rows with zero
  rows. The pad logits are set to the dtype minimum before on-device sampling,
  and the returned logits are cut back to 122753 columns.
- The NKI o_proj kernel takes at most 17 heads (`MAX_VALIDATED_N_SIZE` of
  `vllm_neuron/functional/attention/o_proj.py`). At TP 2 a rank has 18 heads,
  so the prefill o_proj runs as 2 kernel calls of 9 heads. The two partial
  outputs are added in FP32, the accumulation dtype of one matmul, and the sum
  is rounded to BF16 once.
- BF16 only. The factory refuses quantization, the FP8 KV cache, data
  parallelism, decode context parallelism and the MiniCPM-MoE configs.
- `config.py` reads a transformers 5 config (`rope_parameters`, `dtype`)
  through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`.

Every block computes in BF16, on the NKI kernels and on their torch
fallbacks. The RoPE angles are computed in FP32, and the kernels get the
tables in BF16.

## Checkpoint loading (`bin_checkpoint.py`)

The checkpoint has one `pytorch_model.bin` and no `.safetensors` file. The
plugin's `SafetensorsCheckpoint` (`vllm_neuron/utils/checkpoints.py`) reads
only safetensors, so `bin_checkpoint.py` adds `TorchBinCheckpoint`, a loader
with the same `load_sharded` / `load_sharded_pipelined` interface for
`pytorch_model*.bin` files, and `open_checkpoint`, which picks
`SafetensorsCheckpoint` when the checkpoint has safetensors files and
`TorchBinCheckpoint` otherwise. The file is new code, not a copy of the
plugin module: it maps each file with `torch.load(mmap=True,
weights_only=True)` and passes each tensor to the plugin's per-parameter
weight loaders through `SliceView`, so each rank reads only its shard. For a
Hub model id it downloads the files at the engine's `--revision`.

## KV cache

- The KV cache is BF16. The factory refuses an FP8 KV cache.
- Prefill writes K/V into the paged cache through `paged_slot_indices`, so a
  padding slot (-1) goes to the null block.
- With segmented prefill (`kv_segment_size_buckets` set), each prefill step
  attends to the earlier steps of its prompt through the cache
  (`NF.segmented_attention`). Without it, a prefill step attends only to its
  own tokens (`NF.flash_attention`), so the factory refuses a configuration
  where a prompt can prefill in more than one step (`max_num_batched_tokens <
  max_model_len`).
- Decode builds the causal mask with `NF.gen_attention_decode_mask`, runs
  `NF.attention_decode` without the in-kernel cache update, and writes the new
  K/V with `scatter_new_kv` (or, with one KV head per rank, an `index_put_`
  at the `paged_slot_indices` coordinates). Both map padding slots through
  `paged_slot_indices`.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP sizes that divide the 36 heads and the 5760 MLP columns and give an even head count per rank: TP 1, 2, 3, 6, 9 and 18. TP 2 at LNC 1 ran on Trn2 (integration test and serve smoke) and runs in the CPU unit tests; the CPU unit tests only build the layers at the other sizes. |
| Context length | 4096 positions in the checkpoint. Logits are validated at a 2048-token model length on 7- and 12-token prompts plus 16 decode tokens. The long-prompt serve smoke ran a 1,448-token prompt with 512 generated tokens and checks token counts only. Logit accuracy at longer contexts and other model lengths is untested. |
| Single-step prefill (segmented prefill off) | The integration test and serve path: each prompt prefills in one step, padded to the 2048-token prefill bucket. |
| Chunked prefill with segmented prefill | CPU unit tests only (NKI kernels in the simulator and torch fallbacks). |
| On-device sampling | Greedy (`all_greedy`) in the integration test and the serve smoke. Other sampling settings are untested. |
| Batch size | Batch 1 and 4 in the integration test, with the same prompt in every row. The serve smoke also ran one request with three different prompts (text output only, no logit check). |
| Quantization, FP8 KV cache | Not supported; the factory refuses them. |
| RoPE scaling | Not supported; the factory refuses a RoPE type other than `default`. |
| MiniCPM-MoE checkpoints | Not supported; the factory refuses `num_experts`. |
| Prefix caching | Untested; every run has it off. |
| Prompt embeddings | Untested. The forward merges `inputs_embeds` through `NF.merge_prompt_embeds`. |
| Speculative decoding | Untested. The forward keeps the plugin's rejection-sampling step. |
| LoRA, pipeline parallelism | Not supported. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback, unless the NKI
simulator is on (`NKI_SIMULATOR=1`).

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with RoPE | `NF.qkv_proj` |
| Prefill | Causal attention, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection (2 calls of 9 heads at TP 2) | `NF.o_proj` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Decode | QKV, RoPE, attention, output projection | `NF.attention_decode` |
| Prefill and decode | MLP | `NF.mlp` |

At TP 2 the fused QKV width of a rank is 3456 and the MLP of a rank has 2880
intermediate columns, which the prefill QKV and MLP kernels accept. At TP 1
the QKV width (6912) and the MLP width (5760) are above those kernel limits,
so `NF.qkv_proj` and `NF.mlp` would take their torch fallbacks for prefill.
