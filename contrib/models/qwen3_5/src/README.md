# Qwen3.5 dense text stack (MiniCPM-V-4.6)

BF16 Neuron implementation of the text decoder of `openbmb/MiniCPM-V-4.6`
(`MiniCPMV4_6ForConditionalGeneration`). The `text_config` of the checkpoint
is a `qwen3_5_text` config: a hybrid dense decoder of gated-delta-net (GDN)
linear-attention layers and gated full-attention layers. The model README
(`../README.md`) has the usage, the tests and the validation report.

## Supported inputs

| Modality | Status |
|----------|--------|
| Text | Supported |
| Image | Not supported. The model does not load `model.vision_tower.*` or `model.merger.*` |
| Video | Not supported |

The factory class does not declare a multimodal interface, so vLLM serves the
model as a text-only model. vLLM 0.32 ships its own
`MiniCPMV4_6ForConditionalGeneration`, which takes images and video; with this
folder installed, the Neuron class replaces it.

## Architecture

| Parameter | Value |
|-----------|-------|
| num_hidden_layers | 24 |
| hidden_size | 1024 |
| Layer pattern | 3 GDN layers, then 1 full-attention layer (full attention at layers 3, 7, ..., 23) |
| Full attention | 8 query heads, 2 KV heads, head_dim 256, QK-norm, partial RoPE on 64 of 256 dims (theta 1e7), sigmoid output gate |
| GDN mixer | 16 key heads, 16 value heads, head dim 128, causal conv kernel 4, gated RMSNorm on the output |
| Recurrent state of a GDN layer | conv state (model dtype), delta-rule state (fp32) |
| MLP | dense SiLU MLP, intermediate 3584 |
| Norms | RMSNorm that scales by `1 + weight`, except the GDN output norm |
| vocab_size | 248094, LM head tied to the embedding |
| Weights | BF16 (about 2.6 GB with the vision tower) |

The text stack has a multimodal RoPE. For text tokens the three position
components are equal, so the model applies 1-D RoPE to the 64 rotary dims.

## Recurrent state and KV cache

vLLM marks the model as hybrid (`is_hybrid`), and vLLM Neuron serves a hybrid
model on Model Runner V2, which keeps the recurrent state in its own cache.

- `get_kv_spec` returns a `LayerSpec` for each attention layer and a
  `RecurrentLayerSpec` for each GDN layer, with two states per rank:
  `conv` `[6144 / TP, 3]` in BF16 and `ssm` `[16 / TP, 128, 128]` in fp32
  (`config.gdn_state_layout`). At TP 2 a state page is 18,432 + 524,288 =
  542,720 bytes. The factory gives the platform the same geometry
  (`get_mamba_specs_from_config`), and the platform sets the KV block size so
  that an attention page holds one state page.
- `bind_kv_cache` binds the K/V caches of the attention layers and prepares
  the state pages of the GDN layers with `prepare_mamba_state_cache_access`.
- Each GDN step reads the state page of each request with
  `read_mamba_state_pages` (`recurrent_state_read_page_ids`; a cold request
  reads zeros) and writes the new state with `write_mamba_state_pages`
  (`recurrent_state_write_page_ids`; the null page 0 is not written).
- The attention layers write the new K/V with `paged_slot_indices`, which
  sends a pad slot (-1) to the null block.
- Real tokens are the tokens with a KV slot in a real block of the attention
  group (`slot_mapping > 0`). A pad token gets zero GDN gates, so it does not
  change the state, and a pad decode row keeps its state.
- The prefill of a request is padded to the prefill bucket. The new conv
  state is the last 3 real inputs of the request.
- Prefix caching (`mamba_cache_mode="align"`) and speculative decoding are not
  supported: the GDN layers do not save intermediate state checkpoints.

## Parallelism

- TP: query heads, GDN key and value heads and the MLP intermediate dim are
  sharded; the 2 KV heads are replicated when TP > 2. The attention o_proj,
  the GDN out_proj and the MLP down_proj are row-parallel with an all-reduce.
  The embedding and the LM head are sharded on the vocabulary.
- The LM head reads the embedding weight and shards the vocabulary without
  padding. The TP degree must divide the 8 attention heads, the 16 GDN key
  and value heads, the intermediate dim and the 248,094 vocabulary rows, and
  be a divisor or a multiple of the 2 KV heads. For this checkpoint that
  leaves TP 1 and TP 2; other degrees raise a `ValueError`.

## Kernels

| Layer | Prefill | Decode |
|-------|---------|--------|
| Full attention (head_dim 256) | `NF.qkv_proj` (q, gate, k, v), torch path of `NF.flash_attention` over the paged context with per-query bounds, `NF.o_proj` | the same |
| GDN mixer | `NF.qkv_proj` (qkv, z, b, a), `gdn_conv1d`, `gdn_prefill` (gdn_cte), `NF.o_proj` | `NF.qkv_proj`, `gdn_conv1d`, `gdn_decode` (gdn_tkg, which also does the L2 norm, the gates and the gated RMSNorm), `NF.o_proj` |
| MLP | `NF.mlp` | `NF.mlp` |
| LM head | `ColumnParallelLinear` over the vocabulary shard | the same |

- The GDN functions come from `vllm_neuron.functional.gated_delta_net`. Each
  has a reject-reason check; a shape or dtype that the kernel does not take
  runs the torch implementation of the same math (`chunked_gated_delta_rule`,
  `recurrent_gated_delta_rule` and a depthwise conv in fp32).
- The attention_cte wrapper of vLLM Neuron 0.32 takes head dims up to 128, so
  full attention runs the torch path of `NF.flash_attention`. The config
  refuses a head_dim of 128 or less: a decode step would then take the
  kernel, which reads the per-query bounds in tiles of 128 query rows.
- The fused GDN input projection has zero columns up to a multiple of 128;
  the model drops their outputs.
- On CPU each layer runs its torch path. With `NKI_SIMULATOR=1` in CPU mode,
  the NKI kernels that accept the shapes run in the simulator.

## Files

| File | Content |
|------|---------|
| `config.py` | `Qwen3_5Config` (the dataclass of the model) and the GDN state layout |
| `factory.py` | Config and engine checks, the vLLM hybrid interface, model selection |
| `model.py` | Attention, GDN, MLP, decoder, LM head, KV and state declaration, weight loading |
| `plugin.py` | `vllm.general_plugins` entry point: registers the architecture |

## Feature status

| Feature | Status |
|---------|--------|
| Text generation, BF16, TP 2, LNC 1, two short prompts with 16 generated tokens, batch 1 and 4, model length 2,048 | `test/integration/test_model.py` on one `trn2.48xlarge` with vLLM Neuron 0.32.0.1.3.0 (both cases passed) |
| `vllm serve` through the plugin entry point, TP 2, LNC 1, up to 4 sequences | The serve smoke on one `trn2.48xlarge` after `pip install -e`: three short prompts with 32 generated tokens, and one 1,456-token prompt with 512 generated tokens. The outputs are not checked against a reference |
| FP32 equivalence with HF `Qwen3_5ForCausalLM` (prefill in one step and in two chunks, decode with a pad row) at TP 1 and TP 2 | `test/unit/test_model_cpu.py` (CPU) |
| BF16 NKI kernels in the simulator and the torch paths at TP 2 | `test/unit/test_model_cpu.py` (CPU) |
| vLLM engine on Model Runner V2, TP 2, batch 2 | `test/unit/test_tiny_e2e.py` (CPU) |
| Prompts longer than the two short prompts | Untested for accuracy, up to the 2,048-token model length. The long-prompt serve smoke (1,456 prompt tokens and 512 completion tokens) checks only the token counts |
| Model lengths above 2,048 | Untested (the config allows 262,144 positions) |
| Chunked prefill with segmented prefill | Untested on Neuron and through vLLM; the model-level state hand-off between two prefill chunks runs in `test_model_cpu.py` |
| Prefix caching, speculative decoding | Not supported (refused) |
| Quantized checkpoints, FP8 KV cache, other recurrent state dtypes | Not supported (refused) |
| Images and video | Not supported |
| TP degrees that do not divide the vocabulary (TP 4, 8, ...) | Not supported (refused) |
