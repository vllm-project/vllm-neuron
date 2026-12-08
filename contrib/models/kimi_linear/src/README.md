# Kimi-Linear (Kimi-Linear-48B-A3B)

BF16 Neuron implementation of `KimiLinearForCausalLM`
(`moonshotai/Kimi-Linear-48B-A3B-Base`): a hybrid MoE decoder of KDA (Kimi
delta attention) linear-attention layers and MLA (multi-head latent
attention) layers. The model README (`../README.md`) has the usage, the tests
and the validation report.

## Architecture

| Parameter | Value |
|-----------|-------|
| num_hidden_layers | 27 |
| hidden_size | 2304 |
| Layer pattern | 3 KDA layers, then 1 MLA layer; the last layer is MLA (MLA at layers 3, 7, 11, 15, 19, 23 and 26, 0-based) |
| MLA | 32 heads, no q LoRA, kv_lora_rank 512, q/k head 192 (nope 128 + rope 64), v head 128, no RoPE (`mla_use_nope`) |
| KDA mixer | 32 heads, head dim 128, short convolution kernel 4 on q, k and v (SiLU), per-channel decay `-exp(A_log) * softplus(f + dt_bias)` with a low-rank `f`, sigmoid write strength, L2-normed q and k, gated RMSNorm on the output |
| Recurrent state of a KDA layer | convolution window (model dtype), delta-rule state (fp32) |
| MoE (layers 1 to 26) | 256 experts, top-8, sigmoid router with a selection bias, renormalized and scaled by 2.446, expert intermediate 1024, one shared expert of 1024 |
| Layer 0 MLP | dense SiLU MLP, intermediate 9216 |
| vocab_size | 163840, untied LM head |
| Weights | BF16, about 98 GB; `A_log` and `dt_bias` in fp32 |

The router chooses the top 8 experts by `sigmoid(logits) + e_score_correction_bias`
and weights them by `sigmoid(logits)` of the chosen experts, as vLLM's
grouped top-k and the transformers `KimiLinearTopkRouter` do.

## Recurrent state and latent cache

vLLM marks the model as hybrid (`is_hybrid`), and vLLM Neuron serves a hybrid
model on Model Runner V2, which keeps the recurrent state in its own cache.

- `get_kv_spec` returns a `RecurrentLayerSpec` for each KDA layer, with two
  states per rank: `conv` (the last 3 inputs of the q, k and v convolutions,
  `[3, 3 * 4096 / TP]` in BF16, in the orientation of the vLLM KDA
  calculator) and `recurrent` (`[32 / TP, 128, 128]` in fp32), from
  `config.kda_state_layout`. At TP 16 a state page is 4,608 + 131,072 =
  135,680 bytes. The factory gives the platform the same geometry
  (`get_mamba_specs_from_config`), and the platform sets the KV block size so
  that an attention page holds one state page.
- `get_kv_spec` returns a key-only `LayerSpec` for each MLA layer: one
  576-value entry (`[latent 512 | k_pe 64]`) for each token.
- `bind_kv_cache` binds the latent caches of the MLA layers and prepares the
  state pages of the KDA layers with `prepare_mamba_state_cache_access`.
- Each KDA step reads the state page of each request with
  `read_mamba_state_pages` (`recurrent_state_read_page_ids`; a cold request
  reads zeros) and writes the new state with `write_mamba_state_pages`
  (`recurrent_state_write_page_ids`; the null page 0 is not written).
- Real tokens are the tokens with a KV slot in a real block of the MLA group
  (`slot_mapping >= block_size`; the runner gives a pad token the null block
  0). A pad token gets a zero convolution input and zero gates, so it does
  not change the state, and a pad row writes the null page.
- The MLA layers write the latent entry of each token with
  `paged_slot_indices`, so a pad slot goes to the null block. Each request
  then reads its own blocks and attends to the rows up to the position of
  each query; the rows after its last real token are set to zero first, so an
  unwritten row cannot reach the output.
- The prefill of a request is padded to the prefill bucket. The new
  convolution window is the last 3 real inputs of the request.
- Prefix caching (`mamba_cache_mode="align"`), chunked and segmented prefill
  and speculative decoding are refused: the KDA layers do not save
  intermediate state checkpoints, and each prompt is prefilled in one step.

## Parallelism

- TP: MLA heads and KDA heads are sharded. The latent and `k_pe` columns of
  the MLA projection are replicated. The MLA and KDA output projections are
  row-parallel. The dense MLP and the shared expert are sharded on their
  intermediate dim. The embedding and the LM head are sharded on the
  vocabulary.
- EP inside the TP group (`--enable-expert-parallel`): at TP 16, EP 16 gives
  each rank 16 experts with the full intermediate dim of 1024. The router is
  replicated.
- Each mixer and each MLP block ends with one fp32 all-reduce; the routed and
  shared partial sums share one. The residual stream stays in fp32.
- The TP degree must divide the 32 MLA heads, the 32 KDA heads, the dense and
  shared-expert intermediate dims and the vocabulary, and the EP degree must
  divide the TP degree and the 256 experts. Other degrees raise a
  `ValueError`.

## Kernels

| Layer | Prefill | Decode |
|-------|---------|--------|
| MLA | `NF.qkv_proj` (absorbed q, q_pe, latent, k_pe), the nkilib dense MLA latent attention kernel over the request's cache rows (`mla.py`), `NF.o_proj` | the same, one request per kernel call |
| KDA | `NF.qkv_proj` (q, k, v, f_a, gate, b), torch convolution in fp32, the KDA recurrence kernel (`kda.py`, `kernels/kda_recurrent.py`) over the tokens of the request, `NF.o_proj` | the same kernel with one token for each request and head |
| MoE routed experts (EP) | `NF.build_blockwise_mapping`, `NF.moe_cte` (shard_on_block; at LNC 1 its PyTorch fallback) | `NF.moe_tkg` (all experts of the rank) |
| MoE shared expert, layer 0 MLP | `NF.mlp` | the same |

- `src/kda.py` is the torch entry point of the KDA recurrence kernel in
  `src/kernels/kda_recurrent.py`, with a torch loop of the same arithmetic.
  The kernel keeps the `[128, 128]` state of a head in fp32 in SBUF and runs
  the tokens one after the other: the Kimi-Linear decay has no lower bound,
  so the model does not use a chunked form.
- `src/mla.py` wraps the nkilib `mla_sparse_attention_cte_kernel`
  (`dense=True`, BF16), pads the heads to 16 and the cache rows to 128, and
  has a torch path. The kernel needs a latent dim of 512.
- The loader folds `W_UK` into the MLA query projection and `W_UV` into the
  MLA output projection, and folds `g_b @ g_a` into the fused KDA
  projection. `f_b` runs in fp32 after the projection.
- The routed-expert weights have zero rows up to a hidden dim of 2,560, a
  multiple of the 512-column tiles of `moe_cte`. The prefill kernel takes an
  fp32 input, so the expert outputs and their sum stay in fp32.
- The BF16 shard_on_block kernel of `moe_cte` needs 2 cores. At LNC 1, the
  setup of the tests, `NF.moe_cte` runs its PyTorch fallback on the BF16
  input instead, and logs a `[lnc1-fallback] moe_cte.shard_on_block`
  warning. The decode kernel `moe_tkg` runs at LNC 1.
- The MoE kernels need an expert intermediate dim per rank that is a
  multiple of 128. Without EP, TP 16 gives 64, and the routed experts run a
  dense torch path.
- The router runs in fp32 in torch.
- On CPU each layer runs its torch path. With `NKI_SIMULATOR=1` in CPU mode,
  the KDA and MLA kernels run in the simulator (`test_kernels_cpu.py`).

## Files

| File | Content |
|------|---------|
| `config.py` | `KimiLinearConfig` (the dataclass of the model, with its checks), the KDA state layout and its `RecurrentLayerSpec` |
| `factory.py` | Config and engine checks, the vLLM hybrid interface, model construction |
| `model.py` | MLA, KDA, MLP, MoE, decoder, LM head, cache declaration, weight loading |
| `kda.py` | Torch entry point of the KDA recurrence kernel |
| `mla.py` | Torch entry point of the nkilib dense MLA latent attention kernel |
| `kernels/kda_recurrent.py` | The KDA recurrence NKI kernel and its torch reference |
| `plugin.py` | `vllm.general_plugins` entry point: registers the architecture |

## Feature status

| Feature | Status |
|---------|--------|
| Text generation, BF16, TP 16 with EP 16, LNC 1, two short prompts (6 and 11 tokens) with 16 generated tokens, batch 1 and 4, model length 2,048 | `test/integration/test_model.py` (on device, passed on vLLM Neuron 0.32.0.1.3.0; see the README validation report) |
| Registration through the plugin entry point, `vllm serve` at TP 16 with EP 16, LNC 1 | `test/unit/test_loading.py` (`test_registration_contract`, CPU); used on device by the `vllm serve` smoke (after `pip install -e`) |
| FP32 equivalence with HF `KimiLinearForCausalLM` (prefill in one step and in two chunks, decode with a pad row) at TP 1, TP 2, TP 2 with EP 2 | `test/unit/test_model_cpu.py` (CPU) |
| KDA and dense MLA kernels in the NKI simulator, torch KDA against the transformers KDA functions | `test/unit/test_kernels_cpu.py` (CPU) |
| vLLM engine on Model Runner V2, TP 2 with and without EP, batch 2 | `test/unit/test_tiny_e2e.py` (CPU) |
| Prompts longer than the two short prompts | Untested for accuracy on device, up to the 2,048-token model length. The long-prompt serve smoke (1,467 prompt tokens and 512 completion tokens) checks only the token counts. |
| Model lengths other than 2,048 (the config allows 1,048,576 positions) | Untested |
| Prefix caching, chunked and segmented prefill, speculative decoding | Not supported (refused) |
| Quantized checkpoints, FP8 KV cache, other recurrent state dtypes | Not supported (refused) |
| Kimi-Linear-48B-A3B-Instruct (same config) | Untested |
