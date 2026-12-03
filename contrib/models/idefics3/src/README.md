# Idefics3 (Idefics3-8B-Llama3) on vLLM Neuron

This directory holds the `Idefics3ForConditionalGeneration` implementation for
the native route (`neuron_native`, the default route of vLLM Neuron
0.32.0.1.3.0). The target checkpoint is `HuggingFaceM4/Idefics3-8B-Llama3`
(`model_type` `idefics3`) at revision
`fddb4ff79181e55a994674777e06cd5456ce3dc3`. The model has a SigLIP vision
encoder, a pixel-shuffle connector and a Llama 3 text decoder. It keeps all
layers and the BF16 weights of the checkpoint.

| File | Contents |
|------|----------|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `Idefics3ForConditionalGeneration`, the registered class: vLLM's Idefics3 multimodal processor, the encoder budget and cache layout, the config checks, then the model of `model.py` |
| `config.py` | `Idefics3Config` and `Idefics3VisionConfig`, parsed from the HF `text_config` and `vision_config` |
| `llama_text.py` | The Llama 3 text decoder pieces (`LlamaTextConfig`, RMSNorm, RoPE with the `llama3` scaling, attention, MLP, decoder layer), adapted from `vllm_neuron/model/llama3/config.py` and `vllm_neuron/model/llama3/model.py`, BF16 with TP and SP only |
| `model.py` | `Idefics3ForConditionalGeneration` (the built model): the text backbone with the image merge, the padded LM head, `embed_multimodal`, the KV spec and the weight load |
| `vision_encoder.py` | The SigLIP tower and the connector, with encoder TP and encoder DP |
| `weight_loaders.py` | The fused and sharded vision QKV loaders, the patch-embedding loader and a transpose loader |

`llama_text.py` copies the parts of the plugin's Llama 3 model that this
model needs, so the folder imports no other model package. It leaves out the
quantization, LoRA, attention and MLP data parallelism, decode context
parallelism and FP8 KV cache paths of the source, and its prefill KV write
maps the padding slots through `paged_slot_indices`. The KV helpers come from
the plugin's shared `vllm_neuron.model.kv_cache` module.

## Architecture

| Parameter | Vision encoder | Text decoder |
|---|---|---|
| hidden_size | 1152 | 4096 |
| layers | 27 | 32 |
| attention heads | 16 (head_dim 72) | 32 Q, 8 KV (head_dim 128) |
| intermediate_size | 4304 | 14336 |
| activation | GELU (tanh approximation) | SwiGLU (SiLU) |
| normalization | LayerNorm with bias | RMSNorm, eps 1e-5 |
| position | learned, 676 positions | RoPE, theta 500000, `llama3` scaling (factor 8, original 8192 positions) |
| vocabulary | - | 128259, separate LM head (padded to a multiple of the TP degree) |

Each image tile is 364 x 364 pixels, which gives 26 x 26 = 676 patches of
14 x 14. The connector applies a pixel shuffle with scale factor 2 and one
linear projection (4608 to 4096, no bias). Each tile gives 169 image tokens.
The image processor (`size={"longest_edge": 728}` in the tested setup) cuts
one image into at most 2 x 2 tiles and one global tile.

## Image path

`embed_multimodal` gets the tiles of each image from vLLM's processor. It
allocates the encoder-cache blocks of each image, cuts the tiles into flat
patches on the CPU, and runs the vision graph on a bucket of
`num_encoder_input_buckets` patches (8 tiles in the tested setup). The graph
writes each image token into its cache row; the rows of the padding tiles of
the bucket go to the scratch block. During prefill,
`merge_multimodal_embeddings` reads the cache rows and writes them at the
`<image>` token positions.

The image tokens fill the blocks of the image in order, 169 per tile, so the
last block of an image can end in unused rows, and any cache block size
works (`image_cache_rows`). vLLM Neuron 0.32 reads the cache layout hooks of
`factory.py` only for the models of its own registry, so for this model it
sizes a block at `encoder_attention_block_size` rows (676): a 5-tile image
(845 tokens) takes 2 blocks.

The vision encoder holds one tile in each attention block. The block pads the
676 rows to 768, and the bounds mask keeps the pad rows out of the attention.
The encoder DP group splits the blocks of a bucket, and each encoder TP group
shards the heads and the MLP intermediate dimension. The vision MLP
intermediate (4304) pads to a multiple of 128 on each rank (1152 at encoder
TP 4) with zero weights, which do not change the result.

The vision encoder does not use an all-reduce for its TP partial sums. Each
rank gathers the partial sums and adds them in rank order in FP32
(`ordered_tp_reduce`), so each encoder TP group gives the same bits for the
same tile.

The patch position ids are the identity ids `0 .. 675` of a full tile. The
transformers model computes them from fractional coordinates, which give the
identity ids in FP32. The model supports full tiles only; the checkpoint's
processor resizes and pads each tile to 364 x 364, so each tile of one image
is full.

## Parallelism

- Text: TP over the heads, the MLP intermediate dimension and the vocabulary.
  The TP degree must divide the 32 Q heads and the intermediate size, and it
  must divide or be a multiple of the 8 KV heads. At TP 16 each rank has 2 Q
  heads and 1 KV head, and 2 ranks share each KV head. Prefill uses sequence
  parallelism: each rank holds `T / TP` of the tokens, so the prompt bucket
  must be larger than TP and divisible by it.
- Vision: encoder TP x encoder DP over the same ranks. The encoder TP degree
  must divide the 16 vision heads. The tested layout is encoder TP 4 x
  encoder DP 4 on 16 ranks, whose encoder DP groups have a rank stride of 4.
- The decode graph and the encoder graph compile at `-O3`
  (`compiler_args_for`). Prefill keeps the base optimization level.

The tested setup is TP 16 at LNC 2: 16 of the 64 logical NeuronCores of a
`trn2.48xlarge` (32 of its 128 physical NeuronCores), with 24 GiB of HBM per
rank.

## Kernel coverage

The main paths of attention and MLP use NKI kernels through
`vllm_neuron.functional`:

- Vision encoder: `qkv_proj` (with the LayerNorm), `flash_attention` (with
  bounds masking), `o_proj` and `mlp` (with `skip_gate=True` and the
  LayerNorm). The patch embedding and the connector projection are
  `qkv_proj` GEMMs.
- Text decoder: `qkv_proj` with the fused RoPE, `flash_attention` for a full
  prefill, `segmented_attention` for a segmented prefill, the fused decode
  attention block (`attention_decode`), `o_proj` and `mlp`.
- The image merge: `merge_multimodal_embeddings`.

Each kernel falls back to torch when `can_run_kernel()` is false, for example
in CPU mode without the NKI simulator, or with
`VLLM_NEURON_DISABLE_NKI_KERNELS=1`.

## Feature status

"Exercised" means that the device run on vLLM Neuron 0.32.0.1.3.0 covers the
path: the integration test (`test/integration/test_model.py`: TP 16, LNC 2,
batch 1 and 4, a 2048-token model length, two short text prompts and one
904-token image prompt) or the `vllm serve` smokes (three short text prompts
and one 1,454-token text prompt); see the validation report in the model
folder's `README.md`.
"CPU-tested" means that a CPU-mode test in `test/unit/` covers it, with the
kernels in the NKI CPU simulator. "Implemented, not covered" means that the
code path is here but no test covers it. "Not supported" means that the
factory or the code refuses it.

| Feature | Status |
|---|---|
| Image and text prompt, one image of 5 tiles (728 x 728) | Exercised; CPU-tested (5 tiles of random pixels, tiny checkpoint) |
| Text-only prompt | Exercised (integration test and serve smokes); CPU-tested |
| `vllm serve` through the `vllm.general_plugins` entry point | Exercised (text prompts); image requests through the server not covered |
| TP 16, single node, LNC 2; encoder TP 4 x encoder DP 4 | Exercised (batch 1 and 4) |
| One KV head per rank shared by 2 ranks, padded vocabulary | Exercised (TP 16); CPU-tested (TP 4, vocabulary 1001) |
| Other TP degrees, other encoder layouts, LNC 1 | Implemented, not covered |
| Context length | Exercised for logit accuracy up to 920 tokens (the 904-token image prompt and 16 generated tokens) at a 2048-token model length; the long-prompt serve smoke reached 1,966 positions with no logit check. Contexts above 1,966 tokens and model lengths above 2048 (up to the checkpoint's 131072 positions) are untested |
| Full prefill (`NF.flash_attention`), one step per prompt | Exercised; CPU-tested |
| Padding slots (`-1`) in the prefill KV write | Exercised (prompts padded to the 2048-token bucket); CPU-tested (the last KV block stays zero) |
| Segmented prefill (a token budget below the model length) | Implemented, not covered |
| Chunked prefill without segmented prefill | Not supported (the factory rejects it) |
| Fused decode attention kernel | Exercised (16 tokens per prompt in the integration test, 512 in the long-prompt serve smoke); CPU-tested (batch 3 with a padding row) |
| Encoder bucket padding (unused tiles to the scratch block) | Exercised (3 of 8 tiles); CPU-tested (3 of 8 tiles) |
| Encoder-cache blocks of 676 rows (an image's tokens in order, 2 blocks for 5 tiles) | Exercised; CPU-tested (the tiny model at 676 rows; the row layout at block sizes 1 to 1000) |
| Images of other sizes, a processor `longest_edge` other than 728 | Implemented, not covered |
| More than one image in a prompt | Not covered |
| Partial tiles, precomputed image embeddings | Not supported (the model raises an error) |
| Disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`) | Not supported (the factory rejects them) |
| Prefix caching | Not covered: every test disables prefix caching. The plugin allows it only with segmented prefill |
| On-device greedy sampling | Exercised |
| Non-default RoPE types, attention or MLP bias, an activation other than SiLU | Not supported (the config rejects them) |
| Quantization, FP8 KV cache, speculative decoding | Not supported (the factory rejects quantization and an FP8 KV cache; the forward rejects speculative decoding) |
| LoRA | Not supported (the class does not declare vLLM's LoRA interface) |
| Trn3 | Not tested |
