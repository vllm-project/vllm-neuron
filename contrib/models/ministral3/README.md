# Contrib Model: Ministral 3 (text + images)

Ministral 3 (`Mistral3ForConditionalGeneration`, for example
[mistralai/Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512)) on AWS
Trainium with vLLM and the `vllm-neuron` plugin. Ministral 3 is a Llama-style decoder (GQA, SwiGLU, RMSNorm, untied
embeddings) with YaRN RoPE (factor 16 over 16k), Llama 4 attention temperature scaling past 16k, and a Pixtral vision
tower with a 2x2 patch-merger projector.

> **Note:** Contrib models are community contributions and may have limited testing or performance optimization
> compared to the officially-supported models under `vllm_neuron/model/`. The compatibility matrix below records
> what was tested.

## What this folder adds

The text decoder reuses the plugin's Llama 3 model (`vllm_neuron/model/llama3/`), including its static-FP8 path and
all its kernels. This folder adds only what Ministral 3 needs on top, without changing plugin code:

| Feature | Where |
| --- | --- |
| Nested `mistral3` config (`text_config`) -> Llama config, load-time checks | `src/config.py` |
| YaRN rotary table (the Llama 3 rotary accepts only `default` / `llama3`) | `src/model.py` `YarnRotaryEmbedding` |
| Llama 4 query scaling `1 + beta * log(1 + floor(pos / 16384))`: prefill scales Q after RoPE, decode uses the fused decode kernel with a per-token `q_scale` | `src/model.py`, `src/kernels/` |
| Checkpoint keys under `language_model.` | `src/model.py` (prefix-aware checkpoint index) |
| Pixtral tower + projector on the encoder TP / DP groups, packed into encoder attention blocks, written into the on-device encoder cache | `src/vision.py`, `src/multimodal.py` |
| Image processor for `--tokenizer-mode mistral` (the upstream vLLM processor finds no `[IMG]` placeholders in that mode) | `src/processing.py` |
| EAGLE-3 draft head with a YaRN target | `src/plugin.py` |
| Registration in every vLLM process (`vllm.general_plugins` entry point) | `src/plugin.py`, `pyproject.toml` |
| Ministral 3 FP8 checkpoint -> static-FP8 (ModelOpt) layout | `tools/convert_fp8_modelopt.py` |

`src/kernels/attention_block_tkg_qscale.py` is the nkilib `attention_block_tkg` kernel bundled with the SDK, plus an
optional `q_scale` input. It is used only when `--max-model-len` exceeds 16384 (below that the scale is exactly 1
and the stock kernel runs). Remove it once nkilib ships `q_scale`.

## Usage

Install `vllm-neuron`, then this folder. The entry point registers Ministral 3 in the API server, the engine core and
every Neuron worker:

```bash
pip install -e contrib/models/ministral3
```

### Serve (text)

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --tokenizer-mode mistral --language-model-only \
    --tensor-parallel-size 4 --max-model-len 4096 --max-num-seqs 32
```

`--config-format` can stay at `auto`: for this repository it resolves to the HF `config.json`.

### Serve (text + images)

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --tokenizer-mode mistral --limit-mm-per-prompt '{"image": 2}' \
    --tensor-parallel-size 4 --max-model-len 8192 --max-num-seqs 16 \
    --additional-config '{"encoder_neuron_config": {"tp_size": 4,
        "encoder_attention_block_size": 4096,
        "num_encoder_input_buckets": [4096, 8192]}}'
```

Buckets count Pixtral patches (14x14 pixels) before the 2x2 merge. mistral-common resizes images to at most 1540 px
on the longest edge (110 x 110 = 12,100 patches); an image must fit one encoder attention block, so set
`encoder_attention_block_size` to the largest image you serve (or use `encoder_graph_shapes` for several block
sizes). Several images of one step are packed into the same block when they fit.

### Long context (past 16k)

Set `--max-model-len` above 16384 (up to 262144). Llama 4 query scaling turns on automatically and decode runs the
vendored kernel with `q_scale`.

### FP8 weights

The FP8 release stores its scales in a format that the Llama 3 static-FP8 path does not read. Convert it once:

```bash
python contrib/models/ministral3/tools/convert_fp8_modelopt.py \
    --src /path/to/Ministral-3-8B-Instruct-2512 --dst /path/to/ministral3-8b-fp8-static
vllm serve /path/to/ministral3-8b-fp8-static --tokenizer-mode mistral --language-model-only ...
```

The converted directory holds the text decoder only.

### EAGLE-3

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --tokenizer-mode mistral --language-model-only \
    --speculative-config '{"method": "eagle3", "model": "/path/to/eagle3-draft", "num_speculative_tokens": 3}' ...
```

The draft folder is a one-layer Llama EAGLE-3 head with the target's `rope_parameters` (YaRN). It must also hold
`embed_tokens.weight` (a copy of the target's embedding): the plugin's EAGLE-3 loader reads it from the draft.

## Compatibility Matrix

| Instance / SDK version | 2.34 | 2.33 and earlier |
| ---------------------- | ---- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2                   | Working | Not tested (this folder needs the 2.34 multimodal contract) |

Validated on trn2.3xlarge, SDK 2.34 DLAMI (`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`, vLLM
venv: vllm 0.32.0, vllm-neuron 0.32.0.1.3.0, neuronx-cc 2.29.16866), `NEURON_LOGICAL_NC_CONFIG=2`, TP=4 unless noted:

| Configuration | Result |
| --- | --- |
| Unit tests (`test/unit/`) | 18 passed |
| Integration test (`test/integration/test_model.py`), BF16: (1, 2048), (4, 2048), (1, 20480) | 3/3 passed; no argmax divergence, max top-5 logit error 0.005-0.020 (tolerance 0.03) |
| GSM8K (1319, greedy, chat), BF16 + packed FP8 KV (`--kv-cache-dtype fp8_e4m3`, `"fp8_packed_kv": true`) | 88.9 % (BF16 KV on the 2.34 release image: 89.5 %) |
| GSM8K: converted FP8 weights + packed FP8 KV | 88.6 % |
| GSM8K: BF16 + EAGLE-3 (k=3) | 89.8 %, mean acceptance length 2.6 |
| Needle retrieval, `--max-model-len 32768` (Llama 4 scaling on), 3.8k-28.6k tokens | 15/15 |
| Images: 5 prompts (one with two images), 215 tokens, teacher-forced vs HF fp32 on the same pixels | argmax match 98.6 %, 0 non-tie mismatches (HF bf16 vs HF fp32: 98.1 %, 1) |
| Throughput, 1024 in / 1024 out, BF16 weights + packed FP8 KV, peak over concurrency | TP=4 2,896 tok/s (c=128); TP=2 x DP=2 3,574 (c=128, flat to c=512). Server: `--max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 64` (128 for DP=2), `decode_context_length_buckets` [512, 1024], `on_device_sampling_config` `{"max_top_k": 32}` |

CPU mode (`VLLM_NEURON_CPU_MODE=1`), tiny random checkpoints against HF fp64, teacher-forced:

| Path | Max logit error |
| --- | --- |
| Text, TP=1 / TP=2, YaRN + Llama 4 scaling on | 7.8e-6 / 7.8e-6 |
| Images (1 and 2 per prompt), TP=1 / TP=2 encoder DP / TP=2 encoder TP, fp32 encoder cache | 9.9e-6 / 9.5e-6 / 9.3e-6 |
| Static FP8 vs the same weights through the plugin's Llama 3 (NKI simulator) | 0 (identical) |
| `q_scale` decode kernel vs the torch path (NKI simulator), bf16 / fp8 / packed fp8 KV | rel 4e-3 - 7e-3 |

## Example Checkpoints

- <https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16>
- <https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512> (FP8; convert first, see above)

## Testing

Integration test (Neuron device; downloads the checkpoint and computes HF goldens on the first run):

```bash
pip install -e contrib/models/ministral3
MINISTRAL3_MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    pytest contrib/models/ministral3/test/integration/test_model.py -v -s --timeout=7200
```

Unit tests (CPU, no checkpoint):

```bash
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ministral3/test/unit/ -v
```

## Limitations

- Sliding window, other rope types and the original FP8 format (convert it) are rejected at load.
- Chunked prefill needs segmented prefill (BF16 KV, or FP8 KV with `"fp8_packed_kv": true`); without it the model
  refuses `--max-num-batched-tokens` below `--max-model-len`, because each chunk would ignore the earlier ones.
- Llama 4 query scaling is not supported together with attention DP or decode context parallelism.
- Packed FP8 KV: with more than one KV head per rank the plugin's packed K prefill write (`scatter_packed_k`) goes out
  of bounds on Trn2 (`nrta status=1006` at the first prefill warmup). This folder writes whole token pairs with one
  indexed store instead (no read-back), which also halves packed-FP8 prefill time (186 -> 96 ms per 512-token
  prompt at TP=4, the same as a BF16 KV cache). The 128-token prefill bucket does not compile with that store on
  neuronx-cc 2.29 (`NCC_IIGCA117`) and writes through the unpacked layout. `MINISTRAL3_FP8_PACKED_PREFILL_WRITE=layer`
  uses the unpacked-layout write for every bucket; `MINISTRAL3_FP8_PACKED_PREFILL_ROUNDTRIP=0` restores the plugin's
  write.
