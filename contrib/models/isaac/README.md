# Isaac (Text)

Serve the text path of `PerceptronAI/Isaac-0.2-2B-Preview` (the dense Qwen3
text decoder and the `lm_head`, in BF16) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The SigLIP2 vision tower and the pixel-shuffle projector
are not implemented: the model takes text in and gives text out. The
implementation is in `src/`, and `src/README.md` describes the architecture and
the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/isaac
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `IsaacForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM has its own `IsaacForConditionalGeneration`, which takes image input.
While this package is installed, the registration replaces it with a
text-only model: the factory does not implement vLLM's multimodal interface,
so vLLM serves the checkpoint as a text model, and the weight loading reads the
text decoder and the `lm_head` and skips the vision tower and the projector.
For text input the model computes the RoPE angles from the sequence positions,
which gives the same angles as Isaac's M-RoPE. vLLM loads the checkpoint
config with its own `IsaacConfig`, and the tokenizer is a `Qwen2Tokenizer`, so
no `--trust-remote-code` is needed.

The commands below use the tested configuration: TP 8 at LNC 1 on one
`trn2.48xlarge` (2 Q heads and 1 KV head per rank), a 2048-token model length,
and one prefill step per prompt.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve PerceptronAI/Isaac-0.2-2B-Preview \
    --host 127.0.0.1 --port 8000 \
    --revision 938e8b6db01f37fe4c13ff240e14151085923ca0 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--dtype bfloat16`: the factory rejects any other dtype. `auto` resolves to
  BF16 for the FP32 checkpoint.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a smaller value unless segmented
  prefill is on (`kv_segment_size_buckets`), because a later chunk would not
  see the earlier ones. Segmented prefill is untested on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch. To serve the weights of the pinned revision, download that revision
  and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "PerceptronAI/Isaac-0.2-2B-Preview",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="PerceptronAI/Isaac-0.2-2B-Preview",
    revision="938e8b6db01f37fe4c13ff240e14151085923ca0",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/PerceptronAI/Isaac-0.2-2B-Preview/tree/938e8b6db01f37fe4c13ff240e14151085923ca0>
  — the checkpoint with recorded runs, at revision
  `938e8b6db01f37fe4c13ff240e14151085923ca0`, which the tests pin. The model
  card's license is CC BY-NC 4.0 (non-commercial use).

Other Isaac checkpoints are untested. The config and the factory reject a
configuration the model does not implement (see `src/README.md`, Limits): for
example a text model type other than `qwen3`, tied embeddings, a sliding
window, an attention bias or RoPE scaling.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, so collect one model per pytest invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `ISAAC_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and download the pinned
revision from the HuggingFace Hub otherwise.

The integration test builds `LLM(...)` at TP 8 and LNC 1 and validates its
logits against the HF reference of the text decoder (the HF
`Qwen3ForCausalLM` with the checkpoint's text decoder and `lm_head` tensors):
two short prompts, 16 generated tokens each, a 2048-token model length, batch
1 and batch 4. It needs 8 NeuronCores of one `trn2.48xlarge`. The test
registers the architecture in its own process, so it fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/isaac/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form
  (including the top-level config that vLLM loads), the tokenizer, the
  rejected configurations, the TP head layout, and the pinned revision in the
  tests and this README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random FP32 checkpoint with the head
  geometry of Isaac-0.2-2B-Preview on 8 CPU ranks (TP 8). The reassembled
  shards of `load_weights` equal the checkpoint in BF16, and the logits match
  the HF reference (FP32 and BF16, three-way) for a padded prefill, a
  two-chunk segmented prefill and batch-2 decode steps.
- `test_tiny_engine_cpu.py`: the same tiny checkpoint with the tokenizer files
  of the pinned checkpoint, served by `LLM(...)` at TP 2 in CPU mode, from
  vLLM's `IsaacConfig` and the registry replacement through prefill, decode
  and greedy sampling, with the raw logits compared with the HF reference
  three-way.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/isaac/test/unit -v
```

This folder has no module tests; `test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `938e8b6db01f37fe4c13ff240e14151085923ca0`. The unit and
integration tests read a local snapshot of it through `ISAAC_CHECKPOINT_DIR`;
the server read the Hub id with `--revision`, and the Hub's default branch is
at the same revision. Both the test and the server set
`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1` (`neuron-ls`
reports LNC 2 for the instance); every worker logs `trn2, LNC 1`, 12.00 GiB of
HBM per logical NeuronCore and 0.47 GiB of model weights, and vLLM logs a KV
cache of 248,032 tokens. Both ran with `VLLM_NEURON_BACKEND=neuron_native` and
the timeouts under Usage; pytest used `--timeout=7200`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `neuron_native` backend | 23 passed, 0 failed, 0 skipped (74.59 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (132.626 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (189.777 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/isaac` | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; a 1,447-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length`, 2.1 s |

The long-prompt smoke checks the token counts only (at least 1,280 prompt
tokens and all 512 completion tokens), not the text. The completion is `el`
repeated; its first 60 characters are
`'elelelelelelelelelelelelelelelelelelelelelelelelelelelelelel'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0184 at token 12 | 0.0191 at token 12 | 0.0284 at token 0 | 0.0250 at token 5 | 0.0000, none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0118 at token 3 | 0.0133 at token 15 | 0.0197 at token 5 | 0.0208 at token 14 | 0.0000, none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0184 at token 12 | 0.0191 at token 12 | 0.0284 at token 0 | 0.0250 at token 5 | 0.0000, none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0118 at token 3 | 0.0133 at token 15 | 0.0197 at token 5 | 0.0208 at token 14 | 0.0000, none |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
In `[4-2048]` the maxima are the same in all 4 batch rows. The Neuron greedy
tokens equal the FP32 greedy tokens at all 16 positions of both prompts, in
every row. For these plain-text prompts the FP32 greedy sequence is one token
repeated 16 times: 48735 (`' shoppers'`) for prompt 1 and 24660 (`' polar'`)
for prompt 2.

Both cases pass `result.passed` on the per-prompt two-way check. The
informational aggregate checks, the same in both cases: σ-ratio 0.9924 ≤ 1.0;
`agg_bc` FAIL (the cross-prompt Bhattacharyya coefficient is below 0.99 at 11
of the 16 generated tokens, lowest 0.9297 at token 7); `agg_linf_1.2x` FAIL;
`agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` pass.

Error against the FP32 reference (max over the 16 generated tokens), the same
in both cases:

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0225 | 0.0286 | 1.27x | 0.0290 | 0.0296 | 1.02x |
| 2/2 | 0.0217 | 0.0222 | 1.02x | 0.0208 | 0.0187 | 0.90x |

`pp_max_linf_1.5x`, `pp_max_l2_1.5x`, `pp_tok_linf_1.5x` and `pp_tok_l2_1.5x`
are 2/2 in both cases (not asserted); the largest per-token ratio is 1.30x
(L-inf, prompt 1, token 13).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. The smoke checks that each output is not empty. Like the HuggingFace
reference on the logit-test prompts, the outputs repeat one or two tokens.

| Prompt | First 60 characters of the output |
|---|---|
| `The capital of France is` | `'awayawayawayawayawayawayawayawayawayawayawayawayawayawayaway'` |
| `1, 2, 3, 4, 5,` | `'atsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsats'` |
| `def fibonacci(n):` | `' shoppers sou sou sou sou sou sou sou sou sou sou sou sou so'` |

### Model configuration

The architecture class is `IsaacForConditionalGeneration` (`src/factory.py`
validates the config and builds the BF16 text decoder of `src/model.py` from
the FP32 checkpoint). It is a dense model, run with tensor parallelism only:
TP 8 at LNC 1 on one `trn2.48xlarge`. The tested serving configuration is a
model length of 2048 with a matching 2048-token batched-token limit (one
prefill step per prompt), `--max-num-seqs` 1 or 4 with one decode bucket of
that size, and prefix caching off.

### Exceptions

- **Text only.** Image input is not implemented. vLLM Neuron 0.32.0.1.3.0
  sizes the on-device encoder cache and the encoder budget from the models in
  `vllm_neuron/model/registry.py`, which a contrib folder does not change, and
  its V1 model runner reads the M-RoPE switch from the checkpoint config
  before the model is built.
- **Short contexts only.** The logit test covers prompts of 6 and 11 tokens
  plus 16 generated tokens. The long-prompt smoke checks token counts, not
  logits or text. Accuracy at later positions and model lengths above 2,048
  tokens (up to `max_position_embeddings` 40,960) are untested.
- **Untested configurations.** TP degrees other than 8, LNC 2, Trn3, vLLM
  Neuron versions other than 0.32.0.1.3.0, `/v1/chat/completions` and the
  chat template, quantization, the FP8 KV cache, prefix caching, segmented
  prefill on a device, decode context-length buckets, LoRA, speculative
  decoding, non-greedy on-device sampling, data parallelism, multi-node
  serving, a dataset accuracy evaluation, latency and throughput.
- **Offline example not run as written.** The `[4-2048]` case builds its
  engine with the same TP, LNC, lengths and buckets, on a local snapshot of
  the pinned revision, plus the logit-validation arguments and its own
  registration.
