# OpenCUA (Text decoder, OpenCUA-7B)

Serve the text path of OpenCUA (`xlangai/OpenCUA-7B`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the Qwen2 text decoder and its LM
head, in BF16. The Qwen2.5-VL vision tower is not implemented, so the model
takes text in and gives text out. The implementation is in `src/`, and
`src/README.md` describes the architecture, the kernel paths and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/opencua
```

The install makes `src/` importable as the `opencua_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`OpenCUAForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `OpenCUAForConditionalGeneration` (its multimodal
OpenCUA model, with image input). While this package is installed, the
registration replaces it for every checkpoint with that architecture. The
factory does not implement vLLM's multimodal interface, so vLLM creates no
multimodal processor and serves the checkpoint as a text model; the vision
tower tensors (`vision_tower.*`) are not loaded.

The checkpoint's config class and tokenizer are remote code
(`configuration_opencua.py` and `tokenization_opencua.py`), so the commands
below pass `--trust-remote-code` (`trust_remote_code=True`).

The checkpoint's tokenizer does not load as it is with transformers 5 (5.17 in
the vLLM Neuron 0.32.0.1.3.0 image). Its `tokenizer_config.json` lists the
special tokens in `additional_special_tokens` next to an empty
`extra_special_tokens`; transformers 5 keeps the empty value, and the load
fails with:

```text
ValueError: unk_token should not be set in dumping mode when additional_special_tokens is None
```

The entry point therefore also registers the tokenizer mode `opencua`
(`src/tokenizer.py`) with vLLM's tokenizer registry. It loads the same
tokenizer with `unk_token=None` and `pad_token=None`, which lets the
tokenizer build its special tokens with the checkpoint's ids (for example
`[EOS]` 151644 and `[PAD]` 152063). The commands below select it with
`--tokenizer-mode opencua` (`tokenizer_mode="opencua"`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which takes longer than the default
timeouts of vLLM and of the Neuron compiler. The integration test raises them
to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

This is the command of the serve run. `--host 127.0.0.1` keeps the server on
the loopback interface.

```bash
vllm serve xlangai/OpenCUA-7B \
    --host 127.0.0.1 --port 8000 \
    --revision a2efb7d2b104d477a4a2666a357e79550a28aafc \
    --trust-remote-code --tokenizer-mode opencua \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Without segmented prefill the factory rejects a smaller
  value, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the vLLM
  Neuron 0.32 default, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader downloads the safetensors files of a Hub id from the default branch,
  without a revision. To serve the weights of the pinned revision, download
  that revision and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "xlangai/OpenCUA-7B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="xlangai/OpenCUA-7B",
    revision="a2efb7d2b104d477a4a2666a357e79550a28aafc",
    trust_remote_code=True,
    tokenizer_mode="opencua",
    tensor_parallel_size=4,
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
| Trn2                   | Working (TP 4, LNC 1)           | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/xlangai/OpenCUA-7B/tree/a2efb7d2b104d477a4a2666a357e79550a28aafc>
  — the checkpoint that the tests pin, at revision
  `a2efb7d2b104d477a4a2666a357e79550a28aafc`. Its model card names the MIT
  License.

Other OpenCUA checkpoints (OpenCUA-32B and OpenCUA-72B) are untested. The
code also maps a checkpoint with tied embeddings, in the CPU unit tests only.
`src/README.md` ("Limits") lists the configurations that the config and the
factory reject.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the `pip install` nor the
repository root on `sys.path`. They read the pinned checkpoint from
`OPENCUA_CHECKPOINT_DIR` (a local snapshot of the pinned revision) when it is
set, and from the HuggingFace Hub otherwise. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 1
and validates its logits against the HuggingFace reference: two short text
prompts with 16 generated tokens each, a 2,048-token model length, batch 1 and
batch 4. It needs 4 NeuronCores of one `trn2.48xlarge`. It registers the
architecture in its own process, so it fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/opencua/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests

`test/unit/` needs no Neuron hardware. It reads the small files of the pinned
checkpoint (configs, safetensors index, remote config and tokenizer code,
tokenizer) and no weights:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()` (model and tokenizer mode), and vLLM's view of the factory
  (text generation, not pooling or multimodal).
- `test_tokenizer.py`: the checkpoint's tokenizer through `load_hf_tokenizer`
  and through vLLM's tokenizer mode `opencua`: every id of
  `added_tokens_decoder`, the 152,064-id vocabulary, and the prompts.
- `test_config.py`: the text config from each config form, the rejected
  configurations, the TP head layout and the MLP chunks, and the pinned
  revision.
- `test_weight_mapping.py`: the weight mappings against the pinned checkpoint
  index.
- `test_tiny_model_cpu.py`: a tiny random checkpoint in the OpenCUA layout
  with the 7B layer geometry (2 layers) on 4 CPU ranks. The rank shards give
  back the checkpoint, and the logits match the HF reference (FP32 and BF16,
  three-way, eager attention as in the CPU fallbacks of the attention
  kernels) for a padded prefill, a two-chunk segmented prefill and batch-2
  decode.
- `test_engine_cpu.py`: a tiny checkpoint with the full vocabulary, the
  pinned config class and the pinned tokenizer, served by `LLM(...)` in CPU
  mode at TP 4 with the logit-test arguments and the tokenizer mode
  `opencua`; the raw logits of 4 generated tokens per prompt match the HF
  reference (three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/opencua/test/unit -v --timeout=1800
```

This folder has no module tests; `test_tiny_model_cpu.py` checks the assembled
decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `xlangai/OpenCUA-7B` at the pinned revision
`a2efb7d2b104d477a4a2666a357e79550a28aafc`. The tests read a local snapshot
of that revision through `OPENCUA_CHECKPOINT_DIR`. The server ran the command
under Usage, with the Hub id and `--revision`; the default branch of the Hub
repository was at the same revision on the run date. TP 4 uses 4 of the 128
logical NeuronCores of the instance. The integration test and the server
also ran with `NEURON_LOGICAL_NC_CONFIG=1` and the three timeouts under Usage
in the environment, at the default compiler level `-O2`. After the weights
load, each of the 4 ranks uses 3.55 GiB of its 12 GiB of HBM.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` and `VLLM_NEURON_BACKEND=neuron_native` on the host CPU, `OPENCUA_CHECKPOINT_DIR` set to the pinned snapshot | 33 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling, tokenizer mode `opencua` | PASSED in 172.8 s (102.3 s of graph compilation), on the per-prompt two-way check (2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 293.8 s (107.1 s of graph compilation), on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/opencua`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,447-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 8.3 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0079 at token 15 | 0.0110 at token 13 | 0.0125 at token 15 | 0.0146 at token 3 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0172 at token 7 | 0.0172 at token 7 | 0.0172 at token 7 | 0.0172 at token 7 | at token 9, Δ 0.0000 |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0067 at token 15 | 0.0106 at token 8 | 0.0107 at token 3 | 0.0138 at token 14 | none in any of the 4 rows |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0128 at token 7 | 0.0128 at token 7 | 0.0128 at token 7 | 0.0169 at token 7 | at tokens 5 and 9 in each of the 4 rows, Δ 0.0000 |

Tokens are generated tokens (0 is the first). All 4 batch rows of `[4-2048]`
give the same values (64 tokens per prompt, 4 × 16). At each divergent token,
Neuron gives its greedy token and the CPU BF16 argmax the same logit
(Δ 0.0000, within 1 ULP), so the validation accepts the token and continues
along the reference sequence. Both cases passed on the per-prompt two-way
check, with both prompts within every bound. The aggregate `agg_sigma_ratio`
is 0.9870 (`[1-2048]`) and 0.9814 (`[4-2048]`) against 1.0, `agg_bc` failed
in both, and `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both; the
test asserts only `result.passed`.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0142 (token 6) | 0.0136 (token 1) | 0.96x | 0.0315 (token 6) | 0.0296 (token 6) | 0.94x |
| `[1-2048]` | 2/2 | 0.0615 (token 15) | 0.0592 (token 15) | 0.96x | 0.0991 (token 15) | 0.0975 (token 15) | 0.98x |
| `[4-2048]` | 1/2 | 0.0142 (token 6) | 0.0144 (token 1) | 1.01x | 0.0315 (token 6) | 0.0278 (token 2) | 0.88x |
| `[4-2048]` | 2/2 | 0.0615 (token 15) | 0.0599 (token 15) | 0.97x | 0.0991 (token 15) | 0.0980 (token 15) | 0.99x |

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per raw
prompt; the first 60 characters of each output:

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris, which is also the largest city in the country. It is'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 characters) |
| `def fibonacci(n):` | `' \n    a = 0\n    b = 1\n    if n < 0: \n        print("Incorrec'` |

The long-prompt completion starts
`' The ledger above contains a total of 46 records, each detai'`; that smoke
checks only the token counts and the finish reason. The serve outputs are not
checked against a reference.

### Model configuration

The architecture class is `OpenCUAForConditionalGeneration`, the
`architectures` field of the checkpoint (`src/factory.py` validates the config
and builds the BF16 text decoder of `src/model.py`). The serving
configuration is TP 4 at LNC 1 on one `trn2.48xlarge` (7 Q heads and 1 KV
head per rank; each rank holds 3.55 GiB of BF16 weights in its 12 GiB of
HBM), a 2,048-token model length with a matching batched-token limit
(one-step prefill), `--max-num-seqs` 1 or 4, prefix caching off, and one
prefill and one decode bucket.

### Exceptions

Not tested or not supported:

- Image input (the vision tower is not implemented), and
  `/v1/chat/completions` with the checkpoint's chat template (only
  `/v1/completions` runs).
- TP 1, 2 and 28 (the model accepts them), LNC 2, more than one node, Trn3,
  and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit checks past 16 tokens of the two short prompts (6 and 11 tokens),
  batch sizes other than 1 and 4, and other model lengths (the checkpoint
  allows 128,000 positions). The long-prompt serve smoke reaches 1,959 of the
  2,048 positions and checks only the token counts.
- Quantization, the FP8 KV cache, prefix caching, segmented (chunked) prefill
  on a device, LoRA and speculative decoding.
- Non-greedy on-device sampling, dataset evaluation (for example GSM8K or
  MMLU) and performance figures.
- Other OpenCUA checkpoints, and the offline `LLM(...)` example as written
  (the integration test builds its engine with its own registration).
