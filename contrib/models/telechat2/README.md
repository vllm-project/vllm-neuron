# Contrib Model: TeleChat2 (TeleChat2-35B, Text)

Serve [chuhac/TeleChat2-35B](https://huggingface.co/chuhac/TeleChat2-35B), a
35B-parameter Chinese and English dense decoder, with vLLM on AWS Trainium2
through the `vllm-neuron` plugin, in BF16. It has 64 layers with 48 query
heads and 48 KV heads (MHA), rotary embeddings, a SwiGLU MLP and a bias on the
attention output and MLP down projections. The implementation is in `src/`,
and [src/README.md](src/README.md) describes the architecture, the weight
layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

The model card of the checkpoint says that it is an unofficial upload of the
TeleChat2-35B weights, for study and exchange. It gives the license as
`other` (`telechat-license`); the repository holds the
[TeleChat model community license](https://huggingface.co/chuhac/TeleChat2-35B/blob/4ad11491b02120a4ac66a035ef6f58d1b07b1736/TeleChat%E6%A8%A1%E5%9E%8B%E7%A4%BE%E5%8C%BA%E8%AE%B8%E5%8F%AF%E5%8D%8F%E8%AE%AE.pdf).
Read it before you use the weights. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/telechat2
```

The install adds `src/` as the package `telechat2_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers the factory
for `TeleChatForCausalLM` (the architecture in the checkpoint's `config.json`)
in every vLLM process, so `vllm serve` and `LLM(...)` need no other setup.
vLLM 0.32 has no class of its own for `TeleChatForCausalLM`; without the
registration it refuses the checkpoint with "Model architecture
TeleChatForCausalLM was supported in vLLM until v0.25.0, and is not supported
anymore". `pip uninstall vllm-neuron-contrib-telechat2` removes the
registration.

### Serve with the OpenAI-compatible server

This is the command of the serve smoke in the validation report:

```bash
vllm serve chuhac/TeleChat2-35B \
    --revision 4ad11491b02120a4ac66a035ef6f58d1b07b1736 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --generation-config vllm \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048]}}'
```

- `--trust-remote-code` is for the checkpoint's config and tokenizer
  (`configuration_telechat2.py`, `tokenization_telechat2.py`): `telechat` is
  not a transformers model type. The remote modeling code is not used.
- `--dtype bfloat16`: the checkpoint stores BF16 weights and has no dtype in
  `config.json`.
- `--tensor-parallel-size 16` at `"logical_nc_config": 1` puts 3 query heads
  and 3 KV heads on each of 16 logical NeuronCores (a `trn2.48xlarge` has 128
  at LNC 1), about 4.4 GB of the 71 GB of BF16 weights per rank. LNC 1 is the
  plugin default; the explicit value keeps it when the environment presets
  `NEURON_LOGICAL_NC_CONFIG`.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills every prompt
  in one step. Without segmented prefill the prefill path attends only to its
  own step, so `src/factory.py` rejects a smaller value when segmented prefill
  is off.
- `--generation-config vllm` keeps the sampling defaults of the checkpoint's
  `generation_config.json` (`repetition_penalty` 1.03, `top_k` 5, `top_p`
  0.85) out of the server, so a request gets only the sampling parameters it
  sets.

`--host 127.0.0.1` keeps the server on the loopback interface. `--revision`
pins the config and the tokenizer, but the plugin's weight loader reads the
safetensors shards of a Hub id from the default branch. To pin the weights as
well, download the revision and serve the local directory. The repository also
holds `.bin` copies of the weights; the pattern below leaves them out:

```bash
hf download chuhac/TeleChat2-35B \
    --revision 4ad11491b02120a4ac66a035ef6f58d1b07b1736 \
    --include "*.json" "*.py" "*.safetensors" "tokenizer.model" \
    --local-dir /data/TeleChat2-35B
```

`config.json` sets `seq_length` to 8,192, which vLLM takes as the maximum
model length. The factory rejects a `--max-model-len` above `training_seqlen`
(8,192), where the original RoPE switches to NTK scaling. Only 2,048 was
tested.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "chuhac/TeleChat2-35B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="chuhac/TeleChat2-35B",
    revision="4ad11491b02120a4ac66a035ef6f58d1b07b1736",
    trust_remote_code=True,
    tensor_parallel_size=16,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    generation_config="vllm",
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {"num_batched_tokens_buckets": [2048]},
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/telechat2/src/, under whatever name you gave it.
from your_package.factory import TeleChatForCausalLM

ModelRegistry.register_model("TeleChatForCausalLM", TeleChatForCausalLM)
```

The engine-core and worker processes inherit that registration only when
they are `fork`ed (the default); a process that misses it refuses the
architecture. For `vllm serve` or `VLLM_WORKER_MULTIPROC_METHOD=spawn`, use the
install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 16, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/chuhac/TeleChat2-35B> at revision
  `4ad11491b02120a4ac66a035ef6f58d1b07b1736`, the revision that the tests
  pin. It stores BF16 weights in 8 safetensors shards (about 71 GB).

Other TeleChat checkpoints were not run. `Tele-AI/TeleChat2-3B` declares
`TeleChat2ForCausalLM`, which this folder does not register (vLLM serves that
name with its own class). The factory rejects a `quantization_config`, a
`quantization` other than `"bf16"` in `neuron_config`, a dtype other than
BF16, `embed_layernorm=True`, `apply_residual_connection_post_layernorm=True`,
`tie_word_embeddings=True`, a head count that is not a multiple of the KV head
count, a `--max-model-len` above `training_seqlen`, a split prefill without
segmented prefill, and a TP degree that does not divide the head count, the
MLP width (20,480) or the vocabulary (131,072), or that neither divides nor is
a multiple of the KV head count. For TeleChat2-35B the accepted TP degrees are
1, 2, 4, 8 and 16.

## Testing

The tests read the checkpoint from `TELECHAT2_35B_CHECKPOINT_PATH` (a local
copy of the pinned revision), or download the pinned revision from the Hub.
They load `src/` by file location through `test/_local_src.py`, under the
module name `contrib_telechat2_src`, so they need neither the install nor the
repository root on `sys.path`.

### Integration test

Serves the model through vLLM on Neuron at TP 16 and LNC 1 (16 logical
NeuronCores on one node) and validates the raw logits of 16 greedy tokens for
each of two prompts with `multi_prompt_logit_validation`, at batch 1 and
batch 4 with a 2,048-token model length:

```bash
TELECHAT2_35B_CHECKPOINT_PATH=/data/TeleChat2-35B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/telechat2/test/integration/test_model.py \
    -v -s --timeout=14400
```

`--timeout` needs the `pytest-timeout` plugin.

- The prompts are `"The color of the sky is"` (6 tokens) and `"A short
  summary of the history of the printing press:"` (11 tokens). The tokenizer
  adds no BOS token.
- The reference is `test/telechat2_reference.py`, a torch transcription of the
  checkpoint's modeling code (FP32 baseline, BF16 pass teacher-forced along
  the FP32 sequence), which the unit tests check against that code. The remote
  modeling code itself does not run on CPU as it is: it calls `.cuda()` and
  needs `flash_attn`. The reference runs on the host CPU and needs about
  150 GB of host memory for the FP32 pass.
- `TOL_MAP` bounds the top-K logit error at 0.03 (K5), 0.05 (K50), 0.08
  (K1000) and 0.09 (all); an argmax divergence passes within 1 BF16 ULP. The
  test asserts `result.passed`: every prompt within `TOL_MAP`, or an
  aggregate σ-ratio of at most 1.0, or a passing aggregate Bhattacharyya check.
- The tokenizer's `vocab_size` is the model's 131,072 ids, so each logit row
  has the model's width.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no weights. It covers the
registration contract and the entry point, the config parse, the
configurations the factory rejects and the prefill check
(`test_config.py`), the checkpoint key mappings, the fused QKV loader at the
TP 16 head split, the decode kernel call and the KV cache writes with pad
slots (`test_layers.py`), the reference against the checkpoint's remote
modeling code on a tiny random config (`test_reference.py`), and a run through
vLLM's `LLM(...)` at TP 2 on a tiny random checkpoint against the reference
(`test_tiny_engine.py`, with the NKI kernels in the NKI simulator). The tests
read the small files of the pinned revision (the JSON files, the remote code
and `tokenizer.model`).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/telechat2/test/unit/ -v
```

One pytest invocation can collect only one contrib model's
`test/integration/test_model.py` unless you pass `--import-mode=importlib`.

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `chuhac/TeleChat2-35B` at the pinned revision
`4ad11491b02120a4ac66a035ef6f58d1b07b1736`. After the weights load, each of
the 16 ranks uses 4.13 GiB of its 12 GiB of HBM.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU, with `TELECHAT2_35B_CHECKPOINT_PATH` set to the pinned snapshot | 37 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, single-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED in 290.4 s, on the per-prompt two-way check (2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED in 287.7 s, on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,711-token prompt (a synthetic ledger of 53 trade records and a request for a report), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 1,711 prompt tokens, 256 completion tokens (1,967 of the 2,048 positions), `finish_reason` `length`, 5.7 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0075 at token 13 | 0.0087 at token 3 | 0.0112 at token 0 | 0.0129 at token 3 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0101 at token 15 | 0.0101 at token 15 | 0.0101 at token 15 | 0.0130 at token 0 | 0.0000 (no divergence) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0075 at token 13 | 0.0087 at token 3 | 0.0112 at token 0 | 0.0129 at token 3 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0101 at token 15 | 0.0101 at token 15 | 0.0101 at token 15 | 0.0130 at token 0 | 0.0000 (no divergence) |

Tokens are generated tokens (0 is the first). All 4 batch rows of `[4-2048]`
give the same values as `[1-2048]`. Both cases passed on the per-prompt
two-way check, with both prompts within every bound and no argmax divergence.
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 and `agg_bc` passes in both
cases; the aggregate `agg_sigma_ratio` is 1.0049 in both, above 1.0. The test
asserts only `result.passed`.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0 (the same in both cases):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0113 (token 2) | 0.0120 (token 10) | 1.06x | 0.0069 (tokens 2 and 6) | 0.0071 (token 0) | 1.03x |
| `[1-2048]` | 2/2 | 0.0099 (token 7) | 0.0102 (token 8) | 1.03x | 0.0088 (token 3) | 0.0077 (tokens 7 and 14) | 0.88x |
| `[4-2048]` | 1/2 | 0.0113 (token 2) | 0.0120 (token 10) | 1.06x | 0.0069 (tokens 2 and 6) | 0.0071 (token 0) | 1.03x |
| `[4-2048]` | 2/2 | 0.0099 (token 7) | 0.0102 (token 8) | 1.03x | 0.0088 (token 3) | 0.0077 (tokens 7 and 14) | 0.88x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is a major cultural, political, and economic cent'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    """\n    Calculate the nth Fibonacci number using recurs'` |

The long-prompt smoke checks lengths and the finish reason only; its
completion starts `' ### Ledger Summary by Depot\n\n#### Depot: Quito\n- **Day 126*'`
and lists ledger records depot by depot.

### Exceptions

- **Not tested on device:** TP degrees other than 16 (TP 2 runs only in the
  CPU unit tests), LNC 2, more than one node, Trn3, and vLLM Neuron versions
  other than 0.32.0.1.3.0.
- **Context length:** logit accuracy is validated up to 27 positions (11 + 16)
  only. The long-prompt smoke reaches 1,967 positions with no reference check.
  Logit accuracy at longer contexts is untested, and so are model lengths
  other than 2,048 (up to the 8,192 of `seq_length`). Lengths above 8,192 (the
  NTK-scaled RoPE) are not supported.
- **Not supported:** quantized checkpoints, `inputs_embeds`, LoRA and
  pipeline parallelism.
- **Not tested:** the FP8 KV cache, prefix caching, chunked and segmented
  prefill, speculative decoding, async scheduling, non-greedy on-device
  sampling, logit-test batch sizes other than 1 and 4, and
  `/v1/chat/completions`.
- **Checkpoints and examples:** only `chuhac/TeleChat2-35B` is in the tests,
  and the offline `LLM(...)` example under Usage is not run as written (the
  test builds its engine with its own registration).
- **No dataset evaluation and no performance figures.** The serve outputs are
  not checked against a reference.
