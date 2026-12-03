# MiniCPM (MiniCPM-2B-sft-bf16)

Serve [MiniCPM-2B-sft-bf16](https://huggingface.co/openbmb/MiniCPM-2B-sft-bf16)
(`MiniCPMForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. It is a dense decoder with about 2.7B
parameters: 40 layers, hidden size 2304, multi-head attention with 36 heads of
size 64, a SiLU gated MLP of size 5760, RoPE with theta 10,000 over 4096
positions, and a 122753-entry vocabulary with a tied LM head. Three scale
factors set it apart from Llama: the token embeddings are multiplied by
`scale_emb` (12), each residual branch by `scale_depth / sqrt(40)` (1.4 /
sqrt(40)), and the final hidden states are divided by
`hidden_size / dim_model_base` (9) before the LM head. `src/README.md`
describes the implementation, the kernels and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/minicpm
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MiniCPMForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM has its own class for
`MiniCPMForCausalLM`; while this folder is installed, the Neuron
implementation replaces that class for every checkpoint with this
architecture string. Unlike vLLM's class, it implements only the dense BF16
model: the factory refuses the MiniCPM-MoE checkpoints (`num_experts` set),
quantized checkpoints and RoPE scaling, and it has no LoRA support.
`pip uninstall vllm-neuron-contrib-minicpm` removes it.

The checkpoint ships its own config code, so every command below passes
`--trust-remote-code` (`trust_remote_code=True`). Its weights are one
`pytorch_model.bin` file with no `.safetensors` copy; `src/bin_checkpoint.py`
reads that format (see `src/README.md`).

### Serve with the OpenAI-compatible server

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve openbmb/MiniCPM-2B-sft-bf16 \
    --revision 4ec16344ac13e6ef5010aeecaa533369ac8eb53c \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- The three timeouts (defaults 600 s, 600 s and 300 s) give the first start
  time to compile the 40-layer graphs.
- `--host 127.0.0.1` keeps the server local; it listens on port 8000.
- TP 2 at LNC 1 puts 18 query heads and 18 KV heads on each rank and uses 2
  logical NeuronCores. LNC 1 is the 0.32.0.1.3.0 default; it is set
  explicitly because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-num-batched-tokens` equals the model length, so every prompt
  prefills in one step into the single 2048-token prefill bucket. Without
  segmented prefill (`kv_segment_size_buckets`) the factory refuses a smaller
  value.
- With `all_greedy` the server samples greedily for every request.
- The weights load from the pinned `--revision`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM-2B-sft-bf16",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-2B-sft-bf16",
    revision="4ec16344ac13e6ef5010aeecaa533369ac8eb53c",
    trust_remote_code=True,
    tensor_parallel_size=2,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("MiniCPMForCausalLM", MiniCPMForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 2, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge`. Everything outside the tested cell is untested, not known to
be broken.

## Example Checkpoints

- <https://huggingface.co/openbmb/MiniCPM-2B-sft-bf16> at revision
  `4ec16344ac13e6ef5010aeecaa533369ac8eb53c`, the revision that the tests and
  the commands above pin (BF16, one `pytorch_model.bin` of about 5.4 GB). The
  code of the repository is Apache 2.0; the weights are under the MiniCPM
  General Model License (GML), which allows academic research and requires a
  registration with the model authors for commercial use (see the model
  card).

Other `MiniCPMForCausalLM` checkpoints are untested. The factory
(`src/factory.py`) raises a `ValueError` for a non-BF16 or quantized
checkpoint, a config without the MiniCPM scale factors (`scale_emb`,
`dim_model_base`, `scale_depth`; load it with `--trust-remote-code`), a
MiniCPM-MoE config (`num_experts`), a `hidden_act` other than `silu`,
`attention_bias`, an untied LM head, a RoPE type other than `default`, a KV
cache dtype other than BF16, `max_num_batched_tokens` below `max_model_len`
without segmented prefill, `neuron_config` data-parallel sizes above 1, and
decode context parallelism. The model refuses a TP size that does not divide
the 36 heads or the 5760 MLP columns, or that gives an odd number of heads per
rank (the decode attention kernel needs an even count).

## Testing

The integration test serves the model through vLLM on Neuron at TP 2 and LNC
1 and validates its per-token logits against a reference. It needs 2
NeuronCores. It reads the checkpoint from `MINICPM_CHECKPOINT_PATH` (a local
copy of the pinned revision), or downloads the pinned revision from the
HuggingFace hub (about 5.5 GB).

```bash
MINICPM_CHECKPOINT_PATH=/path/to/MiniCPM-2B-sft-bf16 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minicpm/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` run batch 1
and batch 4 (each prompt in 4 sequences) at a 2048-token model length, with
two short prompts (7 and 12 tokens) and 16 decoded tokens per prompt, and
compare the raw logits with FP32 and BF16 references using the template's BF16
tolerance map. The test asserts `result.passed`. It raises the three timeouts
under Usage unless they are already set.

The remote modeling code of the checkpoint does not import with transformers
5.17 (it imports `is_torch_fx_available` from
`transformers.utils.import_utils`), so the reference is
`test/minicpm_reference.py`, a torch transcription of the remote code's eager
path on the same weights, with its own golden cache key;
`test_reference_matches_remote_code` checks on CPU that both give the same
logits.

The test does not need the `pip install`: it registers the factory itself,
and the engine-core and worker processes inherit that registration through
the default `fork` start method (the test fails early under another
`VLLM_WORKER_MULTIPROC_METHOD`). Collect one contrib folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read the
metadata of the pinned revision (about 5 MB) from `MINICPM_CHECKPOINT_PATH`,
or from the HuggingFace hub, and build random-weight checkpoints in the
`.bin` format.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minicpm/test/unit/ -v --timeout=1800
```

- `test_loading.py` (47 tests): the plugin entry point, the pinned config,
  the tokenizer, the config parse, every factory check, the TP head split, the
  checkpoint mapping coverage, the checkpoint format selection and the
  `--revision` of a Hub checkpoint, and a TP 2 load of a tiny random-weight
  `.bin` checkpoint, including the padded vocabulary rows.
- `test_components.py` (12 tests): the reference against the remote modeling
  code, the RMSNorm and the RoPE tables (positions 0 to 4095), the prefill KV
  write of padding slots, and the layer-0 attention and MLP at TP 2 with the
  layer geometry of the checkpoint, including a segmented prefill.
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 2 on the
  tiny checkpoint, with the raw logits checked against the reference.

The attention, MLP and end-to-end cases run through both the NKI kernels in
the simulator (`NKI_SIMULATOR=1`) and the torch fallbacks, and require the
L-inf error against FP32 to be at most 5x that of the BF16 reference. This
folder has no `test/module/` directory.

The tests load `src/` through `test/_local_src.py` (by file location, as
`contrib_minicpm_src`), so they do not need the repository root on
`sys.path`. `test/conftest.py` puts `test/` on `sys.path` for that loader,
`test/minicpm_test_utils.py` and `test/minicpm_reference.py`, and shuts down
the plugin's `MPExecutor` worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `openbmb/MiniCPM-2B-sft-bf16` at the pinned revision
`4ec16344ac13e6ef5010aeecaa533369ac8eb53c`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 61 passed, 0 failed, 0 skipped: 47 in `test_loading.py`, 12 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 7 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (113.5 s), 2/2 prompts within every `TOL_MAP` bound |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (144.3 s), 2/2 prompts within every `TOL_MAP` bound in all 4 rows |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | Passed, 3 of 3 prompts, 32 completion tokens each. One request with all three prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, `/v1/completions` with a 1,448-token prompt (a synthetic ledger of 44 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,448 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0063 at token 7 | 0.0080 at token 8 | 0.0080 at token 8 | 0.0082 at token 1 | 0.0000 at token 15 (a tie) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0107 at token 11 | 0.0129 at token 11 | 0.0108 at token 11 | 0.0088 at token 15 | 0.0000, none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0063 at token 7 | 0.0081 at token 8 | 0.0081 at token 8 | 0.0083 at token 1 | 0.0000 at token 15 (a tie), all 4 rows |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0106 at token 11 | 0.0128 at token 11 | 0.0107 at token 11 | 0.0086 at token 15 | 0.0000, none |

Both cases pass on the per-prompt two-way check: 2/2 prompts within every
`TOL_MAP` bound against the CPU BF16 reference, in every batch row (token 0 is
the first generated token). The aggregate σ-ratio is 1.5343 (`[1-2048]`) and
1.5377 (`[4-2048]`), above 1.0, `agg_bc` failed, and `pp_max_linf_1.5x` is 2/2
and `pp_max_l2_1.5x` 1/2 in each case (not asserted).

#### Serve smoke

| Prompt | First 60 characters of the completion (Python string literal) |
|---|---|
| `The capital of France is` | `' Paris.\n\nQuestion: Which of the following is a characteristi'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

The long-prompt smoke checks the token counts only (at least 1,280 prompt
tokens and all 512 completion tokens); its completion starts
`' \n\nThe ledger above provides information on the trade record'`.

### Exceptions

- **TP and LNC:** only TP 2 at LNC 1 on one node ran on device. TP 1, 3, 6, 9
  and 18 (layer shapes checked on CPU only), LNC 2 and multi-node are untested.
- **Context and batches:** logits are validated on 7- and 12-token prompts
  plus 16 decode tokens, one prompt per batch; longer contexts, model lengths
  other than 2,048 and batches of different prompts are untested.
- **Not supported:** quantization, the FP8 KV cache, RoPE scaling, MiniCPM-MoE
  checkpoints (the factory refuses them), LoRA and pipeline parallelism.
- **Not tested:** prefix caching, segmented (chunked) prefill on device (CPU
  unit tests only), speculative decoding, prompt embeddings, non-greedy
  sampling and asynchronous scheduling.
- **Versions and hardware:** Trn3 and vLLM Neuron versions other than
  0.32.0.1.3.0 (Neuron SDK 2.34) are untested.
- **Not run:** dataset evaluation, latency and throughput, the offline
  `LLM(...)` example as written, chat-template prompts and other checkpoints.
