# Contrib Model: Falcon-40B (Text)

[Falcon-40B](https://huggingface.co/tiiuae/falcon-40b) is a 40B parameter
dense decoder-only model with the Falcon "new decoder architecture": 60
layers, hidden size 8,192, grouped-query attention with 128 query heads and 8
KV heads of size 64, attention and MLP in parallel with a LayerNorm (with
bias) for each branch, a non-gated GELU MLP of size 32,768, default RoPE
(theta 10,000), no linear bias, and a 65,024-entry vocabulary with the LM head
tied to the token embeddings.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. See [src/README.md](src/README.md)
for the architecture, the kernels and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/falcon
```

The install adds a `vllm.general_plugins` entry point that registers
`FalconForCausalLM` in every vLLM process (front end, engine core and each
Neuron worker), so `vllm serve` and `LLM(...)` find it with no other setup.
vLLM ships its own `FalconForCausalLM`; the install replaces vLLM's class for
that architecture while the folder is installed, and
`pip uninstall vllm-neuron-contrib-falcon` removes the replacement. vLLM's
class also serves the other Falcon layouts (for example the multi-query
layout of Falcon-7B and ALiBi checkpoints); this folder serves only the new
decoder architecture and refuses the others (see Example Checkpoints).

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 32 at LNC 1 on one `trn2.48xlarge` (32 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
vllm serve tiiuae/falcon-40b \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 05ab2ee8d6b593bdbab17d728de5c028a7a94d83 \
    --tensor-parallel-size 32 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the checkpoint. vLLM reads the config and the tokenizer at
  that revision, and `load_weights` in `src/model.py` downloads and loads the
  safetensors files of the same revision.
- `"logical_nc_config": 1` sets the LNC degree of the server to 1, the
  vLLM Neuron 0.32 default, whatever `NEURON_LOGICAL_NC_CONFIG` the
  environment holds. At LNC 1 a rank has 12 GiB of HBM; at TP 32 the weights
  take about 2.6 GB of it.
- `--max-model-len 2048` is `max_position_embeddings` of the checkpoint. The
  logit test checks short prompts only; longer prompts are untested for
  accuracy (see Exceptions). `--max-num-batched-tokens` equals the model
  length, so every prompt is prefilled in one
  step on the full-prefill path, and vLLM Neuron leaves segmented prefill off.
  The factory refuses a smaller `--max-num-batched-tokens` for which vLLM
  Neuron keeps segmented prefill off, because full prefill does not attend to
  the tokens of the earlier prefill steps.
- `--no-enable-prefix-caching` is required: prefix caching needs segmented
  prefill, and the vLLM Neuron model runner refuses to start with prefix
  caching on and segmented prefill off.
- `num_batched_tokens_buckets` and `num_seqs_buckets` compile one prefill
  graph (2048 tokens; shorter prompts are padded to it) and one decode graph
  (batch 4). Prefill is sequence-parallel, so the prefill bucket must be larger
  than the TP degree and a multiple of it.
- `all_greedy` selects greedy on-device sampling, which the tests use.
  Sampled decoding (temperature above 0) is not validated.
- The commands in this README set `VLLM_ENGINE_READY_TIMEOUT_S=3600` and
  `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200` (vLLM's defaults are 600 and 300
  seconds) to give the first compile of the graphs time.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tiiuae/falcon-40b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/falcon), the
# plugin entry point registers FalconForCausalLM in every vLLM process.
llm = LLM(
    model="tiiuae/falcon-40b",
    revision="05ab2ee8d6b593bdbab17d728de5c028a7a94d83",
    tensor_parallel_size=32,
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
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("FalconForCausalLM", FalconForCausalLM)`
(option 1 in [contrib/README.md](../../README.md)). That registration reaches
vLLM's engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py`
lists the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 32, LNC 1) | Not tested |

The software is the 0.32.0.1.3.0 Neuron Deep Learning Container named under
Usage, as shipped: vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0, transformers 5.17.0,
torch 2.13.0, Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/tiiuae/falcon-40b> at revision
  `05ab2ee8d6b593bdbab17d728de5c028a7a94d83`, the revision the tests pin
  (Apache 2.0 license).

The checkpoint's `config.json` has an `auto_map` to remote modeling code. No
part of this folder uses it: vLLM, the tests and the HF reference of the
integration test use the `FalconConfig` and `FalconForCausalLM` classes of
transformers.

`tiiuae/falcon-40b-instruct` declares the same layout and geometry in its
`config.json`, but it was not run, and no other checkpoint was run either. The
factory refuses a checkpoint with `new_decoder_architecture=False` (for
example `tiiuae/falcon-7b`, which uses multi-query attention),
`parallel_attn=False`, `alibi=True`, `bias=True`, a `num_ln_in_parallel_attn`
other than 2, an activation other than `gelu`, a RoPE type other than
`default`, a dtype other than bfloat16, or a `quantization_config`. The model
refuses a tensor-parallel degree that does not divide the 128 query heads, the
MLP size and the vocabulary, or that is neither a multiple nor a divisor of
the 8 KV heads.

## Testing

The device tests read the checkpoint from `FALCON_CHECKPOINT_PATH` (a local
directory). Without it, they download the JSON and safetensors files of the
pinned revision from the HuggingFace Hub (about 84 GB). The CPU unit tests
need no checkpoint and no download.

### Integration test

Serves the model through vLLM on Neuron at TP 32 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length. The two
prompts are single sentences defined in the test ("The Amazon rainforest is
the largest tropical rainforest in the world, ..." and "The human genome
contains approximately three billion base pairs of DNA, ..."). Each is
prefilled in one step (full prefill), and the raw logits of 16 decoded tokens
per prompt are validated against a HuggingFace reference
(`multi_prompt_logit_validation`, three-way: FP32 HF, BF16 HF, Neuron) with the
template's BF16 tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol
1e-5). Batch 4 runs four copies of each prompt. The test asserts
`result.passed`: every prompt passes the two-way check (no argmax divergence
beyond 1 BF16 ULP, every top-K error within the map), or an aggregate
three-way check passes (`agg_sigma_ratio` at most 1.0, or `agg_bc`). The test
prints the prompt lengths in tokens. The HF references run on the host CPU
first.

The logits are checked only at the positions of the two short prompts and
their 16 decoded tokens. Longer prompts, up to the 2,048-token model length,
are untested for accuracy. Falcon-40B uses RoPE with full causal attention (no
sliding window, no ALiBi), so the test has no long-prompt case.

```bash
FALCON_CHECKPOINT_PATH=/data/falcon-40b \
VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
    pytest contrib/models/falcon/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself (it does not need the `pip install`),
and the registration reaches the engine processes through the `fork` start
method; the test stops if `VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/falcon/test/unit -v
```

On vLLM Neuron 0.32.0.1.3.0 (the DLC named under Usage, CPU mode): 32 passed,
0 failed.

- `test_registration.py` (26 tests): the `pyproject.toml` entry point and the
  `ModelRegistry` entry that `register()` makes, the config parse of the pinned
  `config.json` and of the old `n_head` names, the factory checks (the pinned
  config passes, 10 unsupported settings are refused), the refusal of chunked
  prefill without segmented prefill (6 configurations), and the revision of the
  weight files (`snapshot_download` replaced by a stub).
- `test_loading.py` (3 tests): the grouped QKV loader at TP 32 and TP 4 against
  the HF `_split_heads` of the Falcon-40B geometry, and the checkpoint mappings
  of the Falcon-40B model built on the meta device on 4 CPU ranks against the
  HF tensor names.
- `test_tiny_model.py` (2 tests): a tiny random-weight checkpoint with the
  Falcon-40B structure (2 layers, hidden size 512, 8 query heads and 2 KV heads
  of size 64) at TP 4 on CPU. Each rank builds the model on the meta device and
  runs `load_weights`, as the model runner does, and every shard is compared
  with the HF layout. Then a 250-token prompt, padded to 256 tokens with
  padding slots (-1), and 16 decode steps give logits that pass the three-way
  check against FP32 and BF16 HF references, and the padding slots leave the
  unused last cache block untouched.
- `test_tiny_e2e.py` (1 test): the same tiny checkpoint through the vLLM
  offline pipeline (`LLM(...)`, TP 4, CPU mode, `enforce_eager=True`) with the
  engine arguments of the integration test at a smaller size: two prompts of
  300 and 200 tokens decoded together (batch 2) in a 512-token model length,
  greedy on-device sampling and raw full-vocabulary logits. The vLLM Neuron
  model runner builds the model, runs `load_weights` and the KV cache, and the
  logits of the 8 decoded tokens of each prompt pass the three-way check
  against FP32 and BF16 HF references.

### Optional: module tests

This folder has no module tests. The unit tests above run the components on
CPU ranks.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_falcon_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/falcon_test_utils.py` holds the shared helpers
(the pinned checkpoint, the HF reference loader, the tiny checkpoint and the
CPU harness). `test/conftest.py` shuts down the plugin's `MPExecutor` worker
pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode
derives the module name from the file name, so a second folder's files clash
with the first folder's.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

### Exceptions

- Tensor-parallel degrees other than 32, LNC 2, and more than one node.
- Trn3, and every vLLM Neuron version other than 0.32.0.1.3.0.
- Segmented (chunked) prefill: the `NF.segmented_attention` path exists, but
  no test sets `--max-num-batched-tokens` below `--max-model-len`.
- Prefix caching: off in every tested configuration (see Usage).
- Accuracy of prompts longer than the two single-sentence prompts of the
  integration test: positions past those prompts and their 16 decoded tokens
  are untested, up to the 2,048-token model length. The long-prompt serve
  smoke (one prompt of at most 1,472 tokens, 512 generated tokens) checks only
  that the server returns every token, not the logits.
- Model lengths above 2048. They need `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, and
  RoPE runs past the trained length.
- Sampled (non-greedy) on-device sampling.
- Quantization and the FP8 KV cache (not implemented).
- LoRA, speculative decoding, data parallelism and prompt embeddings.
- Checkpoints other than `tiiuae/falcon-40b` at the pinned revision.
- Dataset evaluation (for example GSM8K), latency and throughput.
