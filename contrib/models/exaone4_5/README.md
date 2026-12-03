# EXAONE 4.5 (text decoder, EXAONE-4.5-33B)

This folder serves the text path of EXAONE 4.5 with vLLM on AWS Trainium2
through the `vllm-neuron` plugin: the text decoder and the LM head of
[`LGAI-EXAONE/EXAONE-4.5-33B`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B)
(`Exaone4_5_ForConditionalGeneration`), in BF16. The decoder has 64 layers,
hidden size 5120, GQA attention (40 Q heads, 8 KV heads, head dimension 128)
with a per-head RMSNorm on Q and K, post-norm layers, a SiLU gated MLP of size
27392, an untied LM head over 153,600 ids, and hybrid attention: three
sliding-window layers (a 4,096-token window, llama3 RoPE) followed by one
full-attention layer with no position embedding, repeated through the stack.
The vision tower and the multi-token-prediction head of the checkpoint are not
implemented: the model takes text in and gives text out. `src/README.md`
describes the architecture, the kernel paths and the status of each feature.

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
pip install -e contrib/models/exaone4_5
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Exaone4_5_ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-exaone4-5`
removes the registration.

vLLM has its own class for `Exaone4_5_ForConditionalGeneration` (its EXAONE
4.5 model, which takes image and video input). This registration replaces it
for every checkpoint with that architecture while the package is installed.
The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the
  model and serves the checkpoint as a text model. The vision tower tensors
  of the checkpoint (`model.visual.*`) are not loaded.
- The multi-token-prediction tensors (`mtp.*`) are not loaded, as in vLLM's
  class, so the checkpoint's multi-token-prediction head cannot serve as a
  draft model. Speculative decoding is untested.
- BF16 only, with a BF16 KV cache (see Example Checkpoints).

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`. At LNC 1 the instance has 128
logical NeuronCores, and TP 8 uses 8 of them (8 physical NeuronCores, 12 GiB
of HBM each). The 40 Q heads and 8 KV heads give each rank 5 Q heads and 1 KV
head. The BF16 text weights are 4.07B parameters (7.57 GiB) per rank. LNC 1 is
the default of vLLM Neuron 0.32.0.1.3.0; the commands set it explicitly with
the top-level `"logical_nc_config": 1` key of `--additional-config`, because a
Kubernetes Neuron device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.

### Serve with the OpenAI-compatible server

The first start compiles the graphs of the 64-layer decoder, which takes
longer than the default timeouts of vLLM and of the Neuron compiler. The
integration test raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve LGAI-EXAONE/EXAONE-4.5-33B \
    --revision 570aa4b15a4f45ba1133072b45f50198f6e3b4fd \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 8192 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 4 \
    --gpu-memory-utilization 0.8 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [8192], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--revision` pins the config and the tokenizer to the revision that the
  tests use. The vLLM Neuron weight loader reads the safetensors files of a
  Hub id from the Hub's default branch. To serve the weights of the pinned
  revision when the default branch has moved, download that revision and pass
  its local directory as the model.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: see above.
- `--max-model-len 8192` is the model length of the integration test. It is
  below the 262,144 positions of the config, so
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is not needed. Model lengths other than
  8192 are untested.
- `--max-num-batched-tokens 8192` equals the model length, so every prompt
  prefills in one step and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [8192]` compiles one prefill graph, so a
  shorter prompt is padded to 8192 tokens, and `num_seqs_buckets: [4]`
  compiles one decode graph for up to 4 sequences. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` when segmented prefill
  is off, because a later prefill step would not attend to the earlier ones.
- `--gpu-memory-utilization 0.8`: vLLM Neuron sizes the KV cache from this
  fraction of the 12 GiB of a rank, minus the weights (and at most 30% of the
  fraction). At the default of 0.92 the KV cache would take 3.31 GiB and
  leave 1.1 GiB for the compiled graphs; 0.8 gives the KV cache about 2.0 GiB
  (about 65,000 tokens at 32 KiB per token on each rank) and leaves about 2.4
  GiB for the graphs.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  vLLM Neuron needs segmented prefill for it, which this configuration leaves
  off.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "LGAI-EXAONE/EXAONE-4.5-33B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above in the environment for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="LGAI-EXAONE/EXAONE-4.5-33B",
    revision="570aa4b15a4f45ba1133072b45f50198f6e3b4fd",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=8192,
    max_num_batched_tokens=8192,
    max_num_seqs=4,
    gpu_memory_utilization=0.8,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [8192],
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
`ModelRegistry.register_model("Exaone4_5_ForConditionalGeneration",
Exaone4_5_ForConditionalGeneration)` (option 1 in
[contrib/README.md](../../README.md), "How do I register a custom model with
vLLM?"). That registration reaches vLLM's engine-core and worker processes
only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Pending (TP 8, LNC 1)           | Not tested       |

The integration test and the serve command target TP 8 at LNC 1 on one
`trn2.48xlarge` with vLLM Neuron 0.32.0.1.3.0; the device results are pending
(see the validation report). Everything outside that cell is untested, not
known to be broken.

## Example Checkpoints

- <https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B/tree/570aa4b15a4f45ba1133072b45f50198f6e3b4fd>
  at revision `570aa4b15a4f45ba1133072b45f50198f6e3b4fd`, the revision that
  the tests and the commands above pin (BF16, two safetensors files, about
  68.7 GB, with the vision tower and the multi-token-prediction head).

The checkpoint is under the EXAONE AI Model License Agreement 1.2 - NC (the
`LICENSE` file of the checkpoint repository), not an open-source software
license. It permits use for research and educational purposes only and
prohibits commercial use; it requires a modified model to have a name that
starts with "EXAONE", and a distribution of the model to include the
agreement. Read the license before you download or serve the checkpoint.

Other `Exaone4_5_ForConditionalGeneration` checkpoints are untested.

The config (`src/config.py`) and the factory (`src/factory.py`) refuse, with a
`ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`;
- a RoPE type other than `llama3` or `default`;
- a `layer_types` entry other than `sliding_attention` or `full_attention`,
  or a `layer_types` list whose length is not the number of layers;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` with segmented prefill
  off.

The model refuses a TP size that does not divide the 40 Q heads, the 27392
MLP columns or the vocabulary, or that is neither a divisor nor a multiple of
the 8 KV heads. That leaves TP 1, 2, 4 and 8.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`EXAONE4_5_CHECKPOINT_PATH` (a local directory with the pinned revision).
Without it, it downloads the pinned revision from the HuggingFace Hub (about
69 GB).

```bash
EXAONE4_5_CHECKPOINT_PATH=/path/to/EXAONE-4.5-33B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/exaone4_5/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-8192]` and
`test_model_accuracy[4-8192]`: batch 1 and batch 4 (each prompt in 4
sequences) at an 8192-token model length. It has three prompts: the two
short prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"` (5 and 8 tokens with
the checkpoint tokenizer, which adds no BOS token), and one long prompt of
4,480 to 4,736 tokens (4,589 with the tokenizer of the pinned revision), a
ledger of seed packets with a question about its first entries, built in the
test file from fixed text and cut with the tokenizer. The long prompt crosses
the 4,096-token window of the sliding layers, in prefill and in every decode
step; the question can only be answered from the first lines, which only the
full-attention layers reach from the end of the prompt. Each prompt prefills
in one step (`max_num_batched_tokens` 8192, segmented prefill off), and the
test sets `gpu_memory_utilization` to 0.8 (see Usage). The test sets the vLLM
engine-start, compile and model-execution timeouts to 7200 s, 3600 s and
3600 s unless they are already set.

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes. The reference is the transformers
`Exaone4_5_ForConditionalGeneration` with text input, on the host CPU in FP32
(about 140 GB of host memory) and in BF16.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`. The `--timeout` option
comes from the `pytest-timeout` plugin (`pip install pytest-timeout`).

### Unit tests (CPU mode)

No Neuron hardware and no weight download. The tests read `config.json` and
`model.safetensors.index.json` of the pinned revision: from
`EXAONE4_5_CHECKPOINT_PATH` when it is set, otherwise from the HuggingFace
Hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/exaone4_5/test/unit -v
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on a
CPU host (CPU mode, `neuron_native` route): 37 passed, 0 failed, 0 skipped.

- `test_registration.py` (4 tests): the entry point in `pyproject.toml`; the
  lazy and repeatable `register()`, which replaces vLLM's own multimodal
  class; vLLM's view of the factory (a text generation model, not
  multimodal); and the pinned revision in the tests and both READMEs.
- `test_config.py` (20 tests): the config of the pinned `config.json` (from a
  dict, a path and the transformers `Exaone4_5_Config`, which give one
  config) and of the default layer types; each setting that the config
  refuses; the factory's quantization and engine checks (KV cache dtype,
  chunked prefill without segmented prefill); the model that the factory
  builds at TP 8 on the meta device (head split, weight shapes, KV spec); the
  refused TP sizes; and the MLP chunk layout.
- `test_weight_mapping.py` (4 tests): the mappings against the weight index
  of the pinned revision (every parameter mapped, each text tensor used once,
  only the vision and multi-token-prediction tensors unused); the TP 8
  loaders of the fused QKV, O, MLP and LM head weights, and the two MLP
  chunks at TP 4, on mock tensors; and `load_weights` on a tiny random-weight
  checkpoint against the HF tensors.
- `test_components.py` (5 tests): the llama3 RoPE of the pinned config and
  the RMSNorm against the transformers Exaone4 classes; a sliding and a full
  decoder layer of a tiny config (a 384-token prefill with a 256-token
  window) against `Exaone4DecoderLayer` (three-way: HF FP32, HF BF16 and this
  model); and the prefill KV write of padding slots (-1) to the null block.
- `test_tiny_e2e.py` (4 tests): the full vLLM offline pipeline at TP 2 and
  LNC 1 on a tiny random-weight `Exaone4_5_ForConditionalGeneration`
  checkpoint (4 layers in the `LLLG` pattern with a 256-token window, 5 Q
  heads and 1 KV head per rank, and a one-block vision tower that the load
  skips): a 600-token prompt prefilled in one step, a 900-token prompt in
  two 512-token segmented prefill steps, and a batch of a 300-token and a
  600-token prompt, each followed by 4 decode steps on the trimmed
  sliding-layer block tables. The raw logits are checked against the HF
  model (the error against HF FP32 at most 5x that of HF BF16, with a floor
  of 1% of the largest FP32 logit). One more test checks the HF reference
  path of the integration test on the tiny checkpoint: `init_hf_model` loads
  the EXAONE 4.5 class, and its incremental decode gives the logits of a
  full forward pass.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_exaone4_5_src`, so no test needs the repository root on `sys.path`
or the folder installed. `test/exaone4_5_test_utils.py` holds the pinned
revision, the pinned text config and the checkpoint resolution, and
`test/exaone4_5_tiny.py` the tiny checkpoint. `test/conftest.py` registers the
`integration` marker and shuts down the plugin's `MPExecutor` worker pool
when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The per-component comparisons
against HF run in CPU mode in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will record the environment (image,
instance, LNC, TP and versions), the results of the unit tests, of
`test_model_accuracy[1-8192]` and `test_model_accuracy[4-8192]`, the
per-prompt logit tables and the criterion that passed each case, and two
serve smokes with the command under Usage: three short `/v1/completions`
prompts (`max_tokens` 32, `temperature` 0), and one prompt of up to 7,104
tokens with 1,024 generated tokens (8,128 of the 8,192 positions), which
prefills in one step. The long-prompt smoke checks that the request
completes; its output is not compared with a reference.

### Exceptions

Not tested or not supported:

- **Image and video input.** The vision tower is not implemented. A request
  with an image or a video is not supported.
- **Other tensor-parallel sizes.** TP 8 is the only device setup. TP 2 runs
  in the CPU tests with a tiny model; TP 1 and TP 4 are untested. More than
  one node is untested.
- **LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 5, 8 and 4,480 to 4,736 tokens with 16 generated tokens under an
  8,192-token `max_model_len`. Logit accuracy for longer sequences, up to the
  8,192 positions, is untested. The long-prompt serve smoke reaches 8,128 of
  the 8,192 positions and checks only that the request completes.
- **Context beyond 8,192 tokens.** `max_position_embeddings` is 262,144, and
  every length above 8,192 is untested.
- **Batch sizes** other than 1 and 4 in the logit test, and more than 4
  sequences at once (`--max-num-seqs 4`), are untested.
- **Chunked and segmented prefill.** Every device test sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs only in the CPU tests.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 weights and a BF16 KV cache only.
- **Sampling.** The logit test uses greedy on-device sampling (`"all_greedy":
  true`), and the serve smokes `temperature` 0; non-greedy sampling is
  untested.
- **Asynchronous scheduling.** The logit test runs with
  `async_scheduling=False`, which logit validation needs, and the serve
  command uses `--no-async-scheduling`. vLLM's default asynchronous
  scheduling is untested with this model.
- **Chat template.** The tests send raw prompts. A `/v1/chat/completions`
  request through the checkpoint's chat template is untested.
- **The offline `LLM(...)` example** under Usage is not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill, memory, dtype and LNC arguments, but from a local snapshot of the
  pinned revision, with its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and one decode batch size
  per case.
- **Multi-token prediction** is not supported (the `mtp.*` tensors are not
  loaded). **Speculative decoding, LoRA, and dataset evaluation** (for
  example GSM8K or MMLU) are untested.
- **Other EXAONE 4.5 checkpoints** are untested.
