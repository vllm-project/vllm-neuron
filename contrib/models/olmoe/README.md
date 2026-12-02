# OLMoE (Text)

Serve an OLMoE text model (`allenai/OLMoE-1B-7B-0924`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin. The implementation is in `src/`,
and `src/README.md` describes the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/olmoe
```

The install makes `src/` importable as the `olmoe_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`OlmoeForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM ships its own `OlmoeForCausalLM` (for GPUs). The install replaces that
entry of vLLM's model registry with the Neuron class in this folder. The Neuron
class differs from vLLM's class in these ways:

- It runs BF16 checkpoints only, with default RoPE only.
- It supports tensor parallelism only: no pipeline parallelism and no LoRA.
- It rejects `clip_qkv`, `attention_bias`, `norm_topk_prob=True`, tied
  embeddings and quantized checkpoints (see Example Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs, which can take longer than the vLLM default of
600 s for the engine start, so the tested setup raises both time limits. It
also sets the LNC degree in the environment, with the same value as
`logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
vllm serve allenai/OLMoE-1B-7B-0924 \
    --host 127.0.0.1 \
    --revision 6d84c48581ece794365f2b8e9cfb043c68ade9c5 \
    --tensor-parallel-size 8 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/OLMoE-1B-7B-0924",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `"logical_nc_config": 2` runs the server at LNC 2. The BF16 MoE kernels
  (`moe_cte` shard_on_block in prefill and `moe_block_tkg` in decode) need 2
  physical NeuronCores. At the 0.32.0.1.3.0 default, LNC 1, they take their
  PyTorch fallbacks and the log shows `[lnc1-fallback]` warnings. LNC 1 is
  untested.
- `--tensor-parallel-size 8` at LNC 2 uses 8 of the 64 logical NeuronCores of a
  `trn2.48xlarge` (16 physical NeuronCores, 24 GiB of HBM per rank). OLMoE-1B-7B
  has 16 Q heads and 16 KV heads, so each rank has 2 Q heads and 2 KV heads.
  The weights take about 1.7 GB per rank.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step. 4,096 is `max_position_embeddings` of the checkpoint.
  The logits are validated for prompts of 29 and 24 tokens only (see
  Testing). Accuracy at longer prompts, up to the 4,096-token model length, is
  untested.
- `num_batched_tokens_buckets` `[4096]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt
  pads to the 4,096-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allenai/OLMoE-1B-7B-0924",
    revision="6d84c48581ece794365f2b8e9cfb043c68ade9c5",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 2) | Not tested |

Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/allenai/OLMoE-1B-7B-0924>, revision
  `6d84c48581ece794365f2b8e9cfb043c68ade9c5`. The integration test pins this
  revision (set `OLMOE_CHECKPOINT_DIR` to a local snapshot of it to skip the
  download). The checkpoint license is Apache 2.0.

Other checkpoints with the `OlmoeForCausalLM` architecture were not run. The
factory rejects a checkpoint that is not BF16, a quantized checkpoint, and a
config with `clip_qkv`, `attention_bias`, `norm_topk_prob=True`,
`tie_word_embeddings=True`, a RoPE type other than `default`, or a
`hidden_act` other than `silu`. The model rejects a tensor-parallel degree that
does not divide the Q heads, the KV heads, the expert intermediate size or the
vocabulary.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 8 at LNC 2). The HuggingFace reference runs on the host CPU in FP32 and in
BF16. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between
runs. The test sets `logical_nc_config` to 2 itself; the tested run also set
`NEURON_LOGICAL_NC_CONFIG=2` and the two time limits of the serve command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/olmoe/test/integration/test_model.py \
    -v -s --timeout=14400
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]` (batch 1 and batch 4, 4,096-token model length).
Each case validates 16 decoded tokens for two short prompts, of 29 and 24
tokens with the pinned tokenizer, with the template tolerance map (K5 0.03,
K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test asserts `result.passed`:
every prompt passes its two-way check against the tolerance map, or the
aggregate sigma ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. OLMoE has full causal attention with RoPE and no sliding window, ALiBi
or chunked attention, so the test has no long-prompt case. Logit accuracy at
longer prompts is untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no OLMoE weights:

- `test_olmoe_cpu.py`: the entry point and the registration contract, the
  config mapping, the factory rejections, the model at TP 8 on the meta device
  (shapes, KV spec, and weight mappings against the 3,219 tensors of the
  published checkpoint), the expert, QK-norm and router weight loaders at TP 8,
  the prefill KV write with padding slots (-1), and the router against the HF
  OLMoE router.
- `test_tiny_olmoe_e2e.py`: a random-weight tiny OLMoE checkpoint served
  through vLLM in CPU mode at TP 2 and LNC 2 (model build, `load_weights`,
  prefill, decode with the decode attention mask built for 2 KV heads per
  rank, sampling), with the logits checked against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/olmoe/test/unit/ -v --timeout=1800
```

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Model configuration

The architecture class is `OlmoeForCausalLM` (`src/factory.py` validates the
config and selects `src/model.py`). The experts run with tensor parallelism:
every rank holds all 64 experts with 1/8 of the expert intermediate size.
There is no expert parallelism. The router weight and the router logits are
FP32 in prefill and in decode.

### Exceptions

- **Other parallel layouts:** TP degrees other than 8, LNC 1, expert
  parallelism and more than one node are untested.
- **Trn3 and other plugin versions:** untested. The code in this folder is for
  vLLM Neuron 0.32.0.1.3.0.
- **Quantization and the FP8 KV cache:** weight quantization is not supported.
  The FP8 KV cache path is in the code and is untested.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller token budget when
  segmented prefill is off.
- **Context:** the runs use the 4,096-token model length of the checkpoint.
  The logits are validated for two prompts of 29 and 24 tokens only. Logit
  accuracy at longer prompts, up to 4,096 tokens, is untested. A longer
  `--max-model-len` needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and is untested.
- **LoRA, speculative decoding, sampled (non-greedy) on-device sampling:**
  untested.
- **No dataset evaluation and no performance figures.**
