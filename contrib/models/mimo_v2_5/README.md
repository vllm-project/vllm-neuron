# Contrib Model: Xiaomi MiMo-V2.5 / V2.5-Pro / V2.6 (text decoder)

`MiMoV2ForCausalLM` served with vLLM on AWS Trainium through the `vllm-neuron`
plugin. One package covers four checkpoints that share the architecture string:
MiMo-V2.5, MiMo-V2.5-Pro, MiMo-V2.6-Flash-RL and MiMo-V2.6-Pro-RL. The text
decoder only is built. See [`src/README.md`](src/README.md) for the architecture,
weight handling and kernels.

> **Note:** Contrib models are community contributions and may have limited
> testing compared to the officially-supported models under `vllm_neuron/model/`.

## Usage

Requires vllm-neuron 0.32.0.1.3.0 (vLLM 0.32.0, Neuron SDK 2.34) on a
trn2.48xlarge. The reference layout is TP=64 / EP=64 at **LNC=2**. vllm-neuron
0.32 defaults to LNC=1, so pass `"logical_nc_config": 2` (or set
`NEURON_LOGICAL_NC_CONFIG=2`).

These settings are required:

- `--hf-overrides '{"quantization_config": null, "vision_config": null}'`.
  Without them, vLLM derives `quantization="fp8"`, which the Neuron platform
  rejects, and rewrites the architecture to `MiMoV2OmniForCausalLM`. The loaders
  dequantize the checkpoint themselves.
- `"quantization": "bf16"` in `neuron_config`.
- `--disable-hybrid-kv-cache-manager` and `--no-enable-prefix-caching`.

### Serve with the OpenAI-compatible server

Install the folder as a package. Its `vllm.general_plugins` entry point registers
the model in every vLLM process:

```bash
pip install -e contrib/models/mimo_v2_5

vllm serve XiaomiMiMo/MiMo-V2.5 \
    --served-model-name MiMo-V2.5 \
    --tensor-parallel-size 64 --enable-expert-parallel \
    --max-model-len 1024 --max-num-batched-tokens 1024 --max-num-seqs 32 \
    --disable-hybrid-kv-cache-manager --no-enable-prefix-caching \
    --trust-remote-code \
    --hf-overrides '{"quantization_config": null, "vision_config": null}' \
    --additional-config '{"logical_nc_config": 2,
      "neuron_config": {"quantization": "bf16", "ep_degree": 64,
        "num_batched_tokens_buckets": [1024], "num_seqs_buckets": [32],
        "on_device_sampling_config": {"all_greedy": true}},
      "encoder_neuron_config": {"num_encoder_input_buckets": [2048]}}'
```

On an instance without EFA, also set `NEURON_SKIP_EFA_AFFINITY=1`.

The same command serves the other checkpoints: replace the model with
`XiaomiMiMo/MiMo-V2.5-Pro`, `XiaomiMiMo/MiMo-V2.6-Flash-RL` or
`XiaomiMiMo/MiMo-V2.6-Pro-RL`. For single-stream latency, use a batch-1 graph
(`--max-num-seqs 1`, `"num_seqs_buckets": [1]`) with `"ep_degree": 4`. Decode
then reads only the routed experts' slices.

### Offline inference with the Python API

```python
from vllm import LLM, ModelRegistry, SamplingParams

from mimo_v2_5 import ARCHITECTURE, MiMoV2ForCausalLM

ModelRegistry.register_model(ARCHITECTURE, MiMoV2ForCausalLM)


def text_only(config):
    for key in ("quantization_config", "vision_config"):
        if hasattr(config, key):
            delattr(config, key)
    return config


llm = LLM(
    model="XiaomiMiMo/MiMo-V2.5",
    tensor_parallel_size=64,
    enable_expert_parallel=True,
    max_model_len=1024,
    max_num_batched_tokens=1024,
    max_num_seqs=1,
    enable_prefix_caching=False,
    disable_hybrid_kv_cache_manager=True,
    trust_remote_code=True,
    hf_overrides=text_only,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "quantization": "bf16",
            "ep_degree": 64,
            "num_batched_tokens_buckets": [1024],
            "num_seqs_buckets": [1],
            "on_device_sampling_config": {"all_greedy": True},
        },
    },
)
print(llm.generate(["The capital of France is"],
                   SamplingParams(temperature=0.0, max_tokens=32))[0].outputs[0].text)
```

## Compatibility Matrix

| Instance / SDK | 2.34 (vllm-neuron 0.32.0.1.3.0) | 2.33 (vllm-neuron 0.29.0.1.2.0) |
|---|---|---|
| Trn3 | Not tested | Not tested |
| Trn2, MiMo-V2.5 | Working (greedy smoke; logit check needs a BF16 reference, see `test_model.py`) | Working |
| Trn2, MiMo-V2.5-Pro (fp8 experts) | Validation pending | Working |
| Trn2, MiMo-V2.6-Flash-RL (MXFP4 -> bf16 experts) | Validation pending | Working |
| Trn2, MiMo-V2.6-Pro-RL (MXFP4 -> fp8 experts) | Validation pending | Working |

## Example Checkpoints

- <https://huggingface.co/XiaomiMiMo/MiMo-V2.5> (FP8 blockwise)
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro> (FP8 blockwise, ~1 TB)
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL> (MXFP4 experts)
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL> (MXFP4 experts)

## Testing

```bash
# On a trn2.48xlarge: V2.5 logit validation + greedy smoke (any checkpoint)
MIMO_V2_5_CHECKPOINT=/path/to/checkpoint \
pytest contrib/models/mimo_v2_5/test/integration/test_model.py -v -s --timeout=10800

# CPU: fp8 expert requantization, dense fp8 experts, expert-dtype rule
python3 -m pytest contrib/models/mimo_v2_5/test/unit -q
```

For a Pro-sized checkpoint, run only `-k greedy_smoke`: its FP32 reference does
not fit in host RAM.
