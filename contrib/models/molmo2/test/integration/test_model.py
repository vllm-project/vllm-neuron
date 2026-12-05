# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Molmo2 text decoder contrib model on Neuron.

The test serves ``allenai/Molmo2-8B`` (the text decoder and its ``lm_head``)
through vLLM with the ``vllm-neuron`` plugin and compares the raw per-token
logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the factory from ``src/`` (loaded through ``test/_local_src.py``)
with ``ModelRegistry`` before it builds the engine (option 1 in
``contrib/README.md``). It also registers the config class of
``src/hf_config.py`` for the ``molmo2`` model type, so that the checkpoint
config parses without its remote code. vLLM's engine core and workers inherit
both registrations only when they are forked, so the test requires the
``fork`` start method.

Prompts and golden reference
----------------------------
Two short text prompts; each case prefills every prompt in one step and
decodes ``OUTPUT_LENGTH`` tokens. ``get_cached_reference_goldens`` computes
(and caches) the HF reference logits on the host CPU: ``fp32_logits`` is the
FP32 baseline, and ``dtype_logits`` is a BF16 pass teacher-forced along the
FP32 greedy sequence. The reference model is ``transformers``'
``Qwen3ForCausalLM`` with the checkpoint's text tensors remapped to the Qwen3
names and the full two-part token embedding
(``molmo2_reference.load_hf_text_model``). That is what the checkpoint's own
model computes for token ids without image inputs. The BF16 pass casts the
weights only: the RoPE inverse frequencies stay FP32, as in a
``from_pretrained(dtype=torch.bfloat16)`` load of the checkpoint's model.
``golden_variant`` keeps the cache key apart from goldens of other reference
loaders. The test asserts ``result.passed`` of
``multi_prompt_logit_validation``.

Running
-------
The test needs 16 NeuronCores at LNC 1 on one trn2.48xlarge:

    pytest contrib/models/molmo2/test/integration/test_model.py \
        -v -s --timeout=10800 > /tmp/test_output.txt 2>&1

Set ``MOLMO2_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the snapshot (about 35 GB, FP32) from the
HuggingFace Hub, without the checkpoint's Python files. A first run compiles
the graphs, so the test raises the vLLM and compiler timeouts
(``_COMPILE_TIMEOUTS``) unless they are set.
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_molmo2_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("molmo2_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Molmo2ForConditionalGeneration"

MODEL_ID = "allenai/Molmo2-8B"
# The HF revision that the tests and the README pin.
REVISION = "e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b"
# A local snapshot of REVISION. Without it, the test downloads REVISION.
CHECKPOINT_ENV = "MOLMO2_CHECKPOINT_DIR"

# 32 Q heads and 8 KV heads. TP 16 gives each rank 2 Q heads and 1 KV head,
# and each KV head is on 2 ranks.
TENSOR_PARALLEL_SIZE = 16
# Set LNC 1 explicitly: a Kubernetes device plugin can set
# NEURON_LOGICAL_NC_CONFIG=2.
LOGICAL_NC_CONFIG = 1

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here. The genome
# sentence replaces the template prompt "The color of the sky is": on that
# prompt the FP32 logits of this checkpoint are themselves outside TOL_MAP
# against its CPU BF16 reference (K50 0.0524 at generated token 10). On the
# genome sentence they are within it (K5 0.0252, K50 0.0304), and on the
# printing-press prompt too (K5 0.0277, K50 0.0203).
PROMPTS = [
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5: a nonzero divergence is a real correctness bug. The
# per-K upper bounds bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The cache key of the goldens of this reference loader.
GOLDEN_VARIANT = "molmo2_text_qwen3_reference_fp32_rope"

# The first start compiles the graphs, and vLLM's defaults (600 s for the
# engine start, 600 s for the compile of one graph, 300 s for one model
# execution) can be too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


# =============================================================================
# Test helpers
# =============================================================================


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registrations reach the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    them: it finds vLLM's own class for ``Molmo2ForConditionalGeneration`` and
    no local config class for ``molmo2``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The tokenizer of this checkpoint reports 151,643 base tokens,
    and the model scores 151,936 ids, so each step would return a different
    subset and rows of different lengths. This function requests all
    ``vocab_size`` ids and builds each row with that length, the width of the
    HF reference.

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in input_ids]
        sampling_params = SamplingParams(
            temperature=0, max_tokens=output_length, logprobs=vocab_size
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                assert len(logprob_dict) >= vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                ids = torch.tensor(list(logprob_dict.keys()))
                values = torch.tensor([lp.logprob for lp in logprob_dict.values()])
                keep = ids < vocab_size
                row[ids[keep]] = values[keep]
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# Batch 1 and batch 4 (through ``replicate_to_batch_size``) at a 2048-token
# model length. Each pair compiles its own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the Molmo2 text decoder on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, ModelRegistry

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")
    _require_fork_start_method()
    for key, value in _COMPILE_TIMEOUTS.items():
        os.environ.setdefault(key, value)

    # Register the config class and the contrib architecture before the engine
    # parses the config and builds the model. Pass the class, not a
    # "module:Class" string: vLLM inspects a string entry by importing the
    # module in a new subprocess, which cannot import a module loaded from a
    # file location.
    _reference.register_config_class()
    ModelRegistry.register_model(
        ARCHITECTURE, _local_src.load().Molmo2ForConditionalGeneration
    )

    # A local directory with the files of REVISION: the snapshot in
    # MOLMO2_CHECKPOINT_DIR, or a download of REVISION. The engine and the
    # reference both load it, so both use the pinned weights.
    assert (
        _reference.REVISION == REVISION and _reference.CHECKPOINT_ENV == CHECKPOINT_ENV
    )
    checkpoint_dir = _reference.resolve_checkpoint_dir()

    # trust_remote_code=False: the registered config class parses the config,
    # and the tokenizer loads from tokenizer.json, so no remote code runs.
    model_config = AutoConfig.from_pretrained(checkpoint_dir, trust_remote_code=False)
    assert type(model_config).__name__ == "Molmo2HFConfig"
    # The goldens take their target dtype from this config. The checkpoint
    # stores FP32 weights and the engine serves BF16, so the same-dtype
    # reference must be BF16.
    model_config.torch_dtype = torch.bfloat16
    vocab_size = model_config.text_config.vocab_size
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # ``model_id`` only builds the golden cache key, so it stays the Hub id.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint_dir,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=_reference.load_hf_text_model,
    )

    # Four of these arguments are required by logit validation, not optional
    # tuning. Do not remove them:
    #   * max_logprobs=-1 gathers the full vocabulary instead of a top-K slice.
    #   * logprobs_mode="raw_logits" returns raw logits. Without it vLLM returns
    #     normalized log-probabilities, which do not match the HF reference.
    #   * async_scheduling=False keeps logprobs available. The async path returns
    #     before it computes logprobs, so generate_fn gets no logits.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic, so a rerun compares the same token sequence.
    #
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The two bucket lists pin compilation to the one shape this case
    # uses. dtype="bfloat16" is the serving dtype of the FP32 checkpoint.
    llm = LLM(
        model=checkpoint_dir,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=seq_len,
        max_num_batched_tokens=seq_len,
        max_num_seqs=batch_size,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [seq_len],
                "num_seqs_buckets": [batch_size],
            },
        },
    )
    try:
        generate_fn = _full_vocab_generate_fn(llm, OUTPUT_LENGTH, vocab_size)
        prompts_input_ids = [
            [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
        ]
        result = multi_prompt_logit_validation(
            prompts_input_ids=prompts_input_ids,
            generate_fn=generate_fn,
            prompts_expected_logits=cached_goldens["dtype_logits"],
            prompts_baseline_logits=cached_goldens["fp32_logits"],
            colorize=True,
            replicate_to_batch_size=batch_size,
            tol_map=TOL_MAP,
        )
        assert result.passed, (
            f"Logit validation failed for parameters: {batch_size=}, {seq_len=}"
        )
    finally:
        llm.llm_engine.engine_core.shutdown()

    print(f"Test passed for parameters: {batch_size=}, {seq_len=}")
