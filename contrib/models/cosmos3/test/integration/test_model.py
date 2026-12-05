# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Cosmos3 text decoder contrib model on Neuron.

The test serves ``nvidia/Cosmos3-Nano`` (the text decoder of
``Cosmos3ForConditionalGeneration``, text prompts only) with the
implementation in ``contrib/models/cosmos3/src/`` and compares the raw
per-token logits with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM ships its own
class for ``Cosmos3ForConditionalGeneration``; the registration replaces it.
The engine core and the workers are forked from this process and inherit the
populated registry. A spawned process would resolve vLLM's own class, so the
test requires the ``fork`` start method.

Running
-------
The test needs 8 logical NeuronCores at LNC 1 on one trn2.48xlarge:

    pytest contrib/models/cosmos3/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Set ``COSMOS3_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the configs, the tokenizer, ``transformer/``
and ``vision_encoder/`` of that revision (about 31.5 GB) from the HuggingFace
Hub. A first run computes the HF references and compiles the graphs, which
takes longer than the vLLM and compiler default timeouts, so the test raises
them (``_COMPILE_TIMEOUTS``) unless they are set.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits
on the host CPU with transformers' ``Cosmos3OmniForConditionalGeneration``
and text-only input: ``fp32_logits`` is the FP32 baseline, and
``dtype_logits`` is a BF16 pass teacher-forced along the FP32 greedy sequence.
Each case prefills every prompt in one step and decodes ``OUTPUT_LENGTH``
tokens. ``multi_prompt_logit_validation`` compares the Neuron logits with both
references, and the test asserts ``result.passed``.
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
    name = "contrib_cosmos3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Cosmos3ForConditionalGeneration"

MODEL_ID = "nvidia/Cosmos3-Nano"
# The HF revision that the tests and the README pin.
REVISION = "45666784803b3a7ad577e0def405f9afcc3bddb2"
# A local snapshot of REVISION. When it is unset, the test downloads REVISION.
CHECKPOINT_ENV = "COSMOS3_CHECKPOINT_DIR"

# 32 Q heads and 8 KV heads. TP 8 gives each rank 4 Q heads and 1 KV head,
# and 1536 of the 12288 MLP columns.
TENSOR_PARALLEL_SIZE = 8
# The LNC degree. vLLM Neuron 0.32 defaults to LNC 1; the test sets it
# explicitly, so the environment of the run does not change it.
LOGICAL_NC_CONFIG = 1

# The prompts to validate. The HF reference logits are computed from these
# same prompts, so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map. The argmax (divergence) lower bound
# stays strict at 1e-5: a nonzero divergence is a real correctness bug and
# must not be widened to hide it. The per-K upper bounds bound the allowed
# top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The first start compiles the graphs and computes the HF references, and
# vLLM's defaults (600 s for the engine start, 600 s for the compile of one
# graph, 300 s for one model execution) are too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# The files that the engine and the reference read: the configs, the
# tokenizer, the text decoder (transformer/) and, for the HF reference, the
# vision tower (vision_encoder/). The VAE and the sound tokenizer weights are
# not read.
_CHECKPOINT_PATTERNS = [
    "*.json",
    "merges.txt",
    "transformer/*.safetensors",
    "vision_encoder/*.safetensors",
]

# Deterministic results across runs.
torch.manual_seed(42)


# =============================================================================
# Test helpers
# =============================================================================


def _checkpoint_dir() -> str:
    """Return a local directory with the files of REVISION.

    The engine loads the weights from this directory, so the test runs the
    pinned weights whatever the default branch of the Hub repository holds.
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        if not os.path.isfile(os.path.join(local, "config.json")):
            pytest.fail(
                f"{CHECKPOINT_ENV}={local} has no config.json. Set it to a local "
                f"snapshot of {MODEL_ID} at revision {REVISION}."
            )
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=_CHECKPOINT_PATTERNS
    )


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``Cosmos3ForConditionalGeneration`` class,
    which has no ``from_configs``.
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
    gets back. The Cosmos3 tokenizer's ``vocab_size`` (151,643) is smaller than
    the 151,936 ids that the model scores, so each step would return a
    different subset and rows of different lengths. This function requests all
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
    """Serve the Cosmos3 text decoder through vLLM on Neuron and validate its logits.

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

    # Register the contrib architecture before the engine builds the model.
    # Pass the class, not a "module:Class" string: vLLM inspects a string
    # entry by importing the module in a new subprocess, which cannot import a
    # module loaded from a file location.
    ModelRegistry.register_model(
        ARCHITECTURE, _local_src.load().Cosmos3ForConditionalGeneration
    )

    checkpoint = _checkpoint_dir()
    model_config = AutoConfig.from_pretrained(checkpoint)
    # The goldens take their target dtype from ``model_config.torch_dtype``
    # (bfloat16 when it is unset). The checkpoint's config.json sets bfloat16
    # in text_config, the dtype that the engine serves.
    assert model_config.get_text_config().dtype == torch.bfloat16
    model_config.dtype = torch.bfloat16
    vocab_size = model_config.get_text_config().vocab_size
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Compute (or load from cache) the HuggingFace reference logits for PROMPTS.
    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # when the checkpoint is a local snapshot. ``golden_variant`` keys the
    # cache to the pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"rev_{REVISION[:12]}",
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
    # uses.
    llm = LLM(
        model=checkpoint,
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
