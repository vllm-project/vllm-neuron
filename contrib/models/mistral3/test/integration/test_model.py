# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Mistral-Small-3.1 contrib model on Neuron.

The test serves ``mistralai/Mistral-Small-3.1-24B-Instruct-2503`` (text input)
through vLLM with the ``vllm-neuron`` plugin and compares the raw per-token
logits with a CPU golden reference, in the shape of the template test in
``contrib/models/template/test/integration/test_model.py``.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``Mistral3ForConditionalGeneration``; the registration
replaces it. The registration reaches the engine core and the workers because
they are forked from this process and inherit its registry. A spawned process
would resolve vLLM's own class, so the test requires the ``fork`` start
method.

Prompts and lengths
-------------------
The two short prompts of ``PROMPTS``, each followed by ``OUTPUT_LENGTH``
generated tokens, in a 2048-token model length. ``max_num_batched_tokens`` is
also 2048, so each prompt prefills in one step. The text decoder has full
causal attention on every layer (``sliding_window`` is null, and there is no
ALiBi and no chunked or local attention), so the test has no long-prompt case.
Logit accuracy at longer contexts is untested.

Golden reference
----------------
``get_cached_reference_goldens`` runs the transformers
``Mistral3ForConditionalGeneration`` on the host CPU (the plugin's default
reference loader), from the HuggingFace-format shards of the checkpoint:
``fp32_logits`` is the FP32 greedy baseline, and ``dtype_logits`` is a BF16
pass teacher-forced along the FP32 greedy sequence. BF16 is the dtype of the
checkpoint and of the engine.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It is
true when every prompt passes the two-way check against ``TOL_MAP``, or when
the aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

Running
-------
The test runs at TP 16 and LNC 1 (``logical_nc_config`` 1, the default of vLLM
Neuron 0.32) on one trn2.48xlarge: 16 of the 128 logical NeuronCores, with
12 GiB of HBM per rank:

    pytest contrib/models/mistral3/test/integration/test_model.py \
        -v -s --timeout=18000 > /tmp/test_output.txt 2>&1

Set ``MISTRAL3_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the HuggingFace-format files of the pinned
revision (about 48 GB) from the HuggingFace Hub. A first run computes the
references on the host CPU (the FP32 pass needs about 100 GB of host memory)
and compiles the graphs, which takes longer than the vLLM and compiler default
timeouts, so the test raises them (``_COMPILE_TIMEOUTS``) unless they are set.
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
    name = "contrib_mistral3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("mistral3_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Mistral3ForConditionalGeneration"

MODEL_ID = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
# The HF revision that the tests and the README pin. Without
# MISTRAL3_CHECKPOINT_DIR, the test downloads this revision and serves the
# local snapshot.
REVISION = "6422280d08bb8453a133c022ef110d6fdef41559"
assert REVISION == _reference.REVISION

# 32 Q heads and 8 KV heads. TP 16 gives each rank 2 Q heads and 1 KV head
# (each KV head on 2 ranks).
TENSOR_PARALLEL_SIZE = 16
# The LNC degree. vLLM Neuron 0.32 defaults to 1, where a rank has 12 GiB of
# HBM. The BF16 text weights are about 3 GB per rank at TP 16, so LNC 1 fits.
# The test sets the degree explicitly, so that a different environment default
# does not change the setup.
LOGICAL_NC_CONFIG = 1

# Prompts to validate. The reference logits come from these same prompts, so
# no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the contrib template. The argmax
# (divergence) lower bound stays strict at 1e-5: a nonzero divergence is a
# real correctness bug and must not be widened to hide it. The per-K upper
# bounds bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# The first start compiles the 40-layer prefill and decode graphs, and the
# references run first. vLLM's defaults (600 s for the engine start, 600 s for
# the compile of one graph, 300 s for one model execution) are too short for
# that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "10800",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``Mistral3ForConditionalGeneration`` class,
    which has no ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


# Batch 1 and batch 4 at the 2048-token model length. Each pair compiles its
# own graphs, so the list stays short.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve Mistral-Small-3.1 through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, ModelRegistry

    from vllm_neuron.accuracy import (
        create_offline_vllm_generate_fn,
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
        ARCHITECTURE, _local_src.load("factory").Mistral3ForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    assert config["torch_dtype"] == "bfloat16"
    model_config = AutoConfig.from_pretrained(model_path)
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    vocab_size = config["text_config"]["vocab_size"]
    # create_offline_vllm_generate_fn sizes each logit row from the tokenizer.
    assert tokenizer.vocab_size == vocab_size

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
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
    # config_format="hf" and tokenizer_mode="hf": the checkpoint also has the
    # Mistral-format files (params.json, tekken.json), and the model reads the
    # HuggingFace format. The bucket lists pin compilation to the shapes this
    # case uses: one 2048-token prefill and one decode batch size.
    llm = LLM(
        model=model_path,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        config_format="hf",
        tokenizer_mode="hf",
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
        generate_fn = create_offline_vllm_generate_fn(llm, OUTPUT_LENGTH)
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
