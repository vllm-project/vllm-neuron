# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Ovis2 text decoder contrib model on Neuron.

The test serves ``AIDC-AI/Ovis2-1B`` (the Qwen2 text decoder of the
checkpoint) through vLLM with the ``vllm-neuron`` plugin and compares the raw
per-token logits with a HuggingFace golden reference, in the shape of the
template test in ``contrib/models/template/test/integration/test_model.py``.
The prompts are text only: this folder does not implement the visual
tokenizer.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``Ovis``; the registration replaces it. The
registration reaches the engine core and the workers because they are forked
from this process and inherit its registry. A spawned process would resolve
vLLM's own class, so the test requires the ``fork`` start method.

Prompts and lengths
-------------------
Both cases run the two short prompts of ``PROMPTS`` (6 and 11 tokens with the
checkpoint's tokenizer), each followed by ``OUTPUT_LENGTH`` generated tokens,
at a 2048-token model length. ``max_num_batched_tokens`` is also 2048, so each
prompt prefills in one step and segmented prefill stays off. The Qwen2 decoder
of Ovis2-1B has full causal attention on every layer (``use_sliding_window`` is
false, and there is no ALiBi and no chunked or local attention), so the test
has no long-prompt case. Logit accuracy at longer prompts is untested.

Golden reference
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits
on the host CPU: ``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a
BF16 pass teacher-forced along the FP32 greedy sequence. The reference model is
``transformers``' ``Qwen2ForCausalLM`` built from the ``llm_config`` of the
checkpoint, with its ``llm.*`` tensors (``test/ovis_reference.py``), because
the checkpoint's own Ovis model code is remote code. ``golden_variant`` keeps
the cache key apart from a reference of the full model.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It is
true when every prompt passes the two-way check against ``TOL_MAP``, or when
the aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

Running
-------
The test runs at TP 2 and LNC 1 (``logical_nc_config`` 1, the default of vLLM
Neuron 0.32.0.1.3.0, set explicitly here). That is 2 logical NeuronCores, which
are 2 physical NeuronCores of one trn2.48xlarge node:

    pytest contrib/models/ovis/test/integration/test_model.py \
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Set ``OVIS2_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, vLLM and the reference download the checkpoint (about 2.5 GB) from
the HuggingFace Hub. A first run computes the HF references on the host CPU and
compiles the graphs, which can take longer than the vLLM and compiler default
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
    name = "contrib_ovis_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ovis_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Ovis"

MODEL_ID = "AIDC-AI/Ovis2-1B"
# The HF revision that the tests and the README pin.
REVISION = "642d0807bf09b89ed52ea97230ceab26c9a6ed2d"
# A local snapshot of REVISION, or the Hub id.
MODEL_PATH = os.environ.get("OVIS2_CHECKPOINT_DIR", MODEL_ID)
# Pin the Hub id to REVISION. A local snapshot has no Hub revision, so use None.
_REVISION = REVISION if MODEL_PATH == MODEL_ID else None

# 14 Q heads and 2 KV heads. TP 2 gives each rank 7 Q heads and 1 KV head.
TENSOR_PARALLEL_SIZE = 2
# The LNC degree. vLLM Neuron 0.32 defaults to 1, but a Kubernetes device
# plugin can set NEURON_LOGICAL_NC_CONFIG=2, so the test sets it explicitly.
# At LNC 1 each rank has one physical NeuronCore and 12 GiB of HBM; the BF16
# weights of the text decoder take less than 1 GB per rank at TP 2.
LOGICAL_NC_CONFIG = 1

# Prompts to validate (6 and 11 tokens). The HF reference logits come from
# these same prompts, so no expected text or logits are hard-coded here.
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

# The first start compiles the graphs and computes the HF references, and
# vLLM's defaults (600 s for the engine start, 600 s for the compile of one
# graph, 300 s for one model execution) can be too short for that.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``Ovis`` class, which has no ``from_configs``.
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

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes.
    That helper requests ``tokenizer.vocab_size`` logprobs and sizes each row
    from the largest id it gets back. The Ovis2 tokenizer has 151,643 base
    tokens, and the model scores 151,936 ids, so each step would return a
    different subset and rows of different lengths. This function requests all
    ``vocab_size`` ids and builds each row with that length, the width of the
    HF reference. It also sets ``ignore_eos``: the HF reference always decodes
    ``output_length`` tokens, so vLLM must not stop early at an
    end-of-sequence id. ``multi_prompt_logit_validation`` and ``TOL_MAP`` do
    not change.

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in input_ids]
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            ignore_eos=True,
            logprobs=vocab_size,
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


# Batch 1 and batch 4 (four copies of each prompt, through
# replicate_to_batch_size) at a 2048-token model length. Each pair compiles its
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
    """Serve the Ovis2 text decoder through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of copies of each prompt in one batch.
        seq_len: Maximum model (context + generation) length to configure.
    """
    from transformers import AutoTokenizer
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
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().Ovis)

    checkpoint_dir = _reference.resolve_checkpoint_dir()
    llm_config = _reference.read_config_json()["llm_config"]
    # The goldens take their target dtype from this config: bfloat16, the
    # dtype of the checkpoint and of the engine.
    model_config = _reference.hf_qwen2_config(llm_config)
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = llm_config["vocab_size"]
    # The tokenizer is a plain Qwen2 tokenizer. trust_remote_code=False keeps
    # transformers from asking about the remote code of the model config.
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, revision=_REVISION, trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when MODEL_PATH points at a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint_dir,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=f"qwen2_text_decoder-rev-{REVISION[:12]}",
        model_loader=_reference.load_text_reference,
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]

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
    # step. The two bucket lists pin compilation to the one prefill shape and
    # the one decode batch this case uses.
    llm = LLM(
        model=MODEL_PATH,
        revision=_REVISION,
        tokenizer_revision=_REVISION,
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
