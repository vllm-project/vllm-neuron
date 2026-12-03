# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the MiniCPM3 contrib model, served through vLLM on Neuron.

The test serves ``openbmb/MiniCPM3-4B`` with the implementation in
``contrib/models/minicpm3/src/`` and compares the raw per-token logits with a
HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``), replacing vLLM's own
``MiniCPM3ForCausalLM`` entry. It loads the factory straight out of this
folder, through ``test/_local_src.py``. The offline ``LLM(...)`` path forks
the engine-core and worker processes, so they inherit the populated
``ModelRegistry``; the test fails early if ``VLLM_WORKER_MULTIPROC_METHOD``
selects another start method.

Running
-------
The checkpoint comes from ``MINICPM3_CHECKPOINT_PATH`` (a local copy at
``HF_REVISION``), or is downloaded at that revision (about 8 GB, one
``pytorch_model.bin``). The engine runs at TP 8 and LNC 1 on one
trn2.48xlarge; the HF references of the two prompts run on the host CPU
first:

    pytest contrib/models/minicpm3/test/integration/test_model.py \\
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Logit validation
----------------
Both cases serve a 2,048-token model length with ``max_num_batched_tokens``
equal to it, so each prompt is prefilled in one step. The reference is the
``MiniCPM3ForCausalLM`` built into transformers (``native_hf_model_loader``),
not the checkpoint's remote code. ``get_cached_reference_goldens`` computes
(and caches) the FP32 baseline and a BF16 pass teacher-forced along the FP32
greedy sequence, and ``multi_prompt_logit_validation`` compares them with the
vLLM logits. The test asserts ``result.passed``.
"""

import os

import pytest
import torch

from _local_src import src_package
from minicpm3_test_utils import (
    ARCHITECTURE,
    MODEL_ID,
    WORLD_SIZE,
    load_hf_config,
    native_hf_model_loader,
    resolve_checkpoint,
)

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The bf16 dense-golden tolerance map of the template. The argmax
# (divergence) lower bound stays strict at 1e-5 — a nonzero divergence is a
# real correctness bug and must not be widened to hide it. The per-K upper
# bounds bound the allowed top-K logit drift.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# TP 8 on one trn2.48xlarge: 40 attention heads, so 5 heads per rank. MLA
# expands K and V per head, so each rank also holds 5 KV heads.
TENSOR_PARALLEL_SIZE = WORLD_SIZE

# LNC 1 (the default), set explicitly: on Kubernetes the Neuron device plugin
# sets NEURON_LOGICAL_NC_CONFIG, which vLLM Neuron keeps unless
# logical_nc_config is given.
LOGICAL_NC_CONFIG = 1

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Fail unless the engine's child processes will inherit this registry.

    Under ``spawn`` the architecture resolves to vLLM's own class in the
    engine core and the workers, and the run fails inside a worker.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. This test registers "
            f"{ARCHITECTURE} in the test process, which only reaches the engine "
            "core and the workers when they are forked from it. Unset the "
            "variable (the default is fork), or install this folder with "
            "pip install -e contrib/models/minicpm3."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    The factory is registered as a class object, not as a ``"module:Class"``
    string: vLLM resolves a string registration by import, and a module that
    was loaded by file location cannot be imported by name.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with three changes,
    all needed for this checkpoint:

    * The model scores 73,448 ids, but the tokenizer reports a base
      ``vocab_size`` of 73,440 (73,448 entries with the added tokens). The
      plugin helper requests ``tokenizer.vocab_size`` logprobs and sizes each
      row from the largest id it gets back, so the rows can get different
      lengths and ``torch.stack`` fails before any validation runs. This
      function requests all ``vocab_size`` ids of the model config and builds
      each row with that width, the width of the HF reference.
    * ``detokenize=False``: vLLM would otherwise decode every one of the
      73,448 logprob ids to a string at each step. The comparison reads only
      the logits.
    * ``ignore_eos=True``: the HF reference decodes exactly ``output_length``
      tokens, so the vLLM run must not stop early on an end-of-sequence token.

    Args:
        llm: The running vLLM ``LLM``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``config.vocab_size``).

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
            logprobs=vocab_size,
            detokenize=False,
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.logprobs) == output_length, (
                f"Got {len(completion.logprobs)} logprob steps, expected "
                f"{output_length}."
            )
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                assert len(logprob_dict) == vocab_size, (
                    f"Step {step} returned {len(logprob_dict)} logprobs, expected "
                    f"all {vocab_size}. Check max_logprobs=-1."
                )
                row = torch.full((vocab_size,), -float("inf"))
                row[torch.tensor(list(logprob_dict.keys()))] = torch.tensor(
                    [lp.logprob for lp in logprob_dict.values()]
                )
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# Batch 1, and batch 4 with four copies of each prompt, at a 2,048-token model
# length. Each pair compiles its own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the contributed model through vLLM and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoTokenizer
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    _register_model()
    checkpoint = resolve_checkpoint()

    # Compute (or load from cache) the HuggingFace reference logits for
    # PROMPTS. The checkpoint's config.json maps to remote code written for
    # transformers 4.41, which does not import on the transformers 5.17 of
    # vLLM Neuron 0.32.0.1.3.0, so the reference is the transformers built-in
    # MiniCPM3ForCausalLM. The checkpoint stores BF16 weights and the engine
    # serves BF16, so the same-dtype reference is BF16.
    model_config = load_hf_config(checkpoint, attn_implementation="sdpa")
    model_config.torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` builds the golden cache key, ``model_checkpoint`` is what the
    # reference loads, and ``golden_variant`` keeps these goldens apart from
    # any cached with the default (remote-code) loader.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        model_loader=native_hf_model_loader,
        golden_variant="transformers_builtin_minicpm3",
    )
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    print(f"Prompt lengths: {[len(prompt[0]) for prompt in prompts_input_ids]}")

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
    # generation_config="vllm" keeps the sampling defaults of the checkpoint's
    # generation_config.json (temperature 0.8, top_p 0.8) out of the requests.
    #
    # max_num_batched_tokens equals the model length, so each prompt is
    # prefilled in one step. The two bucket lists pin compilation to the one
    # shape this case uses.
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
        generation_config="vllm",
        additional_config={
            "logical_nc_config": LOGICAL_NC_CONFIG,
            "neuron_config": {
                "quantization": "bf16",
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [seq_len],
                "num_seqs_buckets": [batch_size],
            },
        },
    )
    try:
        generate_fn = _full_vocab_generate_fn(
            llm, OUTPUT_LENGTH, model_config.vocab_size
        )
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
