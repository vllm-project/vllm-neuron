# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the DeepSeek-OCR text decoder contrib model on Neuron.

The test serves ``deepseek-ai/DeepSeek-OCR`` (the text decoder and the LM
head) through vLLM on Neuron and compares the raw per-token logits with a
golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does. Each prompt
prefills in one step and decodes ``OUTPUT_LENGTH`` tokens. The decoder has
full attention only, so there is no long-prompt case.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test loads
the factory from ``src/`` through ``test/_local_src.py`` and registers it with
``ModelRegistry`` before it builds the engine (option 1 in
``contrib/README.md``). This replaces vLLM's own multimodal class for
``DeepseekOCRForCausalLM``. The engine core and the workers inherit the
registration because they are forked from this process; a spawned child would
resolve vLLM's class, so the test requires the ``fork`` start method.

Golden reference
----------------
``get_cached_reference_goldens`` computes (and caches) the reference logits on
the host CPU: ``fp32_logits`` is the FP32 greedy baseline, and
``dtype_logits`` is a BF16 pass teacher-forced along the FP32 greedy sequence.
The checkpoint's HF modeling code has no ``AutoModelForCausalLM`` entry, and
the transformers ``DeepseekV2ForCausalLM`` implements only the latent-attention
variant, so the test passes the ``model_loader`` of
``test/deepseek_ocr_reference.py``, an independent PyTorch transcription of the
upstream DeepseekV2 text decoder without latent attention.

Running
-------
The test needs 2 NeuronCores at LNC 1 on one trn2.48xlarge:

    pytest contrib/models/deepseek_ocr/test/integration/test_model.py \
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Set ``DEEPSEEK_OCR_CHECKPOINT_DIR`` to a local snapshot of the pinned
revision; without it, the test downloads that revision (about 6.7 GB) from the
HuggingFace Hub.
"""

import importlib.util
import os
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_deepseek_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("deepseek_ocr_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "DeepseekOCRForCausalLM"

MODEL_ID = "deepseek-ai/DeepSeek-OCR"
# The HF revision that the tests and the README pin.
REVISION = "9f30c71f441d010e5429c532364a86705536c53a"

# TP 2 gives each rank 5 Q heads, 5 KV heads and half of the intermediate
# dimension of every MLP and expert.
TENSOR_PARALLEL_SIZE = 2
# Set explicitly: a Kubernetes device plugin can set NEURON_LOGICAL_NC_CONFIG=2.
LOGICAL_NC_CONFIG = 1

# The prompts to validate. The reference logits are computed from these same
# prompts, so no expected text or logits are hard-coded here.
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

# The first start compiles the graphs and computes the references, which can
# exceed vLLM's default timeouts. Applied only where the variable is unset.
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

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``DeepseekOCRForCausalLM`` class, which has no
    ``from_configs``.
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
    ``tokenizer.vocab_size`` logprobs, but the DeepSeek-OCR tokenizer has
    128,000 base tokens and the model scores 129,280 ids. This function
    requests all ``vocab_size`` ids and builds every row at that width, the
    width of the reference. ``ignore_eos`` matches the reference, which decodes
    ``output_length`` tokens without stopping.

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
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.logprobs) == output_length, (
                f"vLLM returned {len(completion.logprobs)} steps, expected "
                f"{output_length}."
            )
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
# model length. Each pair compiles its own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 2048),
        (4, 2048),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve the DeepSeek-OCR text decoder through vLLM on Neuron and validate its logits.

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

    # Pass the class, not a "module:Class" string: vLLM inspects a string
    # entry by importing it in a new subprocess, which cannot import a module
    # loaded from a file location.
    ModelRegistry.register_model(ARCHITECTURE, _local_src.load().DeepseekOCRForCausalLM)

    # A local snapshot of REVISION: DEEPSEEK_OCR_CHECKPOINT_DIR, or a download.
    assert _reference.REVISION == REVISION
    model_path = _reference.resolve_checkpoint_dir()
    text_config = _reference.text_config_dict(model_path)
    # The reference reads config.json itself; the goldens need only the dtype.
    assert text_config["torch_dtype"] == "bfloat16"
    model_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    vocab_size = text_config["vocab_size"]
    # A plain LlamaTokenizerFast; trust_remote_code=False skips the prompt
    # about the config's remote code.
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Compute (or load from cache) the reference logits for PROMPTS.
    # ``model_id`` only keys the golden cache.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=_reference.GOLDEN_VARIANT,
        model_loader=_reference.load_text_reference,
    )

    # Four of these arguments are required by logit validation, not optional
    # tuning. Do not remove them:
    #   * max_logprobs=-1 gathers the full vocabulary instead of a top-K slice.
    #   * logprobs_mode="raw_logits" returns raw logits. Without it vLLM returns
    #     normalized log-probabilities, which do not match the reference.
    #   * async_scheduling=False keeps logprobs available. The async path returns
    #     before it computes logprobs, so generate_fn gets no logits.
    #   * on_device_sampling_config={"all_greedy": True} makes sampling greedy
    #     and deterministic, so a rerun compares the same token sequence.
    #
    # max_num_batched_tokens equals seq_len, so each prompt prefills in one
    # step. The two bucket lists pin compilation to the one shape this case
    # uses.
    llm = LLM(
        model=model_path,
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
