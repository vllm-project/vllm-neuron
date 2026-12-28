# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the ERNIE 4.5 VL MoE contrib model, served through vLLM.

The test serves ``baidu/ERNIE-4.5-VL-28B-A3B-Thinking`` as a text model with
the implementation in ``contrib/models/ernie4_5_vl_moe/src/`` and compares
the raw per-token logits with a CPU golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test loads
the factory and the tokenizer from ``src/`` through ``test/_local_src.py``.
Before it builds the engine, it registers the factory with
``ModelRegistry.register_model`` (option 1 in ``contrib/README.md``), the
``ernie4_5_vl`` tokenizer mode with vLLM's ``TokenizerRegistry``, and the
renderer of that mode (vLLM's ``HfRenderer``) with ``plugin.register_renderer``.
The engine core and the workers inherit the registrations because they are
forked from this process. vLLM ships its own ``Ernie4_5_VLMoeForConditionalGeneration``,
so a spawned child would build vLLM's class instead; the test fails early
unless ``VLLM_WORKER_MULTIPROC_METHOD`` is unset or ``fork``.

Running
-------
The configuration below needs one trn2.48xlarge: TP 4 at LNC 2, a 2,048-token
model length, batch 1 and batch 4. The first run computes the reference
logits on the host CPU (FP32 and BF16; the FP32 pass holds about 115 GB of
text weights in host memory) and compiles the Neuron graphs, so raise the
engine-start and compile time limits::

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
    NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
        pytest contrib/models/ernie4_5_vl_moe/test/integration/test_model.py \
        -v -s --timeout=14400

Set ``ERNIE4_5_VL_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 60 GB) from the
Hugging Face Hub.

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the reference logits
with ``model_loader=load_reference_model``: the text stack of the
checkpoint's remote modeling code as a torch module that reads the
safetensors shards (``test/ernie4_5_vl_reference.py``). The installed
transformers has no class for the ``ernie4_5_moe_vl`` model type, and the
remote modeling code needs the 3D position ids of its multimodal processor.
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
returns the dense per-token vLLM logits, and ``multi_prompt_logit_validation``
compares the two. The test asserts ``result.passed``: every prompt passes its
two-way check against ``TOL_MAP``, or the aggregate sigma ratio is at most 1.0,
or the aggregate Bhattacharyya check passes.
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
    name = "contrib_ernie4_5_vl_moe_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ernie4_5_vl_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = "Ernie4_5_VLMoeForConditionalGeneration"

MODEL_ID = "baidu/ERNIE-4.5-VL-28B-A3B-Thinking"
# The HF revision that the tests and the README pin.
REVISION = "e7487b6ff5e726e21bb8bcf9af83b34a82fcdaae"
# A local snapshot of REVISION. When unset, the test downloads REVISION.
CHECKPOINT_ENV = "ERNIE4_5_VL_CHECKPOINT_DIR"
# Namespaces the cached goldens by the checkpoint revision and the reference.
GOLDEN_VARIANT = f"rev_{REVISION[:12]}_textref"

# TP 4 at LNC 2 on one trn2.48xlarge. 20 Q heads and 4 KV heads: vLLM
# requires the Q head count to divide by the TP degree, and attention is
# replicated, so each rank holds all 20 Q heads and 4 KV heads. Each rank
# holds 16 of the 64 text experts and 16 of the 64 vision experts, and a
# quarter of the dense MLP, the shared experts and the vocabulary. The weights
# take 14.1 GiB per rank, more than the 12 GiB per rank at LNC 1, so the
# test sets LNC 2 (24 GiB per rank).
TENSOR_PARALLEL_SIZE = 4
LOGICAL_NC_CONFIG = 2

# Number of tokens to decode and validate per prompt.
OUTPUT_LENGTH = 16

# The model length of both cases.
CONTEXT_LENGTH = 2048

# The prompts to validate. The reference logits come from these same prompts,
# so no expected text or logits are hard-coded here.
PROMPTS = [
    "The color of the sky is",
    "A short summary of the history of the printing press:",
]

# The bf16 dense-golden tolerance map of the template. The argmax
# (divergence) lower bound stays strict at 1e-5 on every key: a nonzero
# divergence is a real correctness bug and must not be widened to hide it.
TOL_MAP = {
    "5": (1e-5, 0.03),
    "50": (1e-5, 0.05),
    "1000": (1e-5, 0.08),
    "all": (1e-5, 0.09),
}

# Deterministic results across runs.
torch.manual_seed(42)


def _checkpoint_path() -> str:
    """Return a local directory that holds the pinned checkpoint revision."""
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["*.json", "*.py", "*.safetensors", "tokenizer.model"],
    )


def _require_fork_start_method() -> None:
    """Fail unless vLLM's child processes inherit this process's registries.

    A spawned child would resolve vLLM's own
    ``Ernie4_5_VLMoeForConditionalGeneration``, which has no ``from_configs``,
    and fail with an error that does not name the cause.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            f"This test registers {ARCHITECTURE!r} in this process, which reaches "
            f"vLLM's child processes only with the fork start method. "
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}. Unset it, or install the "
            f"folder (pip install -e contrib/models/ernie4_5_vl_moe) and serve "
            f"the model."
        )


def _register() -> str:
    """Register the factory, the tokenizer mode and its renderer in this process.

    Returns:
        The tokenizer mode.
    """
    from vllm import ModelRegistry
    from vllm.tokenizers import TokenizerRegistry

    # Register the contrib class in place of vLLM's own entry. Pass the class
    # object, not the ``"module:Class"`` string form: vLLM inspects a string
    # registration by importing it in a fresh interpreter, which cannot import
    # a module that ``_local_src`` loaded from a file location.
    ModelRegistry.register_model(ARCHITECTURE, getattr(_local_src.load(), ARCHITECTURE))
    tokenizer_module = _local_src.load("tokenizer")
    TokenizerRegistry.register(
        tokenizer_module.TOKENIZER_MODE,
        tokenizer_module.__name__,
        "Ernie4_5_VLTokenizerLoader",
    )
    _local_src.load("plugin").register_renderer()
    return tokenizer_module.TOKENIZER_MODE


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logprobs of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with two changes:

    * It requests all ``vocab_size`` logprobs and builds every row with that
      width, the width of the reference. The plugin helper requests
      ``tokenizer.vocab_size`` (100,295 SentencePiece ids, against 103,424
      model ids) and sizes each row from the largest id it gets back, so a row
      can miss ids or change width from one step to the next.
    * It sets ``ignore_eos=True``, so that vLLM returns ``output_length``
      tokens for each prompt, as the reference does.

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
            ignore_eos=True,
        )
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        batch_tokens = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == output_length, (
                f"vLLM returned {len(completion.token_ids)} tokens, expected "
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


# Batch 1 and batch 4 at the 2,048-token model length. Each pair compiles its
# own graphs.
@pytest.mark.integration
@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, CONTEXT_LENGTH),
        (4, CONTEXT_LENGTH),
    ],
)
def test_model_accuracy(batch_size: int, seq_len: int) -> None:
    """Serve ERNIE 4.5 VL MoE through vLLM on Neuron and validate its logits.

    Args:
        batch_size: Number of prompts to run in a single batch.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoConfig
    from vllm import LLM

    from vllm_neuron.accuracy import (
        get_cached_reference_goldens,
        multi_prompt_logit_validation,
    )

    print(f"Testing model with parameters: {batch_size=}, {seq_len=}")

    _require_fork_start_method()
    tokenizer_mode = _register()

    model_path = _checkpoint_path()

    # Compute (or load from cache) the reference logits for PROMPTS. The
    # checkpoint stores BF16 weights (the routers in FP32), so the same-dtype
    # reference is BF16.
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    assert model_config.torch_dtype == torch.bfloat16
    tokenizer = _local_src.load("tokenizer").Ernie4_5_VLTokenizer.from_pretrained(
        model_path
    )

    # ``model_id`` only builds the golden cache key, so it stays the Hub id
    # even when the checkpoint is a local snapshot.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=model_path,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        golden_variant=GOLDEN_VARIANT,
        model_loader=_reference.load_reference_model,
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
    # The two bucket lists pin compilation to the one shape this case uses.
    # trust_remote_code loads the checkpoint's config class.
    llm = LLM(
        model=model_path,
        tokenizer_mode=tokenizer_mode,
        trust_remote_code=True,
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
        generate_fn = _full_vocab_generate_fn(
            llm, OUTPUT_LENGTH, model_config.vocab_size
        )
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
