# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the Qianfan-OCR contrib model, served through vLLM on Neuron.

The test serves the text decoder of ``baidu/Qianfan-OCR`` through vLLM with the
``vllm-neuron`` plugin and compares the raw per-token logits with a CPU golden
reference, in the shape of the template test in
``contrib/models/template/test/integration/test_model.py``. The model of this
folder serves text prompts only (see the model README).

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``. The test loads the
factory from this folder's ``src/`` through ``test/_local_src.py``, which loads
that folder by file location, and registers the class with vLLM's
``ModelRegistry`` before it builds the engine (option 1 of
``contrib/README.md``, "How do I register a custom model with vLLM?"). vLLM
ships its own class for ``QianfanOCRForConditionalGeneration``; the
registration replaces it. The registration reaches the engine core and the
workers because they are forked from this process and inherit its registry. A
spawned process would resolve vLLM's own class, so the test requires the
``fork`` start method.

Prompts and lengths
-------------------
The two short text prompts of ``PROMPTS`` (6 and 11 tokens), each followed by
``OUTPUT_LENGTH`` generated tokens, at a 2048-token model length.
``max_num_batched_tokens`` is also 2048, so each prompt prefills in one step
and segmented prefill stays off. The text decoder has full causal attention on
every layer (``use_sliding_window`` is false, and there is no ALiBi and no
chunked or local attention), so the test has no long-prompt case. Logit
accuracy at longer prompts is untested.

Golden reference
----------------
``get_cached_reference_goldens`` gets a ``model_loader`` that builds the
``Qwen3ForCausalLM`` class of transformers from the checkpoint's
``text_config``, with the text weights of the checkpoint
(``test/qianfan_ocr_reference.py``). For a text prompt with no image, that is
the computation of the checkpoint's own transformers class (its language model
and LM head). ``fp32_logits`` is the FP32 greedy baseline, and
``dtype_logits`` is a BF16 pass teacher-forced along the FP32 greedy sequence.
``golden_variant`` keeps the cache key apart from goldens of other reference
code.

The test asserts ``result.passed`` of ``multi_prompt_logit_validation``. It is
true when every prompt passes the two-way check against ``TOL_MAP``, or when
the aggregate sigma ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

Running
-------
The test runs at TP 8 and LNC 1 (``logical_nc_config`` 1, the default of vLLM
Neuron 0.32) on one trn2.48xlarge: 8 of the 128 logical NeuronCores, which are
8 physical NeuronCores, with 12 GiB of HBM per rank:

    pytest contrib/models/qianfan_ocr/test/integration/test_model.py \
        -v -s --timeout=7200 > /tmp/test_output.txt 2>&1

Set ``QIANFAN_OCR_CHECKPOINT_DIR`` to a local snapshot of the pinned revision.
Without it, the test downloads the pinned revision (about 9.5 GB) from the
HuggingFace Hub. A first run computes the references on the host CPU and
compiles the graphs, which can take longer than the vLLM and compiler default
timeouts, so the test raises them (``_COMPILE_TIMEOUTS``) unless they are set.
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
    name = "contrib_qianfan_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qianfan_ocr_reference")

# The architecture string in the checkpoint's config.json. vLLM resolves the
# model class through this string.
ARCHITECTURE = _reference.ARCHITECTURE

MODEL_ID = _reference.MODEL_ID
# The HF revision that the tests and the README pin. Without
# QIANFAN_OCR_CHECKPOINT_DIR, the test downloads this revision and serves the local
# snapshot.
REVISION = _reference.REVISION

# 32 Q heads and 8 KV heads. TP 8 gives each rank 4 Q heads and 1 KV head.
TENSOR_PARALLEL_SIZE = 8
# The LNC degree. vLLM Neuron 0.32 defaults to 1, where a rank has 12 GiB of
# HBM. The BF16 text weights are about 8.8 GB, about 1.1 GB per rank at TP 8.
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

# Keeps the golden cache key of this reference apart from goldens of other
# reference code for the same checkpoint.
GOLDEN_VARIANT = "qianfan-ocr-text-qwen3-causal-lm"

# The first start compiles the 36-layer prefill and decode graphs, and the
# references run first. vLLM's defaults (600 s for the engine start, 600 s for
# the compile of one graph, 300 s for one model execution) can be too short.
_COMPILE_TIMEOUTS = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "5400",
    "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "2400",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
}

# Deterministic results across runs.
torch.manual_seed(42)


def _text_reference_loader(model_checkpoint, dtype, config=None):
    """Load the reference: the text decoder of the checkpoint as ``Qwen3ForCausalLM``.

    ``config`` is the ``model_config`` of ``get_cached_reference_goldens``,
    which only gives the target dtype. The loader reads the text fields from
    the ``text_config`` of the checkpoint's ``config.json``.
    """
    del config
    return _reference.load_hf_reference(model_checkpoint, dtype)


def _require_fork_start_method() -> None:
    """Fail early unless vLLM's child processes inherit this process's registry.

    The in-process registration reaches the engine core and the workers only
    because they are forks of this process. A spawned child does not inherit
    it and resolves vLLM's own ``QianfanOCRForConditionalGeneration`` class, which
    has no ``from_configs``.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    if method != "fork":
        pytest.fail(
            "This test registers the contrib architecture in-process, which "
            "reaches vLLM's child processes only with the fork start method. "
            f"Unset VLLM_WORKER_MULTIPROC_METHOD (it is {method!r})."
        )


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    The plugin's ``create_offline_vllm_generate_fn`` requests
    ``tokenizer.vocab_size`` logprobs and sizes each row from the largest id it
    gets back. The tokenizer has 151,643 base ids, fewer than the 153,678
    vocabulary ids of the model, so each step would return rows of different
    lengths. This
    function requests all ``vocab_size`` ids and builds each row with that
    length, the width of the reference. An id above the tokenizer has no token
    text, so the request skips the detokenization (``detokenize=False``). The
    function always decodes ``output_length`` tokens (``ignore_eos``), as the
    reference does.

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=list(ids)) for ids in input_ids]
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            ignore_eos=True,
            logprobs=vocab_size,
            detokenize=False,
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
                token_ids = torch.tensor(list(logprob_dict.keys()))
                values = torch.tensor([lp.logprob for lp in logprob_dict.values()])
                keep = token_ids < vocab_size
                row[token_ids[keep]] = values[keep]
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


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
    """Serve the Qianfan-OCR text decoder through vLLM on Neuron and validate its logits.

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
    ModelRegistry.register_model(
        ARCHITECTURE, _local_src.load().QianfanOCRForConditionalGeneration
    )

    model_path = _reference.resolve_checkpoint_dir()
    config = _reference.read_config_json(model_path)
    assert config["architectures"] == [ARCHITECTURE]
    # The goldens take their target dtype from this config. The checkpoint's
    # config.json sets bfloat16, the dtype that the engine serves.
    model_config = SimpleNamespace(torch_dtype=getattr(torch, config["torch_dtype"]))
    assert model_config.torch_dtype == torch.bfloat16
    vocab_size = config["text_config"]["vocab_size"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)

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
        model_loader=_text_reference_loader,
    )

    # Four of these arguments are required by logit validation (see the
    # template): max_logprobs=-1, logprobs_mode="raw_logits",
    # async_scheduling=False and on_device_sampling_config all_greedy. The two
    # bucket lists pin compilation to the one shape this case uses.
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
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
