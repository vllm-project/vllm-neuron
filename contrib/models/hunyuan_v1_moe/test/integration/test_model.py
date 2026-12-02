# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Integration test for the HunYuan-MoE-V1 contrib model, served through vLLM.

The test serves ``tencent/Hunyuan-A13B-Instruct`` with the implementation in
``contrib/models/hunyuan_v1_moe/src/`` and compares the raw per-token logits
with a HuggingFace golden reference, as the template in
``contrib/models/template/test/integration/test_model.py`` does.

Registering the model
---------------------
Contrib models are not in ``vllm_neuron/model/registry.py``, so the test
registers the architecture itself with ``ModelRegistry.register_model`` before
it builds the engine (option 1 in ``contrib/README.md``). It loads the factory
straight out of this folder, through ``test/_local_src.py``. vLLM maps
``HunYuanMoEV1ForCausalLM`` to its own Transformers backend, and this
registration replaces that entry.

The registration has to reach vLLM's engine-core and worker processes, and it
reaches them by inheritance: the offline ``LLM(...)`` path starts those
processes with the ``fork`` start method, so they inherit this process's
``sys.modules`` and the populated ``ModelRegistry``. That is the default for a
Python script. The test stops early when ``VLLM_WORKER_MULTIPROC_METHOD`` is set
to another method. If this folder is also installed
(``pip install -e contrib/models/hunyuan_v1_moe``), its plugin entry point
registers the same implementation in every process.

Prompt tokens
-------------
The checkpoint's tokenizer adds no BOS token, and the model expects its BOS
``<|startoftext|>`` at the start of a sequence. The serve command of the
README selects the ``hunyuan_v1_moe`` tokenizer mode (``src/tokenizer.py``),
which loads the tokenizer with ``add_bos_token=True``. This test loads the
reference tokenizer the same way, so both prompts start with the BOS token, as
a ``/v1/completions`` request to that server does. The engine gets the token
ids of the reference directly, so the test does not run the tokenizer mode
itself; the CPU unit tests do.

Checkpoint
----------
``HUNYUAN_A13B_CHECKPOINT_PATH`` points at a local copy of the checkpoint.
Without it, the test downloads the pinned revision (``HF_REVISION``) from the
HuggingFace hub, about 161 GB. The HF reference loads the model in FP32 on the
host CPU (about 322 GB of host memory), then in BF16.

Running
-------
The engine runs at TP 16 with expert parallelism and at LNC 2
(``logical_nc_config`` 2), so it uses 16 of the 64 logical NeuronCores of one
trn2.48xlarge (32 physical NeuronCores, 24 GiB of HBM per rank):

    NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/hunyuan_v1_moe/test/integration/test_model.py \\
        -v -s --timeout=21600 > /tmp/test_output.txt 2>&1

Logit validation
----------------
``get_cached_reference_goldens`` computes (and caches) the HF reference logits:
``fp32_logits`` is the FP32 baseline, and ``dtype_logits`` is a BF16 pass
teacher-forced along the FP32 greedy sequence. ``_full_vocab_generate_fn``
wraps the vLLM ``LLM`` so that it returns dense per-token logits of every
vocabulary id, and ``multi_prompt_logit_validation`` compares the three. The
test asserts ``result.passed``, which is true when every prompt passes the
two-way check against ``TOL_MAP`` and the argmax bound, or when the aggregate
sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya check passes.
"""

import os

import pytest
import torch

from _local_src import src_package
from hunyuan_moe_test_utils import (
    ARCHITECTURE,
    HF_REVISION,
    MODEL_ID,
    WORLD_SIZE,
    resolve_checkpoint,
)

# Prompts to validate. The HF reference logits come from these same prompts,
# so no expected text or logits are hard-coded here. They are two single
# sentences of 25 and 28 tokens with the BOS token; the first is also a prompt
# of contrib/models/{granite,exaone4,seed_oss}.
# The pair "The color of the sky is" / "A short summary of the history of the
# printing press:" is not used. With this MoE checkpoint the BF16 reference of
# each is off FP32 by an L-inf above 0.04 at 3 of its 16 decoded tokens (up to
# 0.069 and 0.057), which is consistent with near ties in the top-8 expert
# routing. On Neuron at TP 16 and LNC 2, the two-way check against that
# reference failed at one token of each prompt in both cases: decoded token 12
# of the first (K5 0.0302 at batch 1 and 0.0405 at batch 4; the reference is
# off FP32 by 0.069 there and the Neuron run by 0.045) and decoded token 0 of
# the second (K5 0.1027; the Neuron run is off FP32 by 0.072 and the reference
# by 0.005). The largest Neuron error of each prompt stayed within 1.5x of the
# largest error of its BF16 reference.
PROMPTS = [
    "The human genome contains approximately three billion base pairs of DNA, "
    "encoding the genetic instructions for building and maintaining a human "
    "organism.",
    "The Sahara is the largest hot desert in the world, covering most of North "
    "Africa and stretching from the Atlantic Ocean to the Red Sea.",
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

# Single-node TP. 32 Q heads and 8 KV heads: TP 16 gives 2 Q heads and 1 KV
# head on each rank (each KV head on 2 ranks). Expert parallelism spans the
# TP group, so each rank holds 4 of the 64 experts of every layer.
TENSOR_PARALLEL_SIZE = WORLD_SIZE

# The LNC degree, set explicitly. The 0.32.0.1.3.0 default is 1, where a rank
# has 12 GiB of HBM; the BF16 weights are about 10.2 GB per rank at TP 16, so
# the test runs at LNC 2 (24 GiB per rank).
LOGICAL_NC_CONFIG = 2

# Deterministic results across runs.
torch.manual_seed(42)


def _require_fork_start_method() -> None:
    """Stop early unless vLLM starts its processes with ``fork``.

    The in-process registration reaches the engine core and the workers only
    by fork inheritance.
    """
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    if method not in (None, "", "fork"):
        pytest.fail(
            f"VLLM_WORKER_MULTIPROC_METHOD={method!r}: the test registers the "
            f"model in this process, and only a forked engine core and forked "
            f"workers inherit that. Unset the variable, or set it to 'fork'."
        )


def _register_model() -> None:
    """Load the factory from ``src/`` and register it with vLLM.

    Pass the class object, not vLLM's ``"module:Class"`` string form: vLLM
    inspects a string registration by importing it in a fresh interpreter,
    which cannot import a package that ``_local_src`` loaded by file location.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, getattr(src_package(), ARCHITECTURE))


def _builtin_hunyuan_loader(model_checkpoint, dtype, config=None):
    """Load the reference with the ``HunYuanMoEV1ForCausalLM`` of transformers.

    The checkpoint's ``config.json`` names remote modeling code
    (``auto_map``), written for transformers 4.41. The plugin's default
    reference loader passes ``trust_remote_code=True``, which would select that
    code. The class built into transformers implements the same architecture
    and reads the same checkpoint tensors.
    """
    from transformers import HunYuanMoEV1ForCausalLM

    kwargs = {"dtype": dtype, "attn_implementation": "sdpa"}
    if config is not None:
        kwargs["config"] = config
    model = HunYuanMoEV1ForCausalLM.from_pretrained(model_checkpoint, **kwargs)
    model.eval()
    return model


def _full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` that packs the logits of every vocabulary id.

    This is the plugin's ``create_offline_vllm_generate_fn`` with three changes,
    all needed for this checkpoint:

    * The model scores 128,167 ids, but the tokenizer reports a base
      ``vocab_size`` of 127,957 (and 128,166 entries with the added tokens).
      The plugin helper requests ``tokenizer.vocab_size`` logprobs and sizes
      each row from the largest id it gets back, so the rows would get
      different lengths. This function requests all ``vocab_size`` ids of the
      model config and builds each row with that width, the width of the HF
      reference.
    * ``detokenize=False``: vLLM would otherwise decode every one of the
      128,167 logprob ids to a string at each step, including id 128166, which
      has no token in the tokenizer. The comparison reads only the logits.
    * ``ignore_eos=True``: the HF reference decodes exactly ``output_length``
      tokens, so the vLLM run must not stop early on an end-of-sequence token.

    ``multi_prompt_logit_validation`` and ``TOL_MAP`` do not change.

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


# The (batch_size, seq_len) pairs: batch 1 and batch 4 at a 2048-token model
# length. Batch 4 runs each prompt as four sequences. Each pair compiles its
# own graphs.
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
        batch_size: Number of sequences in one batch. Each prompt runs as
            ``batch_size`` identical sequences.
        seq_len: Maximum model (context + generation) length to configure.
    """

    from transformers import AutoConfig, AutoTokenizer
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
    # PROMPTS with the transformers built-in HunYuanMoEV1ForCausalLM (see
    # _builtin_hunyuan_loader). The checkpoint stores BF16 weights (the router
    # in FP32), so the same-dtype reference is BF16. add_bos_token=True puts
    # <|startoftext|> in front of each prompt (see "Prompt tokens" above).
    model_config = AutoConfig.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, add_bos_token=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ``model_id`` only builds the golden cache key; ``model_checkpoint`` is what
    # the reference model loads from. ``golden_variant`` keys the cache on the
    # reference class, the BOS form of the prompts and the pinned revision.
    cached_goldens = get_cached_reference_goldens(
        model_id=MODEL_ID,
        model_checkpoint=checkpoint,
        model_config=model_config,
        tokenizer=tokenizer,
        prompts=PROMPTS,
        output_length=OUTPUT_LENGTH,
        model_loader=_builtin_hunyuan_loader,
        golden_variant=f"transformers-builtin-bos-rev-{HF_REVISION[:12]}",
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
    # enable_expert_parallel=True shards the 64 experts of each layer over the
    # 16 ranks.
    #
    # generation_config="vllm" keeps the checkpoint's generation_config.json
    # (temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05) out of
    # the request defaults.
    #
    # max_num_batched_tokens equals the model length, so a whole prompt
    # prefills in one step and segmented prefill stays off. The two bucket
    # lists pin compilation to the one shape this case uses.
    # logical_nc_config sets the LNC degree of the engine and its workers.
    llm = LLM(
        model=checkpoint,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        enable_expert_parallel=True,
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
