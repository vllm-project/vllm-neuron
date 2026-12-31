# SPDX-License-Identifier: Apache-2.0
"""Tiny end-to-end tests of Kimi-K3 / K3.1 through vLLM in CPU mode.

The full vLLM pipeline (scheduler, vLLM-Neuron runner, KV-cache allocation from
``get_kv_spec``, weight loading, prefill, decode, sampling) serves a tiny
random-weight checkpoint in the release layout (``config.json`` of the release
with tiny sizes, compressed-tensors MXFP4 experts). The raw logits of every
generated token are compared three-way with the HF reference (FP32 and BF16,
teacher-forced on vLLM's tokens).

Cases:

* ``k3`` / ``k31``: one prompt, one prefill, 6 decode steps. Kimi-K3.1 runs with
  ``trust_remote_code`` and the release ``configuration_kimi_k3.py`` (model_type
  ``kimi_k31``); its context stays inside the top-k (dense, equal to K3).
* ``k3-apc-chunked``: prefix caching and chunked prefill together: two prompts
  that share their first 96 tokens (3 blocks), the second served after the
  first, with 64-token prefill chunks, so the second request starts from cached
  blocks (MLA rows and KDA state snapshots) and both run chunked prefills.

Discrete choices (top-k router, DSA top-k) flip under BF16 rounding on random
weights, so the tiny config routes every token to every expert here; the
FP32 tests in ``test_tiny_model.py`` cover both top-k paths.

Every case runs on Neuron Model Runner V2 with compiled graphs. On this
release a Mixture-of-Experts architecture that is registered outside vLLM
Neuron selects Model Runner V1 by default, so the tests set
``VLLM_USE_V2_MODEL_RUNNER=1`` (docs/guides/features-guide.md, "Configurations
that use MRv1"). Each case also checks that the V2 policy records no
unsupported feature for the configuration, so the override does not hide one.

The engine core runs in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and
the registration below reaches the forked workers (contrib/README.md, option 1).

Run::

    VLLM_NEURON_CPU_MODE=1 KIMI_K3_HF_DIR=... KIMI_K31_HF_DIR=... \\
        pytest contrib/models/kimi_k3/test/unit/test_vllm_e2e.py -v
"""

import contextlib
import os

import pytest
import torch

from vllm_neuron import envs

import kimi_test_utils as U
from _local_src import src_package

pytestmark = pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")

_ENV = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
}
MAX_TOKENS = 6


@pytest.fixture(autouse=True, scope="module")
def _env():
    old = {k: os.environ.get(k) for k in _ENV}
    os.environ.update(_ENV)
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _checkpoint(tmp_path_factory, k31: bool):
    text = U.tiny_text_config(k31=k31)
    text["num_experts_per_token"] = text["num_experts"]
    if k31:
        U.hf_dir(U.HF_K31_DIR_ENV)
        text["dsa_config"]["index_topk"] = 4096
    state = U.random_hf_state(text)
    if k31:
        state = U.add_indexer_weights(text, state)
    directory = str(tmp_path_factory.mktemp("e2e_k31" if k31 else "e2e_k3"))
    U.write_checkpoint(directory, text, state, k31=k31)
    ref_state = {k: v for k, v in U.round_experts_to_mxfp4(state).items() if ".indexer." not in k}
    refs = {dt: U.build_hf_model(text, ref_state, dt) for dt in (torch.float32, torch.bfloat16)}
    return directory, refs


@contextlib.contextmanager
def _llm(directory: str, k31: bool, **kwargs):
    from vllm import LLM, ModelRegistry

    factory = src_package().KimiK3ForConditionalGeneration
    for arch in src_package().ARCHITECTURES:
        ModelRegistry.register_model(arch, factory)
    args = dict(
        model=directory,
        trust_remote_code=k31,
        max_num_seqs=2,
        max_model_len=256,
        block_size=U.BLOCK_SIZE,
        tensor_parallel_size=1,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=64,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        async_scheduling=False,
        # Hide the checkpoint's compressed-tensors MXFP4 config from vLLM's quantization
        # checks (the GPT-OSS pattern, examples/.../multinode_DI/run_prefill.sh): the
        # model reads text_config.quantization_config itself and keeps the experts packed.
        hf_overrides={"quantization_config": {}},
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [128, 256],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    args.update(kwargs)
    llm = LLM(**args)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()


def _generate(llm, prompts):
    from vllm import SamplingParams

    vocab = U.TINY_TEXT_OVERRIDES["vocab_size"]
    outs = llm.generate(
        [{"prompt_token_ids": p} for p in prompts],
        SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, logprobs=vocab, ignore_eos=True),
    )
    result = []
    for out in outs:
        tokens = list(out.outputs[0].token_ids)
        rows = []
        for step in out.outputs[0].logprobs:
            row = torch.full((vocab,), float("nan"))
            for tok, lp in step.items():
                row[tok] = lp.logprob
            rows.append(row)
        result.append((tokens, rows, getattr(out, "num_cached_tokens", None)))
    return result


def _check(refs, prompt, tokens, rows, name):
    from vllm_neuron.accuracy.testing import assert_close_three_way

    ids = prompt + tokens
    n = len(prompt)
    ref = {dt: U.hf_logits(m, ids)[n - 1 : n - 1 + len(tokens)] for dt, m in refs.items()}
    assert all(not torch.isnan(r).any() for r in rows), "missing logits"
    assert_close_three_way(
        baseline=list(ref[torch.float32]), expected=list(ref[torch.bfloat16]), actual=rows, name=name
    )
    # Greedy: each generated token is the argmax of the model's own logits (a tie at
    # BF16 resolution may go either way).
    for step, (r, tok) in enumerate(zip(rows, tokens)):
        gap = float(r.max() - r[tok])
        assert gap <= 2 ** -7 * float(r.abs().max()), (step, tok, int(r.argmax()), gap)


def _runner(llm) -> tuple[bool, tuple[str, ...]]:
    """Return the runner decision of the engine and the V2-unsupported features."""
    from vllm_neuron.vllm.model_runner_v2_policy import get_neuron_model_runner_v2_policy

    vllm_config = llm.llm_engine.vllm_config
    return (
        vllm_config.use_v2_model_runner,
        tuple(get_neuron_model_runner_v2_policy(vllm_config).unsupported_features),
    )


def _serve(directory, k31, prompt_batches, **llm_kwargs):
    """Serve ``prompt_batches`` one after the other in one engine.

    Returns the runner decision (see ``_runner``) and one result per batch."""
    with _llm(directory, k31, **llm_kwargs) as llm:
        return _runner(llm), [_generate(llm, batch) for batch in prompt_batches]


def _child(queue, args, kwargs):
    try:
        # numpy, not torch: torch's queue pickler shares tensor storage through file
        # descriptors that die with this process.
        runner, batches = _serve(*args, **kwargs)
        results = [
            [(tokens, [r.numpy() for r in rows], cached) for tokens, rows, cached in batch]
            for batch in batches
        ]
        queue.put(("ok", (runner, results)))
    except BaseException:  # noqa: BLE001 - report everything to the parent
        import traceback

        queue.put(("error", traceback.format_exc()))
    queue.close()
    queue.join_thread()
    os._exit(0)


def _serve_in_child(*args, **kwargs):
    """Run ``_serve`` in a forked child: one engine per process.

    The engine core runs in-process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) and
    leaves its distributed groups behind at shutdown, so a second engine (or the
    single-rank module tests) in the same process would see stale groups. The
    fork inherits this process's ``ModelRegistry`` registration.
    """
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    proc = ctx.Process(target=_child, args=(queue, args, kwargs))
    proc.start()
    status, payload = queue.get(timeout=1800)
    proc.join(timeout=60)
    if status != "ok":
        raise AssertionError(f"engine child failed:\n{payload}")
    (use_v2, unsupported), batches = payload
    assert use_v2 is True, "the engine did not select Neuron Model Runner V2"
    assert unsupported == (), f"Model Runner V2 does not support: {unsupported}"
    return [
        [(tokens, [torch.from_numpy(r) for r in rows], cached) for tokens, rows, cached in batch]
        for batch in batches
    ]


@pytest.mark.parametrize("k31", [False, True], ids=["k3", "k31"])
def test_vllm_generate_vs_hf(tmp_path_factory, k31):
    directory, refs = _checkpoint(tmp_path_factory, k31)
    prompt = torch.randint(1, 500, (70,), generator=torch.Generator().manual_seed(3)).tolist()
    ((tokens, rows, _),), = _serve_in_child(directory, k31, [[prompt]])
    _check(refs, prompt, tokens, rows, f"kimi_e2e/{'k31' if k31 else 'k3'}")


def test_vllm_prefix_cache_and_chunked_prefill(tmp_path_factory):
    directory, refs = _checkpoint(tmp_path_factory, False)
    gen = torch.Generator().manual_seed(4)
    shared = torch.randint(1, 500, (96,), generator=gen).tolist()
    p1 = shared + torch.randint(1, 500, (40,), generator=gen).tolist()
    p2 = shared + torch.randint(1, 500, (30,), generator=gen).tolist()
    # p2 is served after p1, so its 3 shared blocks are cached.
    ((t1, r1, _),), ((t2, r2, cached),) = _serve_in_child(
        directory,
        False,
        [[p1], [p2]],
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=64,
        max_model_len=512,  # the smallest segment size of the segmented-attention kernel
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [64],
                # Required by the runner for prefix caching; the model reads its
                # context from the cache directly and ignores kv_segment_size.
                "kv_segment_size_buckets": [512],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )
    assert cached == 96, f"expected a 96-token prefix-cache hit, got {cached}"
    _check(refs, p1, t1, r1, "kimi_e2e/apc/p1")
    _check(refs, p2, t2, r2, "kimi_e2e/apc/p2")
