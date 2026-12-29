# SPDX-License-Identifier: Apache-2.0
"""Tiny end-to-end test in vLLM-Neuron CPU mode: the whole serving path (registration, the KV-cache groups of
the sliding / global / state layers, weight loading, chunked prefill, decode with trimmed sliding-window tables,
on-device greedy sampling) on a random tiny checkpoint with the real layer structure, against Hugging Face's
``Inkling2LoopForCausalLM`` in fp32 (teacher forced on the generated tokens).

The prompts are longer than the 64-token window and than one 32-token prefill chunk, and a batch of two decodes
together, so the windowed reads, the conv-state handoff between chunks and between decode steps, and the
per-group block tables are all exercised.

    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native TORCH_CACHING_PRECOMPILE=0 \
        pytest contrib/models/inkling2/test/unit/test_tiny_e2e.py -v
"""

import contextlib
import os
import sys

import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop")
from vllm_neuron import envs  # noqa: E402

pytestmark = pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")

sys.path.insert(0, os.path.dirname(__file__))
import tiny_checkpoint as TC  # noqa: E402

_ENV = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
        "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2", "TORCH_CACHING_PRECOMPILE": "0",
        "INKLING2_NKI_MOE": os.environ.get("INKLING2_NKI_MOE", "0")}
MAX_TOKENS = int(os.environ.get("INKLING2_TINY_STEPS", "12"))
MAX_MODEL_LEN = 512
CHUNK = 32
LOGPROBS = 256  # raw logits of the top ids (the on-device top-k is per rank: at most vocab / TP)
BLOCK = 16
TP = int(os.environ.get("INKLING2_TINY_TP", "2"))


@contextlib.contextmanager
def _env(overrides):
    old = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("tiny_inkling2"))
    ref = TC.make(out)
    return out, ref


def _prompt(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, TC.TEXT["unpadded_vocab_size"] - 10, (n,), generator=g).tolist()


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("state_mode", ["sliding", "hybrid", "wide"])
@pytest.mark.parametrize("lens", [(150,), (150, 90), (20,), (40,)], ids=["batch1", "batch2", "short20", "short40"])
def test_tiny_greedy_matches_hf(ckpt, lens, state_mode, fp8):
    from vllm import LLM, SamplingParams

    path, ref = ckpt
    prompts = [_prompt(n, n) for n in lens]
    env = dict(_ENV, INKLING2_STATE_MODE=state_mode, INKLING2_FP8_EXPERTS="1" if fp8 else "0")
    with _env(env):
        import inkling2_neuron
        inkling2_neuron.register()
        llm = LLM(model=path, dtype="bfloat16", max_num_seqs=len(lens), max_model_len=MAX_MODEL_LEN,
                  max_num_batched_tokens=CHUNK, tensor_parallel_size=TP, enable_prefix_caching=False,
                  skip_tokenizer_init=True, block_size=BLOCK, num_gpu_blocks_override=512, max_logprobs=-1,
                  logprobs_mode="raw_logits", async_scheduling=False,
                  additional_config={"logical_nc_config": 1, "neuron_config": {
                      "num_batched_tokens_buckets": [CHUNK], "kv_segment_size_buckets": [512], "num_seqs_buckets": [len(lens)],
                      "on_device_sampling_config": {"all_greedy": True}}})
        try:
            outs = llm.generate([{"prompt_token_ids": p} for p in prompts],
                                SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True,
                                                          logprobs=LOGPROBS))
        finally:
            llm.llm_engine.engine_core.shutdown()
    worst = []
    for p, o in zip(prompts, outs):
        toks = list(o.outputs[0].token_ids)
        with torch.no_grad():
            lg = ref(torch.tensor([p + toks])).logits[0, len(p) - 1:len(p) - 1 + len(toks)].float()
        # the raw logits the server returned (its top ids) against HF fp32, relative to the logit range (bf16
        # serving: ~1e-2; zeroing the conv windows between chunks gives ~0.6 on this checkpoint)
        errs = []
        for s, step in enumerate(o.outputs[0].logprobs):
            ids_ = torch.tensor(list(step))
            got = torch.tensor([step[i].logprob for i in ids_.tolist()])
            errs.append((got - lg[s, ids_]).abs().max().item())
        err = max(errs) / lg.abs().max().item()
        worst.append(err)
        print(f"len {len(p)}: max |logit diff| / range = {err:.4f}, argmax "
              f"{sum(int(a == b) for a, b in zip(toks, lg.argmax(-1).tolist()))}/{len(toks)}", file=sys.stderr)
    assert max(worst) < 0.08, worst


@pytest.mark.parametrize("lens", [(150,), (150, 90), (20,)], ids=["batch1", "batch2", "short20"])
def test_tiny_swa_state_matches_hf(ckpt, lens):
    """``state_mode="swa_state"`` (the ``Inkling2SwaStateForCausalLM`` architecture: sliding-window KV layers and the
    conv windows as recurrent-state pages) on Model Runner V2, against HF fp32."""
    from vllm import LLM, SamplingParams

    path, ref = ckpt
    prompts = [_prompt(n, n) for n in lens]
    env = dict(_ENV, INKLING2_FP8_EXPERTS="0", VLLM_USE_V2_MODEL_RUNNER="1")
    env.pop("INKLING2_STATE_MODE", None)
    with _env(env):
        import inkling2_neuron
        inkling2_neuron.register()
        llm = LLM(model=path, dtype="bfloat16", max_num_seqs=len(lens), max_model_len=MAX_MODEL_LEN,
                  max_num_batched_tokens=CHUNK, tensor_parallel_size=TP, enable_prefix_caching=False,
                  skip_tokenizer_init=True, block_size=BLOCK, num_gpu_blocks_override=512, max_logprobs=-1,
                  logprobs_mode="raw_logits", async_scheduling=False,
                  hf_overrides={"architectures": ["Inkling2SwaStateForCausalLM"]},
                  additional_config={"logical_nc_config": 1, "neuron_config": {
                      "num_batched_tokens_buckets": [CHUNK], "kv_segment_size_buckets": [512],
                      "num_seqs_buckets": [len(lens)], "on_device_sampling_config": {"all_greedy": True}}})
        try:
            outs = llm.generate([{"prompt_token_ids": p} for p in prompts],
                                SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True,
                                               logprobs=LOGPROBS))
        finally:
            llm.llm_engine.engine_core.shutdown()
    worst = []
    for p, o in zip(prompts, outs):
        toks = list(o.outputs[0].token_ids)
        with torch.no_grad():
            lg = ref(torch.tensor([p + toks])).logits[0, len(p) - 1:len(p) - 1 + len(toks)].float()
        errs = []
        for s, step in enumerate(o.outputs[0].logprobs):
            ids_ = torch.tensor(list(step))
            got = torch.tensor([step[i].logprob for i in ids_.tolist()])
            errs.append((got - lg[s, ids_]).abs().max().item())
        err = max(errs) / lg.abs().max().item()
        worst.append(err)
        print(f"swa_state len {len(p)}: max |logit diff| / range = {err:.4f}, argmax "
              f"{sum(int(a == b) for a, b in zip(toks, lg.argmax(-1).tolist()))}/{len(toks)}", file=sys.stderr)
    assert max(worst) < 0.08, worst


def test_tiny_swa_state_negative_control(ckpt, monkeypatch):
    """Dropping the recurrent-state write (every chunk then starts from zero conv windows) must fail the comparison,
    so the test above sees the state pages."""
    from inkling2_neuron import model as Mod

    monkeypatch.setattr(Mod.PagedIO, "_write_recurrent", lambda self, rec: None)
    with pytest.raises(AssertionError):
        test_tiny_swa_state_matches_hf(ckpt, (150,))


def _write_rows_without_kv(base, row_index, rows, *, width):
    # the shared-buffer K/V rows are head_dim (128) wide; the state pages use wider rows
    if width == TC.TEXT["head_dim"]:
        return None
    return _WRITE_CACHE_ROWS(base, row_index, rows, width=width)


def _plugin_shares_state_buffers() -> bool:
    """The plugin lets an attention layer keep a buffer it shares with recurrent pages (a vLLM Neuron change that
    is not in 0.32.0.1.4.0, on with ``VLLM_NEURON_SHARED_STATE_PAGES=1``); without it every attention layer has its
    own dense K/V buffer."""
    from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2

    return (hasattr(NeuronModelRunnerV2, "_attention_layers_matching_recurrent_pages")
            and os.environ.get("VLLM_NEURON_SHARED_STATE_PAGES", "0") not in ("0", "", "false", "False"))


@pytest.mark.skipif(not _plugin_shares_state_buffers(), reason="needs the plugin's shared recurrent/attention buffers")
def test_tiny_swa_state_kv_write_negative_control(ckpt, monkeypatch):
    """Dropping the K/V row writes into the shared state carrier (``PagedIO._kv_carrier``) must fail the comparison,
    so the test above runs that write path."""
    global _WRITE_CACHE_ROWS
    import vllm_neuron.functional.recurrent_state as R

    _WRITE_CACHE_ROWS = R.write_cache_rows
    monkeypatch.setattr(R, "write_cache_rows", _write_rows_without_kv)
    with pytest.raises(AssertionError):
        test_tiny_swa_state_matches_hf(ckpt, (150,))


_WRITE_CACHE_ROWS = None


