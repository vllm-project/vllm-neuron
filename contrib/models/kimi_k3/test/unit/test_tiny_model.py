# SPDX-License-Identifier: Apache-2.0
"""Tiny full-model test of Kimi-K3 / K3.1 on CPU: the runner interface against HF.

Each case builds the whole model of ``src/`` through the factory on
``MPExecutor`` ranks, loads a tiny random-weight checkpoint in the release
layout (MXFP4 experts) with ``load_weights``, binds zeroed paged caches from
``get_kv_spec`` and calls ``forward`` the way the vLLM-Neuron runner does. The
logits of every computed position are compared with the HF reference
(``modeling_kimi_linear.py`` with fla's torch references; see
``kimi_test_utils``) in FP32 and BF16 (``assert_close_three_way``), teacher-forced
on the same tokens. The HF weights are the MXFP4 round trip of the expert weights.

Scenarios on one cache (block size 32, KDA chunk 16):

* ``A``: a 72-token prompt in one 128-token prefill bucket (56 padding tokens),
  then 3 decode steps (``max_query_len=1``).
* ``B``: the same prompt as two chunks, [0, 40) and [40, 72), each in a 64-token
  bucket: the second chunk starts mid-block and mid-chunk (virtual shift, KDA
  snapshot read of position 39, MLA context from the cache), then 3 decode steps.
* ``C`` (prefix caching): after ``A``, a second request reuses A's first two full
  blocks (64 tokens) and prefills only its own 20 new tokens from position 64,
  then decodes in a batch of 4 rows together with request A (2 padding rows).

Kimi-K3.1 uses ``index_topk=16``, so the DSA top-k path runs for every context
longer than 16 tokens; its reference is the HF model with the MLA layers masked
by ``reference_index_selection`` (upstream SGLang indexer semantics).

Run (needs ``$KIMI_K3_HF_DIR`` and fla-core for the reference)::

    VLLM_NEURON_CPU_MODE=1 KIMI_K3_HF_DIR=/path/to/Kimi-K3 \\
        pytest contrib/models/kimi_k3/test/unit/test_tiny_model.py -v
"""

from functools import partial

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.accuracy.testing import assert_close_three_way
from vllm_neuron.model.neuron_config import NeuronConfig

import kimi_test_utils as U
from _local_src import src_package

pytestmark = pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")

BS = U.BLOCK_SIZE
MAX_BLOCKS = 8
NUM_BLOCKS = 32  # block 0 is the null block
PAD_SLOT = -1
PROMPT = 72
DECODE = 3
COLLECT_TIMEOUT_S = 1800.0
# Physical blocks of the requests (block 0 is never used: the null block).
BLOCKS_A = [3, 7, 1, 12, 9, 2, 4, 5]
BLOCKS_C = [3, 7, 20, 21, 22, 23, 24, 25]  # shares A's first two blocks


def _layer_names(model):
    return [layer.name for layer in model.get_kv_spec().layers]


class _Runner(torch.nn.Module):
    """Holds the model and its caches; one runner-shaped step per call."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.names = _layer_names(model)

    def forward(self, input_ids, positions, slot_mapping, block_table, max_query_len, sampling_positions):
        meta = {
            "block_table_tensor": block_table,
            "slot_mapping": slot_mapping,
            "max_query_len": max_query_len,
            "block_size": BS,
            "max_blocks_per_seq": block_table.shape[1],
            "decode_token_threshold": 1,
            "cached_seq_len": torch.tensor([[0]], dtype=torch.int32),
            "kv_segment_size": 0,
        }
        attn_metadata = {name: meta for name in self.names}
        with torch.no_grad():
            logits = self.model(
                input_ids=input_ids,
                positions=positions,
                attn_metadata=attn_metadata,
                sampling_positions=sampling_positions,
            )
        return logits.float()


def _model_load(checkpoint: str, ep: bool, dtype: str = "bfloat16"):
    """The full model of this rank. ``dtype="float32"`` builds the FP32 variant
    directly (the factory admits BF16 only), for the exactness check against FP32 HF."""
    U.set_mock_vllm_config(ep_enabled=ep)
    hf_config = U.load_top_config(checkpoint)
    neuron_config = NeuronConfig(on_device_sampling_config=None)
    pkg = src_package()
    with torch.device("meta"):
        if dtype == "bfloat16":
            model = pkg.KimiK3ForConditionalGeneration.from_configs(hf_config, neuron_config)
        else:
            from importlib import import_module

            config = pkg.KimiK3Config.from_configs(hf_config, neuron_config)
            config.torch_dtype = getattr(torch, dtype)
            model = import_module(pkg.__name__ + ".model").KimiK3ForCausalLM(config)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    model.bind_kv_cache(U.make_cache(model.get_kv_spec().layers, NUM_BLOCKS))
    return _Runner(model.eval())


def _slot(blocks, p):
    return blocks[p // BS] * BS + p % BS


def _prefill(blocks, ids, start, end, bucket):
    n = end - start
    pad = bucket - n
    tokens = torch.tensor(ids[start:end] + [0] * pad, dtype=torch.int32)
    positions = torch.tensor(list(range(start, end)) + [end - 1] * pad, dtype=torch.int64)
    # The runner pads prefill slots with 0 (a slot of the null block), not -1
    # (seen in vLLM-Neuron 0.29 CPU mode); the module tests cover -1.
    slots = torch.tensor([_slot(blocks, p) for p in range(start, end)] + [0] * pad)
    table = torch.tensor([blocks], dtype=torch.int32)
    # Logits of every real position of the chunk.
    return tokens, positions, slots, table, bucket, torch.arange(n, dtype=torch.int64)


def _decode(rows):
    """``rows``: list of (blocks, token, position) or None for a padding row."""
    toks, pos, slots, tables = [], [], [], []
    for row in rows:
        if row is None:
            toks.append(0), pos.append(0), slots.append(PAD_SLOT), tables.append([0] * MAX_BLOCKS)
        else:
            blocks, tok, p = row
            toks.append(tok), pos.append(p), slots.append(_slot(blocks, p)), tables.append(blocks)
    n = len(rows)
    return (
        torch.tensor(toks, dtype=torch.int32),
        torch.tensor(pos, dtype=torch.int64),
        torch.tensor(slots),
        torch.tensor(tables, dtype=torch.int32),
        1,
        torch.arange(n, dtype=torch.int64),
    )


def _make_tiny(tmp_path_factory, k31: bool, bf16: bool):
    text = U.tiny_text_config(k31=k31)
    dense_k31 = k31 and bf16
    if bf16:
        # BF16 is compared three-way against FP32 / BF16 HF. Discrete choices (the
        # top-k router, the DSA top-k) flip under BF16 rounding on random weights in
        # the model and in HF alike, which no tolerance can absorb; the BF16 cases
        # therefore route to every expert and keep the K3.1 context inside the top-k
        # (dense, the "free" K3.1 == K3 check). The FP32 cases cover both top-k paths.
        text["num_experts_per_token"] = text["num_experts"]
    if dense_k31:  # every context fits in the top-k: K3.1 must equal dense K3
        text["dsa_config"]["index_topk"] = MAX_BLOCKS * BS
    state = U.random_hf_state(text)
    if k31:
        U.hf_dir(U.HF_K31_DIR_ENV)
        state = U.add_indexer_weights(text, state)
    directory = str(tmp_path_factory.mktemp("kimi_k31" if k31 else "kimi_k3"))
    U.write_checkpoint(directory, text, state, k31=k31)
    ref_state = U.round_experts_to_mxfp4(state)
    hf_state = {k: v for k, v in ref_state.items() if ".indexer." not in k}
    refs = {}
    for dtype in (torch.float32, torch.bfloat16):
        model = U.build_hf_model(text, hf_state, dtype)
        if k31 and not dense_k31:
            U.attach_reference_indexer(model, text, ref_state)
        refs[dtype] = model
    gen = torch.Generator().manual_seed(11)
    vocab = text["vocab_size"] - 2
    ids_a = torch.randint(1, vocab, (PROMPT + DECODE + 1,), generator=gen).tolist()
    ids_c = ids_a[:64] + torch.randint(1, vocab, (20 + 1,), generator=gen).tolist()
    return {"k31": k31, "dir": directory, "refs": refs, "ids_a": ids_a, "ids_c": ids_c}


@pytest.fixture(scope="module", params=["k3-fp32", "k31-fp32", "k3-bf16", "k31-bf16"])
def tiny(request, tmp_path_factory):
    out = _make_tiny(tmp_path_factory, request.param.startswith("k31"), request.param.endswith("bf16"))
    out["dtype"] = "bfloat16" if request.param.endswith("bf16") else "float32"
    return out


def _scenarios(run, ids_a, ids_c, chunked):
    """Run A (or B) then C; return the logits rows of A and C in position order."""
    actual_a = []
    chunks = [(0, 40, 64), (40, PROMPT, 64)] if chunked else [(0, PROMPT, 128)]
    for start, end, bucket in chunks:
        actual_a.extend(run(*_prefill(BLOCKS_A, ids_a, start, end, bucket)))
    for p in range(PROMPT, PROMPT + DECODE):
        actual_a.append(run(*_decode([(BLOCKS_A, ids_a[p], p)]))[0])
    # Prefix-cache hit: A's blocks 3 and 7 hold positions 0..63 (and their KDA snapshots).
    actual_c = list(run(*_prefill(BLOCKS_C, ids_c, 64, 84, 32)))
    p_a, p_c = PROMPT + DECODE, 84
    batch = run(*_decode([(BLOCKS_A, ids_a[p_a], p_a), None, (BLOCKS_C, ids_c[p_c], p_c), None]))
    actual_a.append(batch[0])
    actual_c.append(batch[2])
    return actual_a, actual_c


@pytest.mark.parametrize(
    "world, ep, chunked",
    [
        pytest.param(1, False, False, id="tp1-single"),
        pytest.param(1, False, True, id="tp1-chunked"),
        pytest.param(2, False, True, id="tp2-chunked"),
        pytest.param(2, True, False, id="ep2-single"),
    ],
)
def test_tiny_model_vs_hf(tiny, world, ep, chunked):
    """FP32: equal to FP32 HF (exactness); BF16: three-way against FP32 / BF16 HF."""
    from vllm_neuron.utils.executor import MPExecutor

    dtype = tiny["dtype"]
    executor = MPExecutor(
        world_size=world,
        model_load=partial(_model_load, checkpoint=tiny["dir"], ep=ep, dtype=dtype),
        device="cpu",
        ep_degree=world if ep else 1,
    )

    def run(*args):
        executor.dispatch(*args)
        outs = [torch.as_tensor(o) for o in executor.collect(COLLECT_TIMEOUT_S)]
        for r, o in enumerate(outs[1:], start=1):
            torch.testing.assert_close(o, outs[0], rtol=0, atol=0, msg=f"rank {r}")
        return outs[0]

    ids_a, ids_c = tiny["ids_a"], tiny["ids_c"]
    actual_a, actual_c = _scenarios(run, ids_a, ids_c, chunked)
    rows_a = list(range(PROMPT + DECODE + 1))
    rows_c = list(range(64, 85))
    ref = {
        dt: (U.hf_logits(m, ids_a)[rows_a], U.hf_logits(m, ids_c)[rows_c])
        for dt, m in tiny["refs"].items()
    }
    if dtype == "float32":
        want_a, want_c = ref[torch.float32]
        torch.testing.assert_close(torch.stack(actual_a), want_a, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(torch.stack(actual_c), want_c, rtol=2e-3, atol=2e-3)
        return
    name = f"kimi/w{world}{'-ep' if ep else ''}{'-chunked' if chunked else ''}"
    for tag, actual, idx in (("A", actual_a, 0), ("C", actual_c, 1)):
        assert_close_three_way(
            baseline=list(ref[torch.float32][idx]),
            expected=list(ref[torch.bfloat16][idx]),
            actual=actual,
            name=f"{name}/{tag}",
        )
