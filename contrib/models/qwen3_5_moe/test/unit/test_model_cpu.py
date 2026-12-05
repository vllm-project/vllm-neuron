# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the text model against HF ``Qwen3_5MoeForCausalLM`` in FP32 and BF16.

The tests build ``Qwen35MoeForCausalLM`` from the tiny checkpoint of
``qwen3_5_moe_test_utils`` in FP32, at TP 1, TP 2 and TP 2 with EP 2, load
its weights with ``load_weights``, bind a paged KV cache and a recurrent
state pool, and run the forward with step metadata in the Model Runner V2
format. The logits of every step are compared with the HF FP32 model on the
same token sequence. In FP32 the two implementations must agree up to
rounding, so the bound is tight: a wrong weight shard, a wrong head layout,
a wrong state hand-off or a wrong norm gives an error many times larger.

Each case runs the steps that the server runs:

* a prefill of the whole prompt in one step (cold state), or in two chunks:
  the second chunk reads the recurrent state and the KV cache of the first;
* decode steps with two rows: the request and a pad row, which has the pad
  slot -1 and the null state page, so it must not change any state;
* the logits of the last prompt token and of each decode token.

The batch case uses a tiny checkpoint with an expert intermediate dim of 128,
so that at TP 2 with EP 2 the MoE layers take the kernel paths of the device
(``NF.moe_cte`` in prefill, ``NF.moe_block_tkg`` in decode). It prefills 1 or
4 requests in one step and decodes them together, 1 or 4 rows for each step.

The FP32 model runs the torch path of every kernel (the NKI kernels take
BF16 only). The factory refuses FP32, so the tests build the model class
directly.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_5_moe/test/unit/test_model_cpu.py -v
"""

import os
from functools import partial

import pytest
import torch

from vllm_neuron import envs

from qwen3_5_moe_test_utils import (
    TINY_TEXT_OVERRIDES,
    TINY_TP,
    load_text_stack_reference,
    make_tiny_checkpoint,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

COLLECT_TIMEOUT_S = 1800.0
VOCAB_SIZE = TINY_TEXT_OVERRIDES["vocab_size"]
BLOCK_SIZE = 32
NUM_BLOCKS = 8
NUM_PAGES = 4
PROMPT_LEN = 37
# Tokens after the prompt. The model reads them one by one in decode steps.
DECODE_TOKENS = [11, 222, 333, 444]
# Largest logit error against HF FP32, as a fraction of the largest logit.
FP32_REL_TOL = 1e-4
# The prompt lengths of the batch case. Request b has the KV blocks
# 2b + 1 and 2b + 2 and the state page b + 1.
BATCH_PROMPT_LENS = (37, 30, 45, 23)
# An expert intermediate dim of 128 on each rank: the MoE kernel paths.
MOE_KERNEL_INTERMEDIATE = 128


def _prompt(length: int = PROMPT_LEN) -> list[int]:
    gen = torch.Generator().manual_seed(length)
    return torch.randint(3, VOCAB_SIZE, (length,), generator=gen).tolist()


def _decode_tokens(request: int) -> list[int]:
    return [(token + 31 * request) % VOCAB_SIZE for token in DECODE_TOKENS]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_qwen3_5_moe")))


@pytest.fixture(scope="module")
def tiny_checkpoint_moe_kernels(tmp_path_factory) -> str:
    return make_tiny_checkpoint(
        str(tmp_path_factory.mktemp("tiny_qwen3_5_moe_kernels")),
        moe_intermediate_size=MOE_KERNEL_INTERMEDIATE,
    )


def _layer_names(model):
    attention, recurrent = [], []
    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            attention.append(layer.self_attn.layer_name)
        else:
            recurrent.append(layer.linear_attn.layer_name)
    return attention, recurrent


def _metadata(model, *, slot_mapping, block_table, max_query_len, pages, cold):
    """Return the step metadata of every layer, in the Model Runner V2 format.

    The recurrent groups have no KV slots: their slot mapping is all zeros.
    """
    attention, recurrent = _layer_names(model)
    attn_meta = {
        "block_table_tensor": block_table,
        "slot_mapping": slot_mapping,
        "max_query_len": max_query_len,
        "block_size": BLOCK_SIZE,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    page_ids = pages.reshape(-1, 1).to(torch.int32)
    state_meta = dict(attn_meta)
    state_meta.update(
        {
            "slot_mapping": torch.zeros_like(slot_mapping),
            "recurrent_state_read_page_ids": page_ids,
            "recurrent_state_write_page_ids": page_ids.clone(),
            "recurrent_state_cold": cold,
            "recurrent_state_read_valid": (pages > 0) & ~cold,
            "recurrent_state_write_valid_mask": (pages > 0).reshape(-1, 1),
        }
    )
    meta = {name: attn_meta for name in attention}
    meta.update({name: state_meta for name in recurrent})
    return meta


def _slots(blocks: list[int], positions: list[int]) -> list[int]:
    return [blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE for p in positions]


class _Run(torch.nn.Module):
    """Build, load and run the model at construction. Return the logits at each call."""

    def __init__(self, steps, nki_simulator: str = "0"):
        super().__init__()
        self.error = None
        self.logits = None
        try:
            # can_run_kernel reads the variable at each call. The executor
            # restores the worker environment after the load.
            os.environ["NKI_SIMULATOR"] = nki_simulator
            if nki_simulator == "1":
                os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
            self.logits = steps()
        except Exception as exc:  # noqa: BLE001 - report at the RUN step
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.logits


def _build_model(checkpoint: str, dtype: torch.dtype):
    from transformers import AutoConfig

    from _local_src import src_module

    config_module = src_module("config")
    model_module = src_module("model")
    hf_config = AutoConfig.from_pretrained(checkpoint)
    config = config_module.Qwen35MoeConfig.from_configs(hf_config)
    config.torch_dtype = dtype
    model = model_module.Qwen35MoeForCausalLM(config)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    return model.eval()


def _bind_caches(model, num_blocks: int = NUM_BLOCKS, num_pages: int = NUM_PAGES):
    caches = {}
    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            attn = layer.self_attn
            shape = (num_blocks, attn.num_kv_heads_per_rank, BLOCK_SIZE, attn.head_dim)
            caches[attn.layer_name] = [
                torch.zeros(shape, dtype=attn.dtype),
                torch.zeros(shape, dtype=attn.dtype),
            ]
        else:
            gdn = layer.linear_attn
            caches[gdn.layer_name] = [
                torch.full((num_pages, *shape), float("nan"), dtype=dtype)
                for shape, dtype in zip(gdn.state_shapes, gdn.state_dtypes)
            ]
            # Page 0 is the null page. A cold read must not depend on it.
            for view in caches[gdn.layer_name]:
                view[0].zero_()
    model.bind_kv_cache(caches)


@torch.no_grad()
def _run_steps(
    checkpoint: str, chunks: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    """Prefill the prompt in ``chunks``, then decode ``DECODE_TOKENS``.

    Return the ``[1 + len(DECODE_TOKENS), vocab]`` logits of the last prompt
    token and of each decode token.
    """
    model = _build_model(checkpoint, dtype)
    _bind_caches(model)
    prompt = _prompt()
    assert sum(chunks) == PROMPT_LEN
    blocks = [3, 5]  # The KV blocks of the request.
    page = torch.tensor([2])  # The state page of the request.
    width = 4

    logits = []
    start = 0
    for index, length in enumerate(chunks):
        # A multiple of the gdn_cte chunk (128 tokens), as the prefill buckets are.
        padded = 128
        positions = list(range(start, start + length))
        ids = torch.zeros(padded, dtype=torch.long)
        ids[:length] = torch.tensor(prompt[start : start + length])
        pos = torch.zeros(padded, dtype=torch.long)
        pos[:length] = torch.tensor(positions)
        slots = torch.zeros(padded, dtype=torch.long)
        slots[:length] = torch.tensor(_slots(blocks, positions))
        table = torch.tensor([blocks + [-1] * (width - len(blocks))], dtype=torch.int32)
        meta = _metadata(
            model,
            slot_mapping=slots,
            block_table=table,
            max_query_len=padded,
            pages=page,
            cold=torch.tensor([index == 0]),
        )
        out = model(
            input_ids=ids,
            positions=pos,
            attn_metadata=meta,
            sampling_positions=torch.tensor([length - 1]),
        )
        start += length
    logits.append(out[0])

    # Decode with two rows: the request, then a pad row (pad slot, null page).
    for step, token in enumerate(DECODE_TOKENS):
        position = PROMPT_LEN + step
        ids = torch.tensor([token, 0])
        pos = torch.tensor([position, 0])
        # The pad row has the pad slot -1, which the KV write sends to the
        # null block (paged_slot_indices).
        slots = torch.tensor([_slots(blocks, [position])[0], -1])
        table = torch.tensor(
            [blocks + [-1] * (width - len(blocks)), [-1] * width], dtype=torch.int32
        )
        meta = _metadata(
            model,
            slot_mapping=slots,
            block_table=table,
            max_query_len=1,
            pages=torch.tensor([page.item(), 0]),
            cold=torch.tensor([False, True]),
        )
        out = model(
            input_ids=ids,
            positions=pos,
            attn_metadata=meta,
            sampling_positions=torch.tensor([0, 1]),
        )
        logits.append(out[0])
    return torch.stack(logits).float()


@torch.no_grad()
def _run_batch_steps(checkpoint: str, batch: int, dtype: torch.dtype):
    """Prefill ``batch`` requests in one step, then decode them together.

    Each request has its own prompt length, KV blocks, state page and decode
    tokens. The prefill pads each request to 128 tokens. Each decode step
    has one row for each request and no pad row.

    Return ``(logits, kernel_layers)``: the ``[batch, 1 + len(DECODE_TOKENS),
    vocab]`` logits of the last prompt token and of each decode token, and the
    number of MoE layers that take the kernel paths (a 0-d tensor).
    """
    model = _build_model(checkpoint, dtype)
    _bind_caches(model, num_blocks=2 * batch + 1, num_pages=batch + 1)
    kernel_layers = torch.tensor(
        sum(layer.mlp.use_kernels for layer in model.model.layers)
    )
    lengths = BATCH_PROMPT_LENS[:batch]
    blocks = [[2 * b + 1, 2 * b + 2] for b in range(batch)]
    table = torch.tensor(blocks, dtype=torch.int32)
    pages = torch.arange(1, batch + 1)

    padded = 128
    ids = torch.zeros(batch * padded, dtype=torch.long)
    pos = torch.zeros(batch * padded, dtype=torch.long)
    slots = torch.zeros(batch * padded, dtype=torch.long)
    for b, length in enumerate(lengths):
        start = b * padded
        ids[start : start + length] = torch.tensor(_prompt(length))
        pos[start : start + length] = torch.arange(length)
        slots[start : start + length] = torch.tensor(
            _slots(blocks[b], list(range(length)))
        )
    meta = _metadata(
        model,
        slot_mapping=slots,
        block_table=table,
        max_query_len=padded,
        pages=pages,
        cold=torch.ones(batch, dtype=torch.bool),
    )
    out = model(
        input_ids=ids,
        positions=pos,
        attn_metadata=meta,
        sampling_positions=torch.tensor(
            [b * padded + length - 1 for b, length in enumerate(lengths)]
        ),
    )
    logits = [out]

    for step in range(len(DECODE_TOKENS)):
        positions = [length + step for length in lengths]
        ids = torch.tensor([_decode_tokens(b)[step] for b in range(batch)])
        slots = torch.tensor(
            [_slots(blocks[b], [p])[0] for b, p in enumerate(positions)]
        )
        meta = _metadata(
            model,
            slot_mapping=slots,
            block_table=table,
            max_query_len=1,
            pages=pages,
            cold=torch.zeros(batch, dtype=torch.bool),
        )
        out = model(
            input_ids=ids,
            positions=torch.tensor(positions),
            attn_metadata=meta,
            sampling_positions=torch.arange(batch),
        )
        logits.append(out)
    return torch.stack(logits, dim=1).float(), kernel_layers


def _hf_logits(
    checkpoint: str,
    dtype: torch.dtype = torch.float32,
    prompt_len: int = PROMPT_LEN,
    decode_tokens: list[int] = DECODE_TOKENS,
) -> torch.Tensor:
    """Return the HF logits of the last prompt token and of each decode token."""
    model = load_text_stack_reference(checkpoint, dtype)
    tokens = _prompt(prompt_len) + decode_tokens
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([tokens])).logits[0].float()
    return logits[prompt_len - 1 : prompt_len + len(decode_tokens)]


def _run(
    checkpoint: str,
    chunks: tuple[int, ...],
    world_size: int,
    ep_degree: int,
    dtype: torch.dtype = torch.float32,
    nki_simulator: str = "0",
):
    return _execute(
        partial(_run_steps, checkpoint, chunks, dtype),
        world_size,
        ep_degree,
        nki_simulator,
    )


def _execute(steps, world_size: int, ep_degree: int, nki_simulator: str = "0"):
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_Run, steps=steps, nki_simulator=nki_simulator),
        device="cpu",
        ep_degree=ep_degree,
    )
    executor.dispatch()
    return executor.collect(timeout=COLLECT_TIMEOUT_S)


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize(
    "world_size, ep_degree",
    [(1, 1), (TINY_TP, 1), (TINY_TP, TINY_TP)],
    ids=["tp1", "tp2", "tp2-ep2"],
)
@pytest.mark.parametrize(
    "chunks", [(PROMPT_LEN,), (20, PROMPT_LEN - 20)], ids=["one-step", "two-chunks"]
)
def test_fp32_logits_match_hf(tiny_checkpoint, world_size, ep_degree, chunks):
    """Prefill and decode logits match HF ``Qwen3_5MoeForCausalLM`` in FP32."""
    outputs = _run(tiny_checkpoint, chunks, world_size, ep_degree)
    reference = _hf_logits(tiny_checkpoint)
    scale = reference.abs().max().item()
    assert len(outputs) == world_size
    for rank, logits in enumerate(outputs):
        assert logits.shape == reference.shape
        error = (logits - reference).abs().max(dim=-1).values
        print(f"rank {rank}: per-step max error {error.tolist()}, scale {scale:.3f}")
        assert error.max().item() <= FP32_REL_TOL * scale, (
            f"Rank {rank}: the largest logit error {error.max().item():.2e} is "
            f"above {FP32_REL_TOL} x the largest logit ({scale:.3f})."
        )
        assert torch.equal(logits.argmax(-1), reference.argmax(-1))


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("batch", [1, 4], ids=["batch1", "batch4"])
def test_fp32_moe_kernel_paths_batch_match_hf(tiny_checkpoint_moe_kernels, batch):
    """TP 2 with EP 2 on the MoE kernel paths: batch 1 and 4 match HF in FP32.

    All requests are prefilled in one step and decoded together, so each
    decode step runs ``moe_block_tkg`` on ``batch`` tokens.
    """
    checkpoint = tiny_checkpoint_moe_kernels
    outputs = _execute(
        partial(_run_batch_steps, checkpoint, batch, torch.float32), TINY_TP, TINY_TP
    )
    references = [
        _hf_logits(checkpoint, prompt_len=length, decode_tokens=_decode_tokens(b))
        for b, length in enumerate(BATCH_PROMPT_LENS[:batch])
    ]
    num_layers = TINY_TEXT_OVERRIDES["num_hidden_layers"]
    assert len(outputs) == TINY_TP
    for rank, (logits, kernel_layers) in enumerate(outputs):
        assert kernel_layers.item() == num_layers, (
            f"Rank {rank}: {kernel_layers} of {num_layers} MoE layers take the "
            "kernel paths."
        )
        assert logits.shape == (batch, 1 + len(DECODE_TOKENS), VOCAB_SIZE)
        for b, reference in enumerate(references):
            scale = reference.abs().max().item()
            error = (logits[b] - reference).abs().max(dim=-1).values
            print(
                f"rank {rank} request {b}: per-step max error {error.tolist()}, "
                f"scale {scale:.3f}"
            )
            assert error.max().item() <= FP32_REL_TOL * scale, (
                f"Rank {rank}, request {b}: the largest logit error "
                f"{error.max().item():.2e} is above {FP32_REL_TOL} x the largest "
                f"logit ({scale:.3f})."
            )
            assert torch.equal(logits[b].argmax(-1), reference.argmax(-1))


# The BF16 check: the error of the Neuron model against HF FP32 must be at most
# this many times the error of HF BF16 against HF FP32. The BF16 error has a
# floor of 1% of the largest FP32 logit, about one BF16 ULP at the logit scale.
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("nki_simulator", ["1", "0"], ids=["nki", "torch"])
@pytest.mark.parametrize(
    "chunks", [(PROMPT_LEN,), (20, PROMPT_LEN - 20)], ids=["one-step", "two-chunks"]
)
def test_bf16_kernel_paths_match_hf(tiny_checkpoint, chunks, nki_simulator):
    """TP 2 in BF16, through the NKI kernels in the simulator and the torch paths.

    With ``NKI_SIMULATOR=1`` the projections, the GDN conv, ``gdn_cte``,
    ``gdn_tkg`` and the attention kernel run in the NKI simulator. The error
    against HF FP32 stays within ``LINF_RATIO`` times the HF BF16 error.
    """
    outputs = _run(tiny_checkpoint, chunks, TINY_TP, 1, torch.bfloat16, nki_simulator)
    fp32 = _hf_logits(tiny_checkpoint, torch.float32)
    bf16 = _hf_logits(tiny_checkpoint, torch.bfloat16)
    floor = BASE_FLOOR_FRACTION * fp32.abs().max().item()
    base = torch.clamp((bf16 - fp32).abs().max(dim=-1).values, min=floor)
    for rank, logits in enumerate(outputs):
        error = (logits - fp32).abs().max(dim=-1).values
        ratio = error / base
        print(f"rank {rank}: error {error.tolist()}, base {base.tolist()}")
        assert ratio.max().item() <= LINF_RATIO, (
            f"Rank {rank}: the logit error {error.tolist()} is above {LINF_RATIO} x "
            f"the HF BF16 error {base.tolist()}."
        )
