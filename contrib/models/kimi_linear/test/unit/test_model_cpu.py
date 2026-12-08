# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the model against HF ``KimiLinearForCausalLM`` in FP32.

The tests build ``KimiLinearForCausalLM`` (``src/model.py``) from the tiny
checkpoint of ``kimi_linear_test_utils`` in FP32, at TP 1, TP 2 and TP 2 with
EP 2, load its weights with ``load_weights``, bind a paged latent cache and a
recurrent state pool, and run the forward with step metadata in the Model
Runner V2 format. The logits of every step are compared with the HF FP32
model on the same token sequence. In FP32 the two implementations must agree
up to rounding, so the bound is tight: a wrong weight shard, a wrong head
layout, a wrong state hand-off, a wrong router rule or a wrong norm gives an
error many times larger.

Each case runs these steps:

* a prefill of the whole prompt in one step (cold state), padded to the
  prefill bucket, or in two chunks: the second chunk reads the recurrent
  state and the latent cache of the first;
* decode steps with two rows: the request and a pad row, which has the pad
  slot 0, the null block table and the null state page, so it must not
  change any state;
* the logits of the last prompt token and of each decode token.

The state pages and the cache rows that the request does not write start as
NaN, so a read of an unwritten row shows up in the logits.

The FP32 model runs the torch path of every kernel (the NKI kernels take
BF16 only). The factory refuses FP32, so the tests build the model class
directly.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/kimi_linear/test/unit/test_model_cpu.py -v
"""

from functools import partial

import pytest
import torch

from vllm_neuron import envs

from kimi_linear_test_utils import (
    TINY_OVERRIDES,
    TINY_TP,
    load_reference,
    make_tiny_checkpoint,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

COLLECT_TIMEOUT_S = 1800.0
VOCAB_SIZE = TINY_OVERRIDES["vocab_size"]
BLOCK_SIZE = 32
NUM_BLOCKS = 8
NUM_PAGES = 4
PROMPT_LEN = 37
# The prefill bucket. The runner pads the tokens of a prefill to it.
PREFILL_BUCKET = 64
# Tokens after the prompt. The model reads them one by one in decode steps.
DECODE_TOKENS = [11, 222, 333, 444]
# Largest logit error against HF FP32, as a fraction of the largest logit.
FP32_REL_TOL = 1e-4


def _prompt() -> list[int]:
    gen = torch.Generator().manual_seed(PROMPT_LEN)
    return torch.randint(3, VOCAB_SIZE, (PROMPT_LEN,), generator=gen).tolist()


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_kimi_linear")))


def _metadata(model, *, slot_mapping, block_table, max_query_len, pages, cold):
    """Return the step metadata of every layer, in the Model Runner V2 format.

    The recurrent groups have no KV slots: their slot mapping is all zeros.
    """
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
    meta = {}
    for layer in model.model.layers:
        name = layer.self_attn.layer_name
        meta[name] = state_meta if layer.is_kda else attn_meta
    return meta


def _slots(blocks: list[int], positions: list[int]) -> list[int]:
    return [blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE for p in positions]


class _Run(torch.nn.Module):
    """Build, load and run the model at construction. Return the logits at each call."""

    def __init__(self, checkpoint: str, chunks: tuple[int, ...]):
        super().__init__()
        self.error = None
        self.logits = None
        try:
            self.logits = _run_steps(checkpoint, chunks)
        except Exception as exc:  # noqa: BLE001 - report at the RUN step
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.logits


def _build_model(checkpoint: str):
    from _local_src import src_module

    config_module = src_module("config")
    model_module = src_module("model")
    config = config_module.KimiLinearConfig.from_configs(f"{checkpoint}/config.json")
    config.torch_dtype = torch.float32
    model = model_module.KimiLinearForCausalLM(config)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    return model.eval()


def _bind_caches(model) -> None:
    caches = {}
    for layer in model.model.layers:
        mixer = layer.self_attn
        if layer.is_kda:
            caches[mixer.layer_name] = [
                torch.full((NUM_PAGES, *shape), float("nan"), dtype=dtype)
                for shape, dtype in zip(mixer.state_shapes, mixer.state_dtypes)
            ]
            # Page 0 is the null page. A cold read must not depend on it.
            for view in caches[mixer.layer_name]:
                view[0].zero_()
        else:
            shape = (NUM_BLOCKS, 1, BLOCK_SIZE, mixer.entry_dim)
            caches[mixer.layer_name] = [
                torch.full(shape, float("nan"), dtype=mixer.dtype)
            ]
    model.bind_kv_cache(caches)


@torch.no_grad()
def _run_steps(checkpoint: str, chunks: tuple[int, ...]) -> torch.Tensor:
    """Prefill the prompt in ``chunks``, then decode ``DECODE_TOKENS``.

    Return the ``[1 + len(DECODE_TOKENS), vocab]`` logits of the last prompt
    token and of each decode token.
    """
    model = _build_model(checkpoint)
    _bind_caches(model)
    prompt = _prompt()
    assert sum(chunks) == PROMPT_LEN
    blocks = [3, 5]  # The KV blocks of the request.
    page = torch.tensor([2])  # The state page of the request.
    width = 4

    logits = []
    start = 0
    for index, length in enumerate(chunks):
        positions = list(range(start, start + length))
        ids = torch.zeros(PREFILL_BUCKET, dtype=torch.long)
        ids[:length] = torch.tensor(prompt[start : start + length])
        pos = torch.zeros(PREFILL_BUCKET, dtype=torch.long)
        pos[:length] = torch.tensor(positions)
        # The runner gives a pad token the null-block slot 0.
        slots = torch.zeros(PREFILL_BUCKET, dtype=torch.long)
        slots[:length] = torch.tensor(_slots(blocks, positions))
        table = torch.tensor([blocks + [-1] * (width - len(blocks))], dtype=torch.int32)
        meta = _metadata(
            model,
            slot_mapping=slots,
            block_table=table,
            max_query_len=PREFILL_BUCKET,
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
        slots = torch.tensor([_slots(blocks, [position])[0], 0])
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
        assert torch.isfinite(out[1]).all(), (
            "The pad row gave a value that is not finite."
        )
        logits.append(out[0])
    return torch.stack(logits).float()


def _hf_logits(checkpoint: str) -> torch.Tensor:
    """Return the HF FP32 logits of the positions that ``_run_steps`` returns."""
    model = load_reference(checkpoint, torch.float32)
    tokens = _prompt() + DECODE_TOKENS
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([tokens])).logits[0].float()
    return logits[PROMPT_LEN - 1 : PROMPT_LEN + len(DECODE_TOKENS)]


def _run(checkpoint: str, chunks: tuple[int, ...], world_size: int, ep_degree: int):
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_Run, checkpoint=checkpoint, chunks=chunks),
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
    """Prefill and decode logits match HF ``KimiLinearForCausalLM`` in FP32."""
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
