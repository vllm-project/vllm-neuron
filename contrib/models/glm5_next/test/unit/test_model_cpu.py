# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU tests of the text model against the HF ``Glm5NextTextModel`` in FP32 and BF16.

The tests build ``Glm5NextForCausalLM`` from the tiny FP8 checkpoint of
``glm5_next_test_utils`` at TP 1, TP 2 and TP 4, load its weights with
``load_weights``, bind a paged latent cache and a recurrent state pool, and
run the forward with step metadata in the Model Runner V2 format. The logits
of every step are compared with the HF reference
(``glm5_next_test_utils.load_text_reference``) on the same token sequences.
In FP32 the two implementations must agree up to rounding, so the bound is
tight: a wrong weight shard, a wrong head or expert layout, a wrong state
hand-off or a wrong norm gives an error many times larger.

Each case runs the steps that the server runs, with two requests:

* the prefill of request A (70 tokens, two KDA chunks) and of request B
  (23 tokens), each in one step, padded to 128 tokens, with a cold state;
* decode steps with three rows: request A, request B and a pad row, which
  has the pad slot -1 and the null state page, so it must not change any
  state;
* the logits of the last prompt token and of each decode token.

At TP 4 the two ranks of each expert group split the expert intermediate
width, and the dense MLP shards start inside an FP8 scale block.

The factory refuses FP32, so the tests build the model class directly.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/glm5_next/test/unit/test_model_cpu.py -v
"""

from functools import partial

import pytest
import torch

from vllm_neuron import envs

from glm5_next_test_utils import (
    TINY_TEXT_OVERRIDES,
    TINY_TP,
    load_text_reference,
    make_tiny_checkpoint,
)

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

COLLECT_TIMEOUT_S = 1800.0
VOCAB_SIZE = TINY_TEXT_OVERRIDES["vocab_size"]
BLOCK_SIZE = 16
NUM_BLOCKS = 16
NUM_PAGES = 4
BUCKET = 128
WIDTH = 8
# Request: (prompt length, KV blocks, state page).
REQUESTS = {"A": (70, [3, 5, 7, 9, 11], 1), "B": (23, [2, 4], 3)}
DECODE_STEPS = 3
# Largest logit error against HF FP32, as a fraction of the largest logit.
FP32_REL_TOL = 1e-4
# The BF16 check: the error of the model against HF FP32 must be at most this
# many times the error of HF BF16 against HF FP32. The BF16 error has a floor
# of 1% of the largest FP32 logit, about one BF16 ULP at the logit scale.
LINF_RATIO = 5.0
BASE_FLOOR_FRACTION = 0.01


def _tokens(name: str) -> list[int]:
    """Return the prompt and the decode tokens of a request."""
    length = REQUESTS[name][0]
    gen = torch.Generator().manual_seed(length)
    return torch.randint(
        2, VOCAB_SIZE, (length + DECODE_STEPS,), generator=gen
    ).tolist()


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_glm5_next")))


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
        meta[layer.self_attn.layer_name] = state_meta if layer.is_linear else attn_meta
    return meta


def _slots(blocks: list[int], positions: list[int]) -> list[int]:
    return [blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE for p in positions]


def _table(blocks: list[int]) -> list[int]:
    return blocks + [-1] * (WIDTH - len(blocks))


def _build_model(checkpoint: str, dtype: torch.dtype):
    from transformers import AutoConfig

    from _local_src import src_module

    config = src_module("config").Glm5NextConfig.from_configs(
        AutoConfig.from_pretrained(checkpoint)
    )
    config.torch_dtype = dtype
    model = src_module("model").Glm5NextForCausalLM(config)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    return model.eval()


def _bind_caches(model) -> None:
    caches = {}
    for layer in model.model.layers:
        mixer = layer.self_attn
        if not layer.is_linear:
            caches[mixer.layer_name] = [
                torch.zeros(NUM_BLOCKS, 1, BLOCK_SIZE, mixer.kv_lora, dtype=mixer.dtype)
            ]
            continue
        views = [
            torch.full((NUM_PAGES, *shape), float("nan"), dtype=dtype)
            for shape, dtype in zip(mixer.state_shapes, mixer.state_dtypes, strict=True)
        ]
        # Page 0 is the null page. A cold read must not depend on the others.
        for view in views:
            view[0].zero_()
        caches[mixer.layer_name] = views
    model.bind_kv_cache(caches)


@torch.no_grad()
def _run_steps(checkpoint: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Prefill both requests, then decode them together with a pad row.

    Return, for each request, the ``[1 + DECODE_STEPS, vocab]`` logits of the
    last prompt token and of each decode token.
    """
    model = _build_model(checkpoint, dtype)
    _bind_caches(model)
    rank = torch.tensor([model.rank])
    logits = {name: [] for name in REQUESTS}

    for name, (length, blocks, page) in REQUESTS.items():
        tokens = _tokens(name)
        ids = torch.zeros(BUCKET, dtype=torch.long)
        ids[:length] = torch.tensor(tokens[:length])
        pos = torch.zeros(BUCKET, dtype=torch.long)
        pos[:length] = torch.arange(length)
        slots = torch.full((BUCKET,), -1, dtype=torch.long)
        slots[:length] = torch.tensor(_slots(blocks, list(range(length))))
        meta = _metadata(
            model,
            slot_mapping=slots,
            block_table=torch.tensor([_table(blocks)], dtype=torch.int32),
            max_query_len=BUCKET,
            pages=torch.tensor([page]),
            cold=torch.tensor([True]),
        )
        out = model(
            input_ids=ids,
            positions=pos,
            attn_metadata=meta,
            sampling_positions=torch.tensor([length - 1]),
            rank=rank,
        )
        logits[name].append(out[0])

    # Decode with three rows: A, B, then a pad row (pad slot, null page).
    names = list(REQUESTS)
    for step in range(DECODE_STEPS):
        ids, pos, slots, table, pages = [], [], [], [], []
        for name in names:
            length, blocks, page = REQUESTS[name]
            position = length + step
            ids.append(_tokens(name)[position])
            pos.append(position)
            slots += _slots(blocks, [position])
            table.append(_table(blocks))
            pages.append(page)
        meta = _metadata(
            model,
            slot_mapping=torch.tensor(slots + [-1]),
            block_table=torch.tensor(table + [[-1] * WIDTH], dtype=torch.int32),
            max_query_len=1,
            pages=torch.tensor(pages + [0]),
            cold=torch.tensor([False] * len(names) + [True]),
        )
        out = model(
            input_ids=torch.tensor(ids + [0]),
            positions=torch.tensor(pos + [0]),
            attn_metadata=meta,
            sampling_positions=torch.arange(len(names) + 1),
            rank=rank,
        )
        for i, name in enumerate(names):
            logits[name].append(out[i])
    return {name: torch.stack(rows).float() for name, rows in logits.items()}


class _Run(torch.nn.Module):
    """Build, load and run the model at construction. Return the logits at each call."""

    def __init__(self, checkpoint: str, dtype: torch.dtype):
        super().__init__()
        self.error = None
        self.logits = None
        try:
            self.logits = _run_steps(checkpoint, dtype)
        except Exception as exc:  # noqa: BLE001 - report at the run step
            self.error = exc

    def forward(self):
        """Return the ``[len(REQUESTS), 1 + DECODE_STEPS, vocab]`` logits."""
        if self.error is not None:
            raise self.error
        return torch.stack([self.logits[name] for name in REQUESTS])


def _run(checkpoint: str, world_size: int, dtype: torch.dtype):
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_Run, checkpoint=checkpoint, dtype=dtype),
        device="cpu",
    )
    executor.dispatch()
    return executor.collect(timeout=COLLECT_TIMEOUT_S)


def _hf_logits(checkpoint: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Return the HF logits of the positions that ``_run_steps`` returns."""
    model = load_text_reference(checkpoint, dtype)
    out = {}
    with torch.no_grad():
        for name, (length, _, _) in REQUESTS.items():
            ids = torch.tensor([_tokens(name)[: length + DECODE_STEPS]])
            logits = model(ids, use_cache=False).logits[0].float()
            out[name] = logits[length - 1 : length + DECODE_STEPS]
    return out


@pytest.fixture(scope="module")
def hf_fp32(tiny_checkpoint):
    return _hf_logits(tiny_checkpoint, torch.float32)


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [1, TINY_TP, 4], ids=["tp1", "tp2", "tp4"])
def test_fp32_logits_match_hf(tiny_checkpoint, hf_fp32, world_size):
    """Prefill and decode logits match the HF text model in FP32."""
    outputs = _run(tiny_checkpoint, world_size, torch.float32)
    assert len(outputs) == world_size
    for index, (name, reference) in enumerate(hf_fp32.items()):
        scale = reference.abs().max().item()
        for rank, logits in enumerate(outputs):
            logits = logits[index]
            assert logits.shape == reference.shape
            error = (logits - reference).abs().max(dim=-1).values
            print(f"{name} rank {rank}: per-step max error {error.tolist()}")
            assert error.max().item() <= FP32_REL_TOL * scale, (
                f"Request {name}, rank {rank}: the largest logit error "
                f"{error.max().item():.2e} is above {FP32_REL_TOL} x the largest "
                f"logit ({scale:.3f})."
            )
            assert torch.equal(logits.argmax(-1), reference.argmax(-1))


@pytest.mark.usefixtures("dist_cleanup")
def test_bf16_logits_match_hf(tiny_checkpoint, hf_fp32):
    """TP 2 in BF16: the error against HF FP32 stays within LINF_RATIO x the HF BF16 error."""
    outputs = _run(tiny_checkpoint, TINY_TP, torch.bfloat16)
    hf_bf16 = _hf_logits(tiny_checkpoint, torch.bfloat16)
    for index, (name, fp32) in enumerate(hf_fp32.items()):
        floor = BASE_FLOOR_FRACTION * fp32.abs().max().item()
        base = torch.clamp((hf_bf16[name] - fp32).abs().max(dim=-1).values, min=floor)
        for rank, logits in enumerate(outputs):
            error = (logits[index] - fp32).abs().max(dim=-1).values
            print(f"{name} rank {rank}: error {error.tolist()}, base {base.tolist()}")
            assert (error / base).max().item() <= LINF_RATIO, (
                f"Request {name}, rank {rank}: the logit error {error.tolist()} is "
                f"above {LINF_RATIO} x the HF BF16 error {base.tolist()}."
            )
