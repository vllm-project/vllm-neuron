# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""NV-Embed tiny-model tests in CPU mode, at TP 1 and TP 2 (and TP 4 for loading).

The tests write a random-weight FP16 checkpoint with the real tensor names and
structure (2 layers, hidden size 256, 4 query heads and 2 KV heads, 2 latent
heads with a head dimension of 256, 128 latents). They run the components and
the full model of ``src/`` in ``MPExecutor`` CPU workers and compare them with
the independent float32 reference in ``nv_embed_test_utils.py`` on the same
weights.

    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/nv_embed/test/unit/test_tiny_model.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from vllm_neuron import envs
from vllm_neuron.utils.executor import MPExecutor

import nv_embed_test_utils as utils

TINY_BUCKET = 128
# Block 0 is the null block. The real slots start at block 1.
TINY_BLOCKS = 1 + TINY_BUCKET // utils.BLOCK_SIZE + 1
# The floor of the cosine of each output row against the float32 reference.
MIN_COS = 0.999


@pytest.fixture(autouse=True)
def require_cpu_mode():
    assert envs.VLLM_NEURON_CPU_MODE, (
        "VLLM_NEURON_CPU_MODE is not set. Set VLLM_NEURON_CPU_MODE=1 to run "
        "the CPU tests."
    )


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> tuple[str, dict]:
    directory = str(tmp_path_factory.mktemp("nv_embed_tiny"))
    state = utils.write_tiny_checkpoint(directory, seed=42)
    return directory, {k: v.float() for k, v in state.items()}


def assert_rows_close(actual: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    """Assert that every row of ``actual`` has a cosine of ``MIN_COS`` or more."""
    actual, ref = actual.float().cpu(), ref.float().cpu()
    assert actual.shape == ref.shape, f"{name}: shape {actual.shape} != {ref.shape}"
    assert torch.isfinite(actual).all(), f"{name}: the output has non-finite values"
    cos = F.cosine_similarity(actual, ref, dim=-1)
    worst = float(cos.min())
    print(f"{name}: worst row cosine {worst:.6f}, mean {float(cos.mean()):.6f}")
    assert worst >= MIN_COS, (
        f"{name}: the worst row cosine {worst:.6f} is below {MIN_COS}. "
        f"Row {int(cos.argmin())} has the largest error."
    )


@pytest.mark.parametrize("world_size", [1, 2])
def test_tiny_components(world_size, tiny_checkpoint):
    """Layer 0 and the latent head against the float32 reference."""
    torch.manual_seed(42)
    directory, state = tiny_checkpoint
    cfg = utils.read_config(directory)
    hidden = torch.randn(TINY_BUCKET, cfg["hidden_size"]) * 0.5
    positions = torch.arange(TINY_BUCKET)
    slots = torch.arange(TINY_BUCKET) + utils.BLOCK_SIZE
    metadata = utils.make_attn_metadata(
        cfg["num_layers"], slots, TINY_BUCKET, TINY_BLOCKS
    )

    executor = MPExecutor(
        world_size=world_size,
        model_load=utils.component_load_fn(directory, "layer", 0, TINY_BLOCKS),
        device="cpu",
    )
    executor.dispatch(hidden.half(), positions, metadata)
    layer_out = executor.collect(timeout=600)[0]
    cos, sin = utils.rope(cfg, positions)
    with torch.no_grad():
        layer_ref = utils.backbone_layer(state, cfg, 0, hidden.half().float(), cos, sin)
    assert_rows_close(layer_out, layer_ref, f"tiny layer0 ws{world_size}")

    executor = MPExecutor(
        world_size=world_size,
        model_load=utils.component_load_fn(directory, "head"),
        device="cpu",
    )
    executor.dispatch(hidden.half())
    head_out = executor.collect(timeout=600)[0]
    with torch.no_grad():
        head_ref = utils.latent_head(state, cfg, hidden.half().float())
    assert_rows_close(head_out, head_ref, f"tiny head ws{world_size}")


@pytest.mark.parametrize("world_size", [1, 2])
def test_tiny_full_model_prefill(world_size, tiny_checkpoint):
    """Padded and full prefills against the float32 reference embedding.

    The padded slots are -1 (``PAD_SLOT_ID``). They must go to the null block
    and leave every other block of the KV cache unchanged.
    """
    torch.manual_seed(42)
    directory, state = tiny_checkpoint
    cfg = utils.read_config(directory)
    vocab = utils.TINY_TEXT_CONFIG["vocab_size"]
    # In ascending length: each prompt writes past the slots of the one before,
    # so the cache rows after the real tokens must still be zero.
    prompts = [
        utils.random_token_ids(2, vocab, 3),
        utils.random_token_ids(77, vocab, 1),
        utils.random_token_ids(TINY_BUCKET, vocab, 2),
    ]

    executor = MPExecutor(
        world_size=world_size,
        model_load=utils.full_model_load_fn(directory, "cpu", TINY_BLOCKS),
        device="cpu",
    )
    actual, expected = [], []
    for ids in prompts:
        input_ids, positions, slots = utils.pad_prefill(ids, TINY_BUCKET)
        metadata = utils.make_attn_metadata(
            cfg["num_layers"], slots, TINY_BUCKET, TINY_BLOCKS
        )
        executor.dispatch(input_ids, positions, metadata)
        out, k_cache, v_cache = executor.collect(timeout=600)[0]
        assert out.shape == (TINY_BUCKET, cfg["hidden_size"])
        actual.append(utils.pool(out[: len(ids)]))
        expected.append(utils.embed(state, cfg, ids))

        # The real tokens fill blocks 1 and up; the last block stays empty.
        n_blocks = -(-len(ids) // utils.BLOCK_SIZE)
        for cache in (k_cache, v_cache):
            flat = (
                cache[1 : 1 + n_blocks]
                .transpose(1, 2)
                .reshape(-1, cache.shape[1], cache.shape[3])
            )
            assert flat[: len(ids)].abs().amax(dim=(1, 2)).min() > 0
            assert torch.count_nonzero(flat[len(ids) :]) == 0
            assert torch.count_nonzero(cache[TINY_BLOCKS - 1]) == 0
    assert_rows_close(
        torch.stack(actual), torch.stack(expected), f"tiny prefill ws{world_size}"
    )


@pytest.mark.parametrize("world_size", [1, 2])
def test_tiny_full_model_decode_phase(world_size, tiny_checkpoint):
    """A decode-classified step of 1-token inputs. Each token sees itself only."""
    torch.manual_seed(42)
    directory, state = tiny_checkpoint
    cfg = utils.read_config(directory)
    tokens = [5, 17, 300, utils.EOS_TOKEN_ID]
    num_blocks = 1 + len(tokens)

    executor = MPExecutor(
        world_size=world_size,
        model_load=utils.full_model_load_fn(directory, "cpu", num_blocks),
        device="cpu",
    )
    input_ids = torch.tensor(tokens, dtype=torch.long)
    positions = torch.zeros(len(tokens), dtype=torch.long)
    slots = (torch.arange(len(tokens), dtype=torch.long) + 1) * utils.BLOCK_SIZE
    metadata = utils.make_attn_metadata(cfg["num_layers"], slots, 1, num_blocks)
    executor.dispatch(input_ids, positions, metadata)
    out = executor.collect(timeout=600)[0][0]

    actual = torch.stack([utils.pool(out[i : i + 1]) for i in range(len(tokens))])
    expected = torch.stack([utils.embed(state, cfg, [t]) for t in tokens])
    assert_rows_close(actual, expected, f"tiny decode ws{world_size}")


@pytest.mark.parametrize("world_size", [2, 4])
def test_tiny_checkpoint_load(world_size, tiny_checkpoint):
    """Load the tiny checkpoint. Check the shards and the folded latent K/V."""
    directory, state = tiny_checkpoint
    executor = MPExecutor(
        world_size=world_size,
        model_load=utils.load_state_fn(directory),
        device="cpu",
    )
    executor.dispatch()
    reports = executor.collect(timeout=600)
    assert len(reports) == world_size

    lt = utils.TINY_LATENT_CONFIG
    nh, dh = lt["num_cross_heads"], lt["cross_dim_head"]
    dr = dh // world_size
    ff = lt["latent_dim"] * 4
    fr = ff // world_size
    b0 = f"{utils.HEAD}.cross_attend_blocks.0"
    b1 = f"{utils.HEAD}.cross_attend_blocks.1"
    latents = state[f"{utils.HEAD}.latents"]
    ctx = F.layer_norm(
        latents,
        (latents.shape[-1],),
        state[f"{b0}.norm_context.weight"],
        state[f"{b0}.norm_context.bias"],
    )
    k_full, v_full = (ctx @ state[f"{b0}.fn.to_kv.weight"].T).chunk(2, dim=-1)
    k_full = k_full.view(-1, nh, dh)  # [S, nh, dh]
    v_full = v_full.view(-1, nh, dh)
    to_q = state[f"{b0}.fn.to_q.weight"].view(nh, dh, -1)  # [nh, dh, dim]
    to_out = state[f"{b0}.fn.to_out.weight"].view(-1, nh, dh)  # [dim, nh, dh]
    net0_w = state[f"{b1}.fn.net.0.weight"]
    net0_b = state[f"{b1}.fn.net.0.bias"]

    for rank, report in enumerate(reports):
        counts, k_t, v, q_w, out_w, gate_w, up_b = report
        num_params, on_meta, bad_dtype, non_finite = counts.tolist()
        assert num_params > 0
        assert on_meta == 0, f"rank {rank}: {on_meta} parameters stay on meta"
        assert bad_dtype == 0, f"rank {rank}: {bad_dtype} parameters are not FP16"
        assert non_finite == 0, f"rank {rank}: {non_finite} parameters are not finite"

        cols = slice(rank * dr, (rank + 1) * dr)
        k_ref = k_full[:, :, cols].permute(1, 2, 0)  # [nh, dr, S]
        v_ref = v_full[:, :, cols].permute(1, 0, 2)  # [nh, S, dr]
        torch.testing.assert_close(k_t.float(), k_ref, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(v.float(), v_ref, atol=2e-3, rtol=2e-3)

        q_ref = to_q[:, cols, :].reshape(nh * dr, -1).T
        torch.testing.assert_close(q_w.float(), q_ref, atol=0, rtol=0)
        out_ref = to_out[:, :, cols].reshape(-1, nh * dr).T
        torch.testing.assert_close(out_w.float(), out_ref, atol=0, rtol=0)
        # GEGLU: the gate is the second half of net.0 and the up is the first.
        gate_ref = net0_w[ff + rank * fr : ff + (rank + 1) * fr].T
        torch.testing.assert_close(gate_w.float(), gate_ref, atol=0, rtol=0)
        up_b_ref = net0_b[rank * fr : (rank + 1) * fr].view(1, -1)
        torch.testing.assert_close(up_b.float(), up_b_ref, atol=0, rtol=0)
