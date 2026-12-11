# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Build the per-rank state dict of MiMo-V2 from the HF checkpoint.

The loader reads only the slices that one tensor-parallel rank holds:

- Attention: the rows of the fused ``qkv_proj`` that hold the local query
  heads and the KV head that these query heads use (see
  ``weights.fused_qkv_rows``), and the o_proj columns of the local query
  heads. The loader fuses q, k and v into one weight with a 256-column slot
  for each head (see ``attention.fuse_qkv_weight``).
- Dense MLP (layer 0): the local slice of the intermediate dimension.
- MoE: the full router on every rank, and the full weights of the local
  experts.
- Embedding and LM head: the local slice of the vocabulary.

The loader does not read the multi-token-prediction weights (``model.mtp.*``),
the vision tower (``visual.*``) or the audio encoder (``audio_encoder.*``,
``speech_embeddings.*``).
"""

import logging

import torch

from .attention import fuse_qkv_weight
from .weights import CheckpointReader, fused_qkv_rows

logger = logging.getLogger(__name__)


def _attn_entries(attn, reader, ckpt, rank, put, chunks):
    r = attn.shard_ranges(rank)
    d, dv = attn.head_dim, attn.v_head_dim
    q_rows, k_rows, v_rows = fused_qkv_rows(
        attn.total_heads,
        attn.total_kv_heads,
        d,
        dv,
        chunks,
        range(*r["heads"]),
        range(*r["kv_head"]),
    )
    q = reader.linear_rows(f"{ckpt}.qkv_proj", q_rows)
    k = reader.linear_rows(f"{ckpt}.qkv_proj", k_rows)
    v = reader.linear_rows(f"{ckpt}.qkv_proj", v_rows)
    qkv = fuse_qkv_weight(
        q, k, v, attn.heads_per_rank, attn.kv_per_rank, d, dv, attn.rotary_dim
    )
    put("qkv_proj_weight", qkv)
    # NF.o_proj takes the weight as [N * D, H].
    o = reader.linear(f"{ckpt}.o_proj", cols=r["o"])
    put("o_proj_weight", o.t().contiguous())
    if attn.sinks is not None:
        sinks = reader.get(f"{ckpt}.attention_sink_bias")
        h0, h1 = r["heads"]
        put("sinks", sinks[h0:h1].float())


def _mlp_entries(mlp, reader, ckpt, rank, put):
    n = mlp.inter_per_rank
    rows = (rank * n, (rank + 1) * n)
    # NF.mlp takes gate and up as [H, I] and down as [I, H].
    gate = reader.linear(f"{ckpt}.gate_proj", rows=rows)
    up = reader.linear(f"{ckpt}.up_proj", rows=rows)
    down = reader.linear(f"{ckpt}.down_proj", cols=rows)
    put("gate_proj_weight", gate.t().contiguous())
    put("up_proj_weight", up.t().contiguous())
    put("down_proj_weight", down.t().contiguous())


def _moe_entries(moe, reader, ckpt, rank, put):
    put("gate_weight", reader.get(f"{ckpt}.gate.weight").to(moe.dtype))
    put(
        "e_score_correction_bias",
        reader.get(f"{ckpt}.gate.e_score_correction_bias").float(),
    )
    gate_up, down = [], []
    e0, e1 = moe.expert_range(rank)
    for e in range(e0, e1):
        p = f"{ckpt}.experts.{e}"
        g = reader.linear(f"{p}.gate_proj")
        u = reader.linear(f"{p}.up_proj")
        # NF.moe_cte and NF.moe_tkg take [H, 2, I] with the gate first.
        gate_up.append(torch.stack((g.t(), u.t()), dim=1).contiguous())
        down.append(reader.linear(f"{p}.down_proj").t().contiguous())
    put("gate_up_proj", torch.stack(gate_up))
    put("down_proj", torch.stack(down))


def _layer_entries(layer, reader, layer_idx, rank, putter, pfx, chunks):
    ckpt = f"model.layers.{layer_idx}"
    put = putter(pfx)
    put("input_layernorm.weight", reader.get(f"{ckpt}.input_layernorm.weight"))
    put(
        "post_attention_layernorm.weight",
        reader.get(f"{ckpt}.post_attention_layernorm.weight"),
    )
    attn_put = putter(pfx + "self_attn.")
    _attn_entries(layer.self_attn, reader, f"{ckpt}.self_attn", rank, attn_put, chunks)
    mlp_entries = _moe_entries if layer.is_sparse else _mlp_entries
    mlp_entries(layer.mlp, reader, f"{ckpt}.mlp", rank, putter(pfx + "mlp."))


def _make_putter(params, sd, device):
    def putter(prefix):
        def put(name, tensor):
            key = f"{prefix}{name}"
            if key not in params:
                raise KeyError(f"The model has no parameter {key}.")
            sd[key] = tensor.to(device=device, dtype=params[key].dtype)

        return put

    return putter


def _check_complete(params, sd):
    missing = sorted(set(params) - set(sd))
    if missing:
        raise RuntimeError(
            f"The checkpoint gave no tensor for {len(missing)} parameters, for "
            f"example {missing[:4]}. Make sure that the checkpoint is complete."
        )
    for key, tensor in sd.items():
        if tuple(tensor.shape) != tuple(params[key].shape):
            raise RuntimeError(
                f"Tensor {key} has shape {tuple(tensor.shape)}. The parameter "
                f"shape is {tuple(params[key].shape)}. Make sure that tp_size "
                "and the checkpoint config agree."
            )


def build_rank_state_dict(
    model: torch.nn.Module,
    checkpoint_path: str,
    rank: int,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Read and convert every parameter of ``model`` for one TP rank.

    The function raises an error if a parameter of the model has no tensor,
    or if a tensor shape is different from the parameter shape.

    Args:
        model: A ``MiMoV2ForCausalLM`` implementation instance.
        checkpoint_path: The HF checkpoint directory.
        rank: The TP rank.
        device: The device for the output tensors.

    Returns:
        A state dict for ``load_state_dict(..., assign=True)``.

    Example:
        >>> sd = build_rank_state_dict(model, "/path/to/MiMo-V2.6-Flash-RL", rank=0)
    """
    # The fused qkv_proj is stored in num_key_value_heads chunks in every
    # layer, and the FP8 scales have a grid for each chunk.
    chunks = model.config.num_key_value_heads
    reader = CheckpointReader(
        checkpoint_path, dtype=model.config.torch_dtype, scale_chunks=chunks
    )
    params = dict(model.named_parameters())
    sd: dict[str, torch.Tensor] = {}
    putter = _make_putter(params, sd, device)

    inner = model.model
    vpr = inner.vocab_per_rank
    vrows = (rank * vpr, (rank + 1) * vpr)
    putter("model.")("embed_weight", reader.get("model.embed_tokens.weight", vrows))
    putter("model.")("norm.weight", reader.get("model.norm.weight"))
    putter("")("lm_head_weight", reader.get("lm_head.weight", vrows))

    for i, layer in enumerate(inner.layers):
        _layer_entries(layer, reader, i, rank, putter, f"model.layers.{i}.", chunks)

    _check_complete(params, sd)
    n_sparse = sum(1 for layer in inner.layers if layer.is_sparse)
    logger.info(
        "MiMo-V2 rank %d: loaded %d tensors, %d layers (%d MoE), "
        "%d experts of each MoE layer on this rank.",
        rank,
        len(sd),
        len(inner.layers),
        n_sparse,
        inner.experts_per_rank,
    )
    return sd
