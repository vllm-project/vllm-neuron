# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""HF reference causal LM for the Step-3.5-Flash tests.

transformers has a text model for this checkpoint (``Step3p7TextModel``; its
config class ``Step3p7TextConfig`` has the model type ``step3p5`` and reads the
published ``config.json``), but no causal LM class for it, and the remote code
of the checkpoint is not used. :class:`Step3p5Reference` builds the text model
on the meta device, fills it with the checkpoint tensors in the target dtype,
and puts the untied ``lm_head`` on top. It is the ``model_loader`` of
``get_cached_reference_goldens`` and the reference of the CPU unit tests.

The key renames from the checkpoint to ``Step3p7TextModel`` do not change
values, except one concatenation: the routed gate and up weights ``[E, I, H]``
join on dim 1 into the HF ``gate_up_proj`` tensor. The multi-token prediction
layers (index 45 and up) are not part of the decoder, so they are not read.

The router weight and the router bias stay in fp32 in every dtype. The
checkpoint sets ``need_fp32_gate``, and the modeling code that ships with the
checkpoint computes the router logits in fp32. ``Step3p7TopKRouter`` computes
the logits in the dtype of its weight, so an fp32 weight gives that fp32 gate.
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

logger = logging.getLogger(__name__)

_MOE_RENAMES = {
    ".moe.gate.weight": ".mlp.gate.weight",
    ".moe.router_bias": ".mlp.gate.e_score_correction_bias",
    ".moe.down_proj.weight": ".mlp.experts.down_proj",
    ".share_expert.": ".mlp.shared_experts.",
}


def hf_text_config(checkpoint: str, config=None):
    """Return the transformers ``Step3p7TextConfig`` with eager attention."""
    from transformers.models.step3p7.configuration_step3p7 import Step3p7TextConfig

    if config is None or not isinstance(config, Step3p7TextConfig):
        with open(Path(checkpoint) / "config.json") as f:
            config = Step3p7TextConfig(**json.load(f))
    config._attn_implementation = "eager"
    return config


def hf_key_for(key: str, num_layers: int) -> str | None:
    """Return the ``Step3p7TextModel`` key of a checkpoint key, or None.

    None means that the key is not a decoder key (the ``lm_head``, an MTP
    layer), or that it is a routed gate or up weight, which joins its pair in
    :func:`load_state`.

    Example:
        >>> hf_key_for("model.layers.3.moe.router_bias", 45)
        'layers.3.mlp.gate.e_score_correction_bias'
        >>> hf_key_for("model.layers.45.eh_proj.weight", 45) is None
        True
    """
    if not key.startswith("model."):
        return None
    name = key[len("model.") :]
    if name.startswith("layers.") and int(name.split(".")[1]) >= num_layers:
        return None
    if ".moe.gate_proj." in name or ".moe.up_proj." in name:
        return None
    for old, new in _MOE_RENAMES.items():
        if old in name:
            return name.replace(old, new)
    return name


def _keep_fp32(hf_key: str) -> bool:
    return hf_key.endswith(".mlp.gate.weight") or hf_key.endswith(
        ".e_score_correction_bias"
    )


class _Reader:
    """Read checkpoint tensors by key. Keep each shard open once."""

    def __init__(self, checkpoint: str):
        self.root = Path(checkpoint)
        index = self.root / "model.safetensors.index.json"
        if index.is_file():
            with open(index) as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            from safetensors import safe_open

            with safe_open(str(self.root / "model.safetensors"), "pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles = {}

    def get(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        name = self.weight_map[key]
        if name not in self._handles:
            self._handles[name] = safe_open(str(self.root / name), framework="pt")
        return self._handles[name].get_tensor(key)


def load_state(checkpoint: str, num_layers: int, dtype: torch.dtype):
    """Return the ``Step3p7TextModel`` state dict and the ``lm_head`` weight."""
    reader = _Reader(checkpoint)
    state = {}
    for key in reader.weight_map:
        hf_key = hf_key_for(key, num_layers)
        if hf_key is None:
            continue
        target = torch.float32 if _keep_fp32(hf_key) else dtype
        state[hf_key] = reader.get(key).to(target)
    for layer in range(num_layers):
        gate_key = f"model.layers.{layer}.moe.gate_proj.weight"
        if gate_key not in reader.weight_map:
            continue
        gate = reader.get(gate_key).to(dtype)
        up = reader.get(f"model.layers.{layer}.moe.up_proj.weight").to(dtype)
        state[f"layers.{layer}.mlp.experts.gate_up_proj"] = torch.cat([gate, up], dim=1)
        del gate, up
    lm_head = reader.get("lm_head.weight").to(dtype)
    return state, lm_head


class Step3p5HFReference(nn.Module):
    """``Step3p7TextModel`` backbone plus the checkpoint LM head.

    The forward signature matches what ``generate_reference_logits`` and
    ``generate_teacher_forced_logits`` call.
    """

    def __init__(self, backbone: nn.Module, lm_head_weight: torch.Tensor):
        super().__init__()
        self.model = backbone
        self.config = backbone.config
        self.lm_head = nn.Parameter(lm_head_weight, requires_grad=False)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
        **kwargs,
    ):
        del return_dict, kwargs
        position_ids = None
        if cache_position is not None:
            position_ids = cache_position.unsqueeze(0)
        out = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        hidden = out.last_hidden_state
        logits = (hidden @ self.lm_head.T.to(hidden.dtype)).float()
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


class Step3p5Reference:
    """``model_loader`` for ``get_cached_reference_goldens``.

    ``loader(checkpoint, dtype, config=None)`` returns the HF reference in
    ``dtype``. The model is built on the meta device and takes the checkpoint
    tensors with ``assign=True``, so the host keeps one copy of the weights.
    """

    def __call__(self, checkpoint: str, dtype: torch.dtype, config=None) -> nn.Module:
        from transformers.models.step3p7.modeling_step3p7 import (
            Step3p7RotaryEmbedding,
            Step3p7TextModel,
        )

        cfg = hf_text_config(checkpoint, config)
        with torch.device("meta"):
            backbone = Step3p7TextModel(cfg)
        state, lm_head = load_state(checkpoint, cfg.num_hidden_layers, dtype)
        backbone.load_state_dict(state, strict=True, assign=True)
        del state
        # The RoPE buffers are not persistent, so the meta build leaves them
        # empty. Build them again on CPU.
        backbone.rotary_emb = Step3p7RotaryEmbedding(cfg)
        meta = [n for n, t in backbone.state_dict().items() if t.is_meta]
        if meta:
            raise RuntimeError(
                f"{len(meta)} reference tensors have no checkpoint value, for "
                f"example {meta[:4]}. Check the checkpoint key renames."
            )
        logger.info(
            "Step-3.5-Flash HF reference: %d layers in %s.",
            cfg.num_hidden_layers,
            dtype,
        )
        return Step3p5HFReference(backbone, lm_head).eval()
