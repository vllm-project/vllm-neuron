# SPDX-License-Identifier: Apache-2.0
"""EmbeddingGemma: a bidirectional Gemma3 text encoder for the pooling runner.

    input_ids -> embed * sqrt(H) -> N x Gemma3 layer -> norm -> [T, H]
              -> pooler on the host: mean -> 2 x Dense -> (truncate) -> L2 norm

The runner packs complete prompts into one flat batch. A token at flat index
``i`` with position ``p`` belongs to the sequence that starts at ``i - p``.
"""

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.model_executor.layers.pooler import DispatchPooler

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import FULL_ATTENTION, SLIDING_ATTENTION, EmbeddingGemmaConfig


def attention_bounds(
    positions: torch.Tensor, radius: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Return the ``[min, max)`` key range ``[T, 1]`` of each query, per layer type.

    A padding token has position 0, so it forms its own sequence.
    """
    idx = torch.arange(positions.shape[0], dtype=torch.int32, device=positions.device)
    start = torch.clamp(idx - positions.to(torch.int32), min=0)
    same_seq = start[:, None] == start[None, :]
    end = (same_seq.to(torch.int32) * (idx + 1)[None, :]).amax(dim=1)
    return {
        FULL_ATTENTION: (start[:, None], end[:, None]),
        SLIDING_ATTENTION: (
            torch.maximum(start, idx - radius)[:, None],
            torch.minimum(end, idx + radius + 1)[:, None],
        ),
    }


def rotary_table(
    positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the RoPE ``(cos, sin)`` ``[T, 1, D]``, computed in FP32."""
    exponent = (
        torch.arange(0, head_dim, 2, dtype=torch.int64, device=positions.device).float()
        / head_dim
    )
    freqs = positions.float()[:, None] * (1.0 / theta**exponent)[None, :]
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


class EmbeddingGemmaRMSNorm(nn.Module):
    """Gemma3 RMSNorm. The checkpoint weight is zero-centered: gamma is ``1 + w``."""

    def __init__(self, size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).to(x.dtype)


class EmbeddingGemmaAttention(nn.Module):
    """Bidirectional GQA with QK-norm and per-query key bounds."""

    def __init__(self, config: EmbeddingGemmaConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.rope_theta = config.rope_theta[self.layer_type]
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.scaling = config.query_pre_attn_scalar**-0.5
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype
            )
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, config.hidden_size, dtype=self.dtype)
        )
        self.q_norm = EmbeddingGemmaRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )
        self.k_norm = EmbeddingGemmaRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )
        # The runner binds a KV cache to each layer. The encoder does not use it.
        self.k_cache = None
        self.v_cache = None

        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                shard_dim=1,
                num_shards=1,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.q_size,
                num_shards=1,
                is_storage_transposed=True,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        bounds: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0), qkv_weights=self.qkv_proj_weight
        ).squeeze(0)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self.q_norm(q.reshape(tokens, self.num_heads, self.head_dim))
        k = self.k_norm(k.reshape(tokens, self.num_kv_heads, self.head_dim))
        v = v.reshape(tokens, self.num_kv_heads, self.head_dim)
        q = apply_rotary(q, *rope)
        k = apply_rotary(k, *rope)

        # head_dim 256 is above the 128 limit of the attention_cte kernel, so
        # NF.flash_attention takes its PyTorch path on Neuron too.
        output = NF.flash_attention(
            q.transpose(0, 1).contiguous(),
            k.transpose(0, 1).contiguous(),
            v.transpose(0, 1).contiguous(),
            scale=self.scaling,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=bounds[0].expand(self.num_heads, tokens, 1).contiguous(),
            bound_max=bounds[1].expand(self.num_heads, tokens, 1).contiguous(),
        )
        output = output.transpose(0, 1).reshape(1, tokens, self.q_size)
        return NF.o_proj(output, self.o_proj_weight).squeeze(0)


class EmbeddingGemmaMLP(nn.Module):
    """``down(gelu_tanh(gate(x)) * up(x))``."""

    def __init__(self, config: EmbeddingGemmaConfig):
        super().__init__()
        h, i, dtype = config.hidden_size, config.intermediate_size, config.torch_dtype
        self.gate_proj_weight = nn.Parameter(torch.empty(h, i, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(h, i, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(i, h, dtype=dtype))
        for param, shard_dim in (
            (self.gate_proj_weight, 1),
            (self.up_proj_weight, 1),
            (self.down_proj_weight, 0),
        ):
            set_weight_loader(
                param,
                sharding_weight_loader(
                    shard_dim=shard_dim,
                    shard_size=i,
                    num_shards=1,
                    is_storage_transposed=True,
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The ATen op, because the graph tracer refuses F.gelu (see the
        # ModernBERT port).
        gate = torch.ops.aten.gelu.default(
            x @ self.gate_proj_weight, approximate="tanh"
        )
        return (gate * (x @ self.up_proj_weight)) @ self.down_proj_weight


class EmbeddingGemmaLayer(nn.Module):
    def __init__(self, config: EmbeddingGemmaConfig, layer_idx: int):
        super().__init__()
        norm_args = (config.hidden_size, config.rms_norm_eps, config.torch_dtype)
        self.input_layernorm = EmbeddingGemmaRMSNorm(*norm_args)
        self.post_attention_layernorm = EmbeddingGemmaRMSNorm(*norm_args)
        self.pre_feedforward_layernorm = EmbeddingGemmaRMSNorm(*norm_args)
        self.post_feedforward_layernorm = EmbeddingGemmaRMSNorm(*norm_args)
        self.self_attn = EmbeddingGemmaAttention(config, layer_idx)
        self.mlp = EmbeddingGemmaMLP(config)

    def forward(self, x: torch.Tensor, rope: dict, bounds: dict) -> torch.Tensor:
        layer_type = self.self_attn.layer_type
        attn = self.self_attn(
            self.input_layernorm(x), rope[layer_type], bounds[layer_type]
        )
        x = x + self.post_attention_layernorm(attn)
        mlp = self.mlp(self.pre_feedforward_layernorm(x))
        return x + self.post_feedforward_layernorm(mlp)


class EmbeddingGemmaEncoder(nn.Module):
    """The backbone. Returns the hidden states ``[T, H]`` after the final norm."""

    def __init__(self, config: EmbeddingGemmaConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, dtype=config.torch_dtype
        )
        # HF rounds sqrt(hidden_size) to the weight dtype.
        self.embed_scale = float(
            torch.tensor(
                config.hidden_size**0.5, dtype=config.torch_dtype, device="cpu"
            )
        )
        self.layers = nn.ModuleList(
            EmbeddingGemmaLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = EmbeddingGemmaRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = NF.embedding(input_ids, self.embed_tokens.weight) * self.embed_scale
        x = NF.merge_prompt_embeds(x, inputs_embeds, is_token_ids)
        bounds = attention_bounds(positions, self.config.window_radius)
        rope = {
            layer_type: rotary_table(positions, self.config.head_dim, theta, x.dtype)
            for layer_type, theta in self.config.rope_theta.items()
        }
        for layer in self.layers:
            x = layer(x, rope, bounds)
        return self.norm(x)

    def checkpoint_mappings(self, names: set[str]) -> dict[str, str | list[str]]:
        """Map the parameter names to the checkpoint keys (root or ``model.``)."""
        prefix = "" if "embed_tokens.weight" in names else "model."
        mappings: dict[str, str | list[str]] = {}
        for name, _ in self.named_parameters():
            key = prefix + name.replace("_proj_weight", "_proj.weight")
            if "qkv_proj" in key:
                mappings[name] = [key.replace("qkv_proj", f"{p}_proj") for p in "qkv"]
            else:
                mappings[name] = key
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        mappings = self.checkpoint_mappings(checkpoint.get_tensor_names())
        result = checkpoint.load_sharded(0, 1, self, mappings, device)
        if result.unexpected_keys:
            raise RuntimeError(f"Unused checkpoint keys: {result.unexpected_keys}.")
        dtype = self.config.torch_dtype
        self.load_state_dict(
            {name: t.to(dtype) for name, t in result.state_dict.items()},
            strict=True,
            assign=True,
        )


def build_pooler(vllm_config) -> DispatchPooler:
    """Build mean pooling, the two Dense layers and the L2 norm on the host."""
    from vllm.transformers_utils.config import try_get_dense_modules

    model_config = vllm_config.model_config
    # The runner builds the model on the meta device. The projection weights
    # load during construction, so they need a real device.
    with torch.device("cpu"):
        pooler = DispatchPooler.for_embedding(model_config.pooler_config)

    # vLLM logs a failed projection load and continues without the projection.
    # The embeddings would be wrong with no error, so stop here instead.
    expected = try_get_dense_modules(model_config.model, model_config.revision) or []
    projector = pooler.poolers_by_task["embed"].head.projector
    loaded = [m for m in (projector or []) if isinstance(m, nn.Linear)]
    if len(loaded) != len(expected):
        raise RuntimeError(
            f"Loaded {len(loaded)} of the {len(expected)} Dense projection layers "
            "that the checkpoint's modules.json lists."
        )
    return pooler


class EmbeddingGemmaForEmbedding(nn.Module):
    """EmbeddingGemma backbone and pooler. It has no LM head and no decode phase."""

    is_pooling_model = True
    default_seq_pooling_type = "MEAN"
    attn_type = "encoder_only"

    def __init__(self, config: EmbeddingGemmaConfig, vllm_config):
        super().__init__()
        self.config = config
        self._validate_vllm_config(vllm_config)
        self.model = EmbeddingGemmaEncoder(config)
        self.pooler = build_pooler(vllm_config)

    @staticmethod
    def _validate_vllm_config(vllm_config) -> None:
        model_config = vllm_config.model_config
        if model_config.runner_type != "pooling":
            raise ValueError(
                "EmbeddingGemma is an encoder. Launch with --runner pooling."
            )
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("EmbeddingGemma supports --tensor-parallel-size 1 only.")
        cache_config = vllm_config.cache_config
        if cache_config.enable_prefix_caching:
            raise ValueError(
                "Bidirectional attention does not support prefix caching. "
                "Launch with --no-enable-prefix-caching."
            )
        if (getattr(cache_config, "cache_dtype", None) or "").startswith("fp8"):
            raise ValueError("EmbeddingGemma does not support an FP8 KV cache.")
        scheduler_config = vllm_config.scheduler_config
        if (
            scheduler_config.enable_chunked_prefill
            and scheduler_config.max_num_batched_tokens < model_config.max_model_len
        ):
            raise ValueError(
                "Bidirectional attention does not support chunked prefill. Set "
                "--max-num-batched-tokens to --max-model-len or larger."
            )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> "EmbeddingGemmaForEmbedding":
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        config = EmbeddingGemmaConfig.from_configs(
            hf_config, neuron_config, vllm_config.model_config.dtype
        )
        return cls(config, vllm_config)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds, is_token_ids)

    # The runner calls these two hooks on every model.

    def get_kv_spec(self) -> KVSpec:
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=layer.self_attn.num_kv_heads,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
                for i, layer in enumerate(self.model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for i, layer in enumerate(self.model.layers):
            cache = kv_caches[f"layers.{i}.self_attn"]
            layer.self_attn.k_cache, layer.self_attn.v_cache = cache[0], cache[1]

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load the backbone. The pooler loaded its weights at construction."""
        self.model.load_weights(checkpoint_path, device, cache_dir)
