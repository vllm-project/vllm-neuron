# SPDX-License-Identifier: Apache-2.0
import math
from dataclasses import dataclass, field, replace
from typing import Any, List, Literal, NamedTuple

# The GPT-OSS decode giga-kernel variants (NeuronConfig.gk_variant).
GK_VARIANT_C128 = "c128"
GK_VARIANT_C512 = "c512"
GK_VARIANT_C1024 = "c1024"
GK_VARIANTS = (GK_VARIANT_C128, GK_VARIANT_C512, GK_VARIANT_C1024)
# The variants with the dynamic (DLoC) MoE and the stacked KV cache.
GK_DLOC_VARIANTS = (GK_VARIANT_C512, GK_VARIANT_C1024)


# TODO: expand support of device sampling configs
class OnDeviceSamplingConfig:
    def __init__(self, **kwargs: Any):
        all_greedy_val = kwargs.pop("all_greedy", False)
        # Handle string "true"/"false" from config
        if isinstance(all_greedy_val, str):
            self.all_greedy = all_greedy_val.lower() in ("true", "1", "yes")
        else:
            self.all_greedy = bool(all_greedy_val)

        self.max_top_k = int(kwargs.pop("max_top_k", 256))

        deterministic_val = kwargs.pop("deterministic", False)
        if isinstance(deterministic_val, str):
            self.deterministic = deterministic_val.lower() in ("true", "1", "yes")
        else:
            self.deterministic = bool(deterministic_val)

        # Data-parallel sampling degree (1 = disabled, >1 = batch sharding)
        self.sampling_dp_degree = int(kwargs.pop("sampling_dp_degree", 1))

        # Debug/validation only: when True, capture the sampling top-k outputs
        # (values, indices) via the tensor-capture facility. No-op unless a
        # tensor_capture config is also active (TensorRegistry must be set); the
        # if-guard folds to a constant at trace time, so the default-False path
        # leaves the compiled graph unchanged.
        capture_topk_val = kwargs.pop("capture_topk", False)
        if isinstance(capture_topk_val, str):
            self.capture_topk = capture_topk_val.lower() in ("true", "1", "yes")
        else:
            self.capture_topk = bool(capture_topk_val)


@dataclass
class TensorCaptureConfig:
    """Configuration for tensor capture debugging.

    Args:
        modules: List of module paths for hook-based capture
            (e.g., ["model.layers.0", "lm_head"])
        capture_dir: Directory to save captured tensors
        capture_filter: Optional list of tensor names for write-time
            filtering. When set, only captured tensors whose names match
            this list are written to disk; all others are silently
            skipped.
    """

    modules: List[str] = field(default_factory=list)
    draft_modules: List[str] = field(default_factory=list)
    capture_dir: str = "/tmp/vllm_neuron_tensor_captures"
    capture_filter: List[str] | None = None


@dataclass
class TensorReplacementConfig:
    """Configuration for tensor replacement.

    Args:
        tensors: Per-prompt reference tensors as a list of
            {module_name: [step_tensors]} dicts, where list index
            is the prompt index, step 0 is prefill, steps 1+ are decode.
        tensors_path: Path to a torch.save'd file containing
            tensors. Used for online serving where tensors cannot
            be passed in-memory via JSON config.
        prompt_token_ids: Per-prompt input token IDs used to match
            incoming requests to the correct prompt captures via
            prefix hashing. Required for multi-prompt validation.
        prompt_token_ids_path: Path to a torch.save'd file containing
            prompt_token_ids. Used for online serving.
    """

    tensors: list = field(default_factory=list, repr=False)
    tensors_path: str | None = None
    prompt_token_ids: list | None = field(default=None, repr=False)
    prompt_token_ids_path: str | None = None

    def resolve(self) -> tuple[list, list | None]:
        """Validate config and load tensors/prompt_token_ids from paths if needed."""
        import torch

        tensors = self.tensors
        if tensors and self.tensors_path:
            raise ValueError(
                "tensor_replacement: specify either 'tensors' or "
                "'tensors_path', not both."
            )
        if not tensors and self.tensors_path:
            tensors = torch.load(self.tensors_path, weights_only=True)
        if not tensors:
            raise ValueError(
                "tensor_replacement: must specify either 'tensors' or "
                "'tensors_path' with valid data."
            )

        prompt_token_ids = self.prompt_token_ids
        if not prompt_token_ids and self.prompt_token_ids_path:
            prompt_token_ids = torch.load(self.prompt_token_ids_path, weights_only=True)

        return tensors, prompt_token_ids

    def __repr__(self):
        if self.tensors_path:
            return f"TensorReplacementConfig(path={self.tensors_path!r})"
        n_prompts = len(self.tensors)
        n_modules = len(self.tensors[0]) if n_prompts > 0 else 0
        return f"TensorReplacementConfig(prompts={n_prompts}, modules={n_modules})"


@dataclass
class NeuronConfig:
    # TODO: Revisit sharding config consistency between vLLM Neuron and vLLM.
    # In the case of EP, we define an ep_degree argument in NeuronConfig because vLLM doesn't
    # support configuring EP degree.
    ep_degree: int = 1  # Expert parallelism degree
    attention_dp_size: int = (
        1  # KV data parallelism size (decode-only Q/O sharding across DP)
    )
    embedding_dp_size: int = 1  # Shard Embedding across TP * this many DP ranks
    lm_head_dp_size: int = 1  # Shard LM Head across TP * this many DP ranks
    mlp_dp_size: int = 1  # Shard dense MLP across TP * this many DP ranks
    # Shard the Eagle3 draft MLP across TP * this many DP ranks. None inherits
    # mlp_dp_size.
    draft_mlp_dp_size: int | None = None
    on_device_sampling_config: OnDeviceSamplingConfig | None = field(
        default_factory=OnDeviceSamplingConfig
    )
    # Full-vocabulary stochastic sampling with selected-token logprobs, for RL
    # rollouts. "cpu" keeps the sampler chosen by on_device_sampling_config.
    # "nki" runs vllm_neuron/functional/stochastic_sampling.py on the device:
    # inside the model graph when on_device_sampling_config is set (works with
    # async scheduling; the model must set nki_in_graph_sampling), or as a
    # separate graph after the gathered LM head when it is None (synchronous
    # scheduling only). Requests are limited to what the kernel computes; see
    # vllm_neuron/vllm/sample/nki_sampler.py:validate_nki_sampling_params.
    stochastic_sampling_backend: Literal["cpu", "nki"] = "cpu"
    # TODO: Remove max_logprobs from NeuronConfig; use vllm_config directly in the model instead
    max_logprobs: int = 0  # 0 = logprobs disabled; -1 = gather all logits for logprobs;
    tensor_capture: TensorCaptureConfig | None = None
    tensor_replacement: TensorReplacementConfig | None = None
    kv_segment_size_buckets: list[int] | None = None
    # Alternative to max_logprobs for test validation. Avoids the serialization
    # inefficiency of vLLM's logprobs pipeline by writing raw logits directly to
    # /dev/shm/{debug_logits_dir}/ with position metadata.
    # Used by e2e logit tests to compare Neuron outputs against golden baselines.
    debug_logits_dir: str | None = None
    # Model quantization type (e.g., "bf16", "mxfp4", "mxfp8")
    quantization: str | None = None
    # all2all communication backend when EP is enabled. vLLM's --all2all-backend
    # Literal does not include 'neuron'.
    all2all_backend: Literal[None, "neuron"] = None
    # Substring-match list of parameter FQNs to KEEP in bf16, i.e. skip during
    # CPU dequant/quantization. A parameter keeps bf16 iff any entry in this
    # list is a substring of its fully-qualified name. None/[] => convert
    # everything the active quantization path supports. Mirrors the NxDI /
    # AWSNeuronEval modules_to_not_convert convention.
    modules_to_not_convert: list[str] | None = None
    # Bucket configurations for scheduling
    num_batched_tokens_buckets: list[int] | None = None
    num_seqs_buckets: list[int] | None = None
    # Decode context-length bucketing. When set, decode is compiled per
    # (batch_bucket, ctx_bucket) pair plus a max_model_len fallback NEFF.
    # See docs/design/vllm/decode-context-length-bucketing.md.
    decode_context_length_buckets: list[int] | None = None
    # Structured outputs are request-level. Keep this disabled by default for
    # SO-off perf mode. Set true for servers that need to accept SO requests.
    enable_structured_outputs: bool = False
    # Opt-in to the swizzled packed FP8 K cache layout. When enabled (and the
    # KV cache dtype is float8_e4m3fn), K is stored as
    # [num_blocks, kv_heads, block_size // 2, head_size, 2] so the attention
    # kernels can bf16-reinterpret + DMA-transpose the K load. Only models wired
    # for the packed layout (currently GPT-OSS and Llama3 incl. Eagle3)
    # support it; left off by default so other models keep
    # the standard 4-D FP8 cache.
    #
    # Packed-KV caveat: the QK-swap decode kernel path (packed K,
    # block-KV, long context) has a vector-DGE out-of-bounds defect that
    # swap-on/off testing has not fully cleared. Root cause is unresolved in
    # the shared attention_tkg kernel as of this writing.
    # vllm_neuron/envs.py forces NKILIB_EXPERIMENTAL_ATTN_TKG_NO_SWAP on
    # unconditionally at import time, so fp8_packed_kv is safe to enable
    # here; no separate flag needed.
    fp8_packed_kv: bool = False
    # Maximum number of jump forward tokens to accept per request during a single iteration.
    # Only impacts flow execution when structured outputs is enabled. Defaults to 0
    # (disabled) so existing SO servers do not silently opt into JF decoding on upgrade;
    # set max_jump_forward_tokens > 0 to enable.
    max_jump_forward_tokens: int = 0
    # GPT-OSS decode giga-kernel: the resolved decision, not the user request.
    # The user value in the neuron_config dict has three states (unset, true,
    # false). Platform check_and_update_config resolves it before NeuronConfig is
    # built, and it leaves the key unset for an automatic "off", so the default of
    # this field is False (see gk_decode_constraints).
    gk_decode: bool = False
    # The giga-kernel package that runs when gk_decode is on. The customer sets it: "c128"
    # (static MoE), or "c512" or "c1024" (dynamic DLoC MoE, a stacked KV cache, and
    # VLLM_NEURON_MEGA_GIGA=<variant> on every process). See docs/design/vllm/gpt-oss-gk-decode.md.
    gk_variant: str = GK_VARIANT_C128
    # The pool serves decode only, so a model can skip its prefill-only weights.
    # Derived from kv_role in platform check_and_update_config, not customer-set.
    # True only for kv_role="kv_consumer". A kv_both pool serves prefill too.
    decode_only_weights: bool = False
    # All-to-all hop sizes for the GPT-OSS chunked decode tail. The gate supports
    # only (8, 16). Keep (128,) parseable for older configurations; the gate uses
    # the Torch fallback for unsupported values.
    gpt_oss_tail_hops: tuple[int, ...] = (8, 16)
    # Decode SP: all-reduce -> reduce-scatter + all-gather on token shards; Qwen3-32B MXFP8, tokens % TP == 0 only.
    enable_decode_sequence_parallel: bool = False
    # Rows of the DeltaNet state snapshot buffers of a hybrid model (Qwen3.5), row 0
    # included. 0 disables the snapshots, which prefix caching needs. Derived in
    # platform check_and_update_config, not customer-set: the default is 129 with
    # prefix caching and 0 without it; VLLM_NEURON_BACKEND_DELTANET_SNAPSHOT_ROWS
    # overrides it.
    deltanet_snapshot_rows: int = 0

    @classmethod
    def from_dict(cls, config_dict: dict) -> "NeuronConfig":
        """Build NeuronConfig from a dictionary (e.g., from additional_config['neuron_config']).

        Args:
            config_dict: Dictionary with neuron configuration options.

        Returns:
            NeuronConfig instance with parsed values.
        """
        # Parse on_device_sampling_config
        on_device_sampling_dict = config_dict.get("on_device_sampling_config")
        if on_device_sampling_dict is not None:
            on_device_sampling_config = OnDeviceSamplingConfig(
                **on_device_sampling_dict
            )
        elif "on_device_sampling_config" in config_dict:
            # Explicitly set to None → disable ODS
            on_device_sampling_config = None
        else:
            # Key absent → use default (ODS enabled)
            on_device_sampling_config = OnDeviceSamplingConfig()

        # Parse tensor_capture config
        tensor_capture = None
        tensor_capture_dict = config_dict.get("tensor_capture")
        if tensor_capture_dict is not None:
            tensor_capture = TensorCaptureConfig(
                modules=tensor_capture_dict.get("modules", []),
                draft_modules=tensor_capture_dict.get("draft_modules", []),
                capture_dir=tensor_capture_dict.get(
                    "capture_dir", "/tmp/vllm_neuron_tensor_captures"
                ),
                capture_filter=tensor_capture_dict.get("capture_filter"),
            )

        # Parse tensor_replacement config
        tensor_replacement = None
        tensor_replacement_value = config_dict.get("tensor_replacement")
        if tensor_replacement_value is not None:
            if isinstance(tensor_replacement_value, TensorReplacementConfig):
                tensor_replacement = tensor_replacement_value
            else:
                tensor_replacement = TensorReplacementConfig(
                    tensors=tensor_replacement_value.get("tensors", []),
                    tensors_path=tensor_replacement_value.get("tensors_path"),
                    prompt_token_ids=tensor_replacement_value.get("prompt_token_ids"),
                    prompt_token_ids_path=tensor_replacement_value.get(
                        "prompt_token_ids_path"
                    ),
                )

        return cls(
            ep_degree=config_dict.get("ep_degree", 1),
            attention_dp_size=config_dict.get("attention_dp_size", 1),
            embedding_dp_size=config_dict.get("embedding_dp_size", 1),
            lm_head_dp_size=config_dict.get("lm_head_dp_size", 1),
            mlp_dp_size=config_dict.get("mlp_dp_size", 1),
            draft_mlp_dp_size=config_dict.get("draft_mlp_dp_size"),
            on_device_sampling_config=on_device_sampling_config,
            stochastic_sampling_backend=config_dict.get(
                "stochastic_sampling_backend", "cpu"
            ),
            max_logprobs=config_dict.get("max_logprobs", 0),
            tensor_capture=tensor_capture,
            tensor_replacement=tensor_replacement,
            kv_segment_size_buckets=config_dict.get("kv_segment_size_buckets"),
            debug_logits_dir=config_dict.get("debug_logits_dir"),
            quantization=config_dict.get("quantization"),
            all2all_backend=config_dict.get("all2all_backend"),
            modules_to_not_convert=config_dict.get("modules_to_not_convert"),
            num_batched_tokens_buckets=config_dict.get("num_batched_tokens_buckets"),
            num_seqs_buckets=config_dict.get("num_seqs_buckets"),
            decode_context_length_buckets=config_dict.get(
                "decode_context_length_buckets"
            ),
            enable_structured_outputs=config_dict.get(
                "enable_structured_outputs", False
            ),
            fp8_packed_kv=config_dict.get("fp8_packed_kv", False),
            max_jump_forward_tokens=config_dict.get("max_jump_forward_tokens", 0),
            gk_decode=config_dict.get("gk_decode", False),
            gk_variant=config_dict.get("gk_variant", GK_VARIANT_C128),
            decode_only_weights=config_dict.get("decode_only_weights", False),
            # JSON and YAML give a list, and the kernel wants a tuple.
            gpt_oss_tail_hops=tuple(config_dict.get("gpt_oss_tail_hops", (8, 16))),
            enable_decode_sequence_parallel=config_dict.get(
                "enable_decode_sequence_parallel", False
            ),
            deltanet_snapshot_rows=config_dict.get("deltanet_snapshot_rows", 0),
        )

    def __post_init__(self):
        """Validate configuration."""
        if self.stochastic_sampling_backend not in ("cpu", "nki"):
            raise ValueError(
                "stochastic_sampling_backend must be 'cpu' or 'nki', got "
                f"{self.stochastic_sampling_backend!r}"
            )
        if not isinstance(self.ep_degree, int) or self.ep_degree < 1:
            raise ValueError(
                f"ep_degree must be a positive integer, got {self.ep_degree}"
            )
        if not isinstance(self.attention_dp_size, int) or self.attention_dp_size < 1:
            raise ValueError(
                f"attention_dp_size must be a positive integer, got {self.attention_dp_size}"
            )
        if not isinstance(self.embedding_dp_size, int) or self.embedding_dp_size < 1:
            raise ValueError(
                f"embedding_dp_size must be a positive integer, got {self.embedding_dp_size}"
            )
        if not isinstance(self.lm_head_dp_size, int) or self.lm_head_dp_size < 1:
            raise ValueError(
                f"lm_head_dp_size must be a positive integer, got {self.lm_head_dp_size}"
            )
        if not isinstance(self.mlp_dp_size, int) or self.mlp_dp_size < 1:
            raise ValueError(
                f"mlp_dp_size must be a positive integer, got {self.mlp_dp_size}"
            )
        if self.draft_mlp_dp_size is None:
            self.draft_mlp_dp_size = self.mlp_dp_size
        if not isinstance(self.draft_mlp_dp_size, int) or self.draft_mlp_dp_size < 1:
            raise ValueError(
                "draft_mlp_dp_size must be a positive integer, "
                f"got {self.draft_mlp_dp_size}"
            )
        if not isinstance(self.enable_structured_outputs, bool):
            raise ValueError(
                "enable_structured_outputs must be a boolean, "
                f"got {self.enable_structured_outputs}"
            )
        if not isinstance(self.enable_decode_sequence_parallel, bool):
            raise ValueError(
                "enable_decode_sequence_parallel must be a boolean, "
                f"got {self.enable_decode_sequence_parallel}"
            )
        if (
            not isinstance(self.max_jump_forward_tokens, int)
            or self.max_jump_forward_tokens < 0
        ):
            raise ValueError(
                "max_jump_forward_tokens must be a valid int, "
                f"got {self.max_jump_forward_tokens}"
            )
        if not self.enable_structured_outputs:
            self.max_jump_forward_tokens = 0
        if self.gk_variant not in GK_VARIANTS:
            raise ValueError(
                f"gk_variant must be one of {list(GK_VARIANTS)}, got "
                f"{self.gk_variant!r}. Set neuron_config.gk_variant to a valid "
                "variant, or remove it to use the default (c128)."
            )
        self.gpt_oss_tail_hops = tuple(self.gpt_oss_tail_hops)
        if not self.gpt_oss_tail_hops or any(
            not isinstance(h, int) or h < 1 for h in self.gpt_oss_tail_hops
        ):
            raise ValueError(
                "gpt_oss_tail_hops must be a non-empty sequence of positive integers, "
                f"got {self.gpt_oss_tail_hops}. Give the hop sizes of the all-to-all, "
                "for example (8, 16). The sizes must multiply to the lm_head TP group size."
            )


def compiled_block_count(bucket: int, block_size: int, dp_size: int = 1) -> int:
    """Return the attention block count of the encoder graph for one bucket.

    The graph rounds the bucket up to whole blocks. Then the graph pads the
    count to a multiple of the vision DP degree.

    Args:
        bucket: Vision bucket, in raw tokens.
        block_size: Vision attention block size.
        dp_size: Vision DP degree.

    Returns:
        The block count of the compiled graph.

    Example:
        >>> compiled_block_count(30720, 8192), compiled_block_count(30720, 8192, 16)
        (4, 16)
    """
    return math.ceil(math.ceil(bucket / block_size) / dp_size) * dp_size


class EncoderGraphShape(NamedTuple):
    """One compiled encoder graph.

    The graph input is ``[num_blocks, block_size, ...]``. ``bucket`` is the
    token bucket that gave ``num_blocks``, or ``block_size x num_blocks`` for
    ``encoder_graph_shapes``. ``num_blocks`` is a multiple of ``dp_size`` (DP
    padding).
    """

    block_size: int
    bucket: int
    num_blocks: int


@dataclass
class EncoderNeuronConfig:
    """Neuron-specific configuration for one encoder.

    This config holds the fields and the logic that every encoder shares:
    token bucketing, chunked-attention block size, TP/DP degrees, the
    on-device encoder cache, and the EPD construction-role flags. One config
    class serves every encoder modality. It matches the single ``NeuronConfig``
    for every decoder.

    Args:
        num_encoder_input_buckets: Bucket sizes for the encoder input. Each
            bucket defines one compiled graph. The model sets the unit: a
            vision encoder counts pre-merge tokens, and an audio encoder
            counts blocks.
        encoder_attention_block_size: Block size for chunked encoder attention.
            The encoder sequence splits into blocks of this size for attention.
            With ``encoder_graph_shapes``, this is the smallest block size.
        encoder_graph_shapes: Optional explicit list of the encoder graphs to
            compile, as ``[block_size, num_blocks]`` pairs. Each pair is one
            graph. ``num_blocks`` counts the blocks of all vision DP ranks, so it
            must be a multiple of ``dp_size``. The smallest block size is
            ``encoder_attention_block_size``. With this list, do not set
            ``num_encoder_input_buckets``: the buckets are
            ``block_size x num_blocks`` raw tokens. An encoder run uses the
            smallest block size that holds its largest image or frame, and the
            smallest graph of that size that holds the FFD packing. If no graph
            of that size holds it, the run uses a larger size. Thus small inputs
            do not pay for the block that the largest input needs. Qwen3-ASR
            accepts one block size, and the platform converts the list to
            block-count buckets.
        tp_size: Tensor parallelism degree for the encoder.
            Default 1. When > 1, encoder weights are sharded across tp_size ranks.
        dp_size: Data parallelism degree for the encoder.
            Default 1. When > 1, encoder blocks are scattered across dp_size ranks.
            Must satisfy tp_size * dp_size == world_size after resolution.
        max_encoder_seq_len: Optional cap on the auto-generated max bucket
            size. Limits compilation to only the bucket range the workload
            needs. Ignored when num_encoder_input_buckets is set explicitly.
        mm_encoder_only: Build encoder-only (skip the language model) — the
            encoder-only (E) pool. Sourced from upstream ``--mm-encoder-only``; set
            by the model runner, not parsed from the encoder config dict.
        mm_language_model_only: Build language-only (skip the encoder tower) —
            the Prefill/Decode (PD) pool. Upstream has no equivalent because its
            disaggregated-encoder consumer loads the full model (encoder tower
            built but unused), so this is a plugin flag from ``additional_config``;
            set by the model runner. Mutually exclusive with ``mm_encoder_only``.
        encoder_cache_num_blocks: On-device encoder cache block count, in
            blocks of ``encoder_cache_block_size`` tokens, including one
            scratch block. None (default): NeuronModelRunner derives it from the
            scheduler's encoder_cache_size budget, through the model's
            ``get_encoder_cache_blocks_needed``.
            A set value takes priority on every engine role. The platform raises
            the scheduler's encoder_cache_size to the tokens that the blocks
            hold, so the scheduler keeps as many items as the buffer holds. See
            ``NeuronPlatform._resolve_encoder_cache_size``. Set it to hold more
            than the default budget, for example on an EPD encoder engine, which
            holds each item until a remote consumer pulls it. A value below the
            derived count raises an error at startup.
        encoder_cache_min_hold_time_ms: Minimum time (ms) a cache block stays
            allocated after write before it can be freed. Prevents premature
            reuse when a remote reader (DE/RDMA) hasn't finished pulling the
            data. None = auto (0 for monolithic, 100ms for EPD).
        encoder_cache_block_size: Storage granularity of the on-device encoder
            cache, in post-merger tokens. Decoupled from
            encoder_attention_block_size; the model owns the default and the
            valid values (``SupportsEncoderCacheLayout``). The prefill read
            graph gathers per row, so its size does not depend on this value.
            Vision (Qwen3-VL): None -> 1. Each image / video frame fills its own
            run of fully-packed blocks, so a value above 1 must divide every
            frame's merged-token count.
            Audio (Qwen3-ASR): None -> 1. Each clip fills its own run of
            fully-packed blocks. A value above 1 must divide the chunk length
            (13 tokens for n_window=50) and the token count of every clip.
            NeuronPlatform.validate_request rejects a request that breaks this
            rule, and the model step checks it again before it allocates.
        video_sharding: Split a video that does not fit one vision bucket into
            shards during preprocessing. Default False. Set it on a server for
            long videos. Each shard is a run of whole temporal patch groups and
            becomes its own multimodal item, with its own mm_hash, placeholder
            range and encoder cache entry. The prompt token ids and the M-RoPE
            positions do not change. A video that fits one vision bucket is not
            split. A shard fills the compiled graph of the largest bucket (with
            ``encoder_graph_shapes``, the largest graph of its block size), so
            the number of frames in a shard depends on the frame size. One prefill step encodes up to
            ceil(prefill step tokens / shard embeds) shards, in one encoder run
            for each bucket, and the encoder cache grows to hold those shards.
            Only a model that implements ``SupportsVideoSharding`` (Qwen3-VL)
            reads this field.
    """

    num_encoder_input_buckets: list[int] | None = None
    encoder_attention_block_size: int = 2048
    encoder_graph_shapes: list[tuple[int, int]] | None = None
    tp_size: int = 1
    dp_size: int = 1
    # Default: encoder_attention_block_size (compile only the minimum
    # single-block graph). Resolved in __post_init__.
    max_encoder_seq_len: int | None = None

    # Encoder cache block configs
    # When the cache can only hold one request's embedding, as long as the hold time
    # is less than prefill latency we should not observe any stall in the encoder.
    # When the cache is big enough to hold multiple requests' embeddings,
    # we should not observe stall as well.
    encoder_cache_num_blocks: int | None = None
    encoder_cache_min_hold_time_ms: float | None = None
    # Post-merger tokens per encoder cache block. None -> the model default
    # (vision 1, audio one 13-token chunk). Decoupled from
    # encoder_attention_block_size; see class docstring.
    encoder_cache_block_size: int | None = None

    # Long-video sharding (Qwen3-VL). See class docstring.
    video_sharding: bool = False

    # EPD construction-role flags (both False -> monolith: build both towers).
    mm_encoder_only: bool = False
    mm_language_model_only: bool = False

    # Derived fields — set by resolve_tp_dp
    num_total_encoder_attention_blocks: list[int] | None = None

    def resolve_tp_dp(self, world_size: int) -> tuple[int, int]:
        """Resolve encoder TP and DP sizes, inferring whichever is at default.

        Resolution rules:
          - Both at default (1) → tp_size=1, dp_size=world_size
          - Only tp_size set (dp_size==1) → dp_size = world_size // tp_size
          - Only dp_size set (tp_size==1) → tp_size = world_size // dp_size
          - Both set (neither is 1) → validate tp_size * dp_size == world_size

        After resolution, self.tp_size and self.dp_size hold concrete values
        and num_total_encoder_attention_blocks is recomputed with dp-aligned
        padding.

        Args:
            world_size: Total number of ranks.

        Returns:
            (tp_size, dp_size) tuple.

        Raises:
            ValueError: If constraints are violated.
        """
        tp = self.tp_size
        dp = self.dp_size

        if tp == 1 and dp == 1:
            tp, dp = 1, world_size
        elif tp > 1 and dp == 1:
            if world_size % tp != 0:
                raise ValueError(
                    f"world_size ({world_size}) must be divisible by "
                    f"encoder tp_size ({tp})"
                )
            dp = world_size // tp
        elif dp > 1 and tp == 1:
            if world_size % dp != 0:
                raise ValueError(
                    f"world_size ({world_size}) must be divisible by "
                    f"encoder dp_size ({dp})"
                )
            tp = world_size // dp
        else:
            if tp * dp != world_size:
                raise ValueError(
                    f"encoder tp_size ({tp}) * dp_size ({dp}) = "
                    f"{tp * dp} must equal world_size ({world_size})"
                )

        self.tp_size = tp
        self.dp_size = dp

        # Recompute block counts with dp-aligned padding
        if self.num_encoder_input_buckets is not None:
            self.num_total_encoder_attention_blocks = [
                math.ceil(math.ceil(bucket / self.encoder_attention_block_size) / dp)
                * dp
                for bucket in self.num_encoder_input_buckets
            ]

        return tp, dp

    def __post_init__(self):
        """Validate fields and derive initial block counts."""
        if self.encoder_graph_shapes is not None:
            self._init_graph_shapes()
        if self.max_encoder_seq_len is None:
            self.max_encoder_seq_len = self.encoder_attention_block_size
        if self.tp_size < 1:
            raise ValueError(
                f"encoder tp_size must be a positive integer, got {self.tp_size}"
            )
        if self.dp_size < 1:
            raise ValueError(
                f"encoder dp_size must be a positive integer, got {self.dp_size}"
            )
        if self.max_encoder_seq_len < 1:
            raise ValueError(
                f"max_encoder_seq_len must be a positive integer, got {self.max_encoder_seq_len}"
            )
        if self.num_encoder_input_buckets is not None:
            self.num_total_encoder_attention_blocks = [
                math.ceil(bucket / self.encoder_attention_block_size)
                for bucket in self.num_encoder_input_buckets
            ]
            if self.dp_size > 1:
                self.num_total_encoder_attention_blocks = [
                    math.ceil(nb / self.dp_size) * self.dp_size
                    for nb in self.num_total_encoder_attention_blocks
                ]

    def _init_graph_shapes(self) -> None:
        """Validate ``encoder_graph_shapes``, and derive the buckets from it.

        Raises:
            ValueError: If an entry is not two positive integers, an entry is
                repeated, another bucket option is also set, or the smallest
                block size is not ``encoder_attention_block_size``.
        """
        # Check the format before tuple(): a flat list such as [1024, 8] must
        # give this error, not a TypeError. A bool is an int in Python.
        entries = list(self.encoder_graph_shapes)
        if (
            not entries
            or any(
                not isinstance(entry, (list, tuple)) or len(entry) != 2
                for entry in entries
            )
            or any(
                isinstance(v, bool) or not isinstance(v, int) or v < 1
                for entry in entries
                for v in entry
            )
            or len({tuple(entry) for entry in entries}) != len(entries)
        ):
            raise ValueError(
                f"encoder_graph_shapes is {self.encoder_graph_shapes}. Set a "
                "non-empty list of different [block_size, num_blocks] pairs of "
                "positive integers."
            )
        shapes = sorted(tuple(entry) for entry in entries)
        buckets = sorted({block_size * num_blocks for block_size, num_blocks in shapes})
        if (
            self.num_encoder_input_buckets is not None
            and sorted(self.num_encoder_input_buckets) != buckets
        ):
            raise ValueError(
                "Set encoder_graph_shapes or num_encoder_input_buckets, not both. "
                "encoder_graph_shapes gives the buckets."
            )
        if shapes[0][0] != self.encoder_attention_block_size:
            raise ValueError(
                f"The smallest block size of encoder_graph_shapes ({shapes[0][0]}) "
                f"is not encoder_attention_block_size "
                f"({self.encoder_attention_block_size}). Set "
                "encoder_attention_block_size to the smallest block size, or do "
                "not set it."
            )
        self.encoder_graph_shapes = shapes
        self.num_encoder_input_buckets = buckets

    def check_graph_shapes_dp(self) -> None:
        """Reject a graph whose block count is not a multiple of ``dp_size``.

        Call this only where the encoder graphs compile or run (the VE or the
        monolith), after ``resolve_tp_dp``. An EPD PD pool runs no encoder, and
        its DP degree can differ from the VE pool.

        Raises:
            ValueError: If one ``num_blocks`` does not divide evenly across the
                vision DP ranks.
        """
        dp = self.dp_size
        for block_size, num_blocks in self.encoder_graph_shapes or []:
            if num_blocks % dp:
                lower = num_blocks // dp * dp
                upper = lower + dp
                options = f"{lower} or {upper}" if lower else f"{upper}"
                raise ValueError(
                    f"encoder_graph_shapes has [{block_size}, {num_blocks}]. "
                    f"num_blocks counts the blocks of all {dp} vision DP ranks, so "
                    f"it must be a multiple of {dp}. Use {options}."
                )

    def get_buckets_by_block_size(self) -> dict[int, list[int]]:
        """Return the buckets that each attention block size can use.

        Without ``encoder_graph_shapes``, every block size uses every bucket.
        With it, a block size uses only the capacity of its own graphs
        (``block_size x num_blocks``).

        Returns:
            The sorted buckets, in raw tokens, for each block size.

        Example:
            >>> cfg = EncoderNeuronConfig(
            ...     encoder_attention_block_size=1024,
            ...     encoder_graph_shapes=[[1024, 32], [8192, 4]],
            ... )
            >>> cfg.get_buckets_by_block_size()
            {1024: [32768], 8192: [32768]}
        """
        if self.encoder_graph_shapes is None:
            buckets = sorted(self.num_encoder_input_buckets or [])
            return {size: buckets for size in self.get_attention_block_sizes()}
        by_size: dict[int, list[int]] = {}
        for block_size, num_blocks in self.encoder_graph_shapes:
            by_size.setdefault(block_size, []).append(block_size * num_blocks)
        return by_size

    def get_attention_block_sizes(self) -> list[int]:
        """Return the attention block sizes to compile, smallest first.

        Returns:
            The block sizes of ``encoder_graph_shapes``, or a list with only
            ``encoder_attention_block_size`` when no list is set.

        Example:
            >>> EncoderNeuronConfig(encoder_attention_block_size=1024).get_attention_block_sizes()
            [1024]
        """
        if self.encoder_graph_shapes is not None:
            return sorted({block_size for block_size, _ in self.encoder_graph_shapes})
        return [self.encoder_attention_block_size]

    def for_block_size(self, block_size: int) -> "EncoderNeuronConfig":
        """Return this config with one attention block size, for one graph.

        A model builds its warmup inputs from ``encoder_attention_block_size``.
        So the worker gives each graph a config with the block size of that
        graph. For the smallest size, return this config. ``replace`` runs
        ``__post_init__`` again. It validates the copy and calculates the
        derived block counts again for the new size.

        Args:
            block_size: One of ``get_attention_block_sizes()``.

        Returns:
            A config with ``encoder_attention_block_size=block_size`` and no
            list.

        Example:
            >>> cfg = EncoderNeuronConfig(
            ...     encoder_attention_block_size=1024,
            ...     encoder_graph_shapes=[[1024, 8], [8192, 1]],
            ... )
            >>> cfg.for_block_size(8192).get_attention_block_sizes()
            [8192]
        """
        if block_size == self.encoder_attention_block_size:
            return self
        return replace(
            self, encoder_attention_block_size=block_size, encoder_graph_shapes=None
        )

    def get_encoder_graph_shapes(self) -> list[EncoderGraphShape]:
        """Return one shape for each encoder graph to compile and warm up.

        The order is by block size, then by bucket. Without
        ``encoder_graph_shapes``, there is one shape for each bucket, at
        ``encoder_attention_block_size``.

        Returns:
            One ``EncoderGraphShape`` for each graph. ``num_blocks`` is a
            multiple of ``dp_size`` (DP padding).

        Example:
            >>> cfg = EncoderNeuronConfig(
            ...     num_encoder_input_buckets=[1024, 2048, 8192],
            ...     encoder_attention_block_size=1024,
            ... )
            >>> [tuple(s) for s in cfg.get_encoder_graph_shapes()]
            [(1024, 1024, 1), (1024, 2048, 2), (1024, 8192, 8)]
        """
        if self.encoder_graph_shapes is not None:
            return [
                EncoderGraphShape(block_size, block_size * num_blocks, num_blocks)
                for block_size, num_blocks in self.encoder_graph_shapes
            ]
        block_size = self.encoder_attention_block_size
        return [
            EncoderGraphShape(
                block_size,
                bucket,
                compiled_block_count(bucket, block_size, self.dp_size),
            )
            for bucket in sorted(self.num_encoder_input_buckets or [])
        ]

    @classmethod
    def from_dict(cls, config_dict: dict) -> "EncoderNeuronConfig":
        """Build an encoder neuron config from a dictionary.

        Args:
            config_dict: Dictionary with encoder neuron configuration options.

        Returns:
            An instance of the called class with parsed values.
        """
        graph_shapes = config_dict.get("encoder_graph_shapes")
        # The smallest block of the graph list is the default base size. A bad
        # list keeps 2048, and __post_init__ then reports the list.
        default_block_size = 2048
        if graph_shapes:
            try:
                default_block_size = min(entry[0] for entry in graph_shapes)
            except (TypeError, IndexError, KeyError):
                pass
        return cls(
            num_encoder_input_buckets=config_dict.get("num_encoder_input_buckets"),
            encoder_attention_block_size=config_dict.get(
                "encoder_attention_block_size", default_block_size
            ),
            encoder_graph_shapes=graph_shapes,
            tp_size=config_dict.get("tp_size", 1),
            dp_size=config_dict.get("dp_size", 1),
            max_encoder_seq_len=config_dict.get("max_encoder_seq_len"),
            encoder_cache_num_blocks=config_dict.get("encoder_cache_num_blocks"),
            encoder_cache_min_hold_time_ms=config_dict.get(
                "encoder_cache_min_hold_time_ms"
            ),
            encoder_cache_block_size=config_dict.get("encoder_cache_block_size"),
            video_sharding=config_dict.get("video_sharding", False),
        )

    def set_construction_role(self, multimodal_config, additional_config: dict) -> None:
        """Set the EPD construction-role flags from the runtime configs.

        ``mm_encoder_only`` is an upstream field on
        ``model_config.multimodal_config`` (``None`` for non-multimodal models);
        ``mm_language_model_only`` is a plugin field read from
        ``additional_config``. The two are mutually exclusive — a pool is either
        encoder-only (E) or language-only (PD), not both.
        """
        self.mm_encoder_only = bool(
            multimodal_config is not None and multimodal_config.mm_encoder_only
        )
        self.mm_language_model_only = bool(
            additional_config.get("mm_language_model_only")
        )
        if self.mm_encoder_only and self.mm_language_model_only:
            raise ValueError(
                "mm_encoder_only and mm_language_model_only are mutually "
                "exclusive: a pool is either encoder-only (E) or language-only "
                "(PD), not both."
            )

        # Resolve hold time now that EPD flags are known.
        # Monolithic needs no guard (prefill reads immediately after the encoder writes
        # on same device). EPD needs 100ms for the remote reader (DE/RDMA) to
        # pull data before blocks are freed.
        if self.encoder_cache_min_hold_time_ms is None:
            is_epd = self.mm_encoder_only or self.mm_language_model_only
            self.encoder_cache_min_hold_time_ms = 100.0 if is_epd else 0.0
