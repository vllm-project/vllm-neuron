# SPDX-License-Identifier: Apache-2.0
"""A tiny random Inkling-2-Mini checkpoint in the real checkpoint format (unquantized experts) for CPU-mode tests.

Real layer structure (24 layers, globals 5/11/17/23, loop core 6-18 x 3 passes, attention residual blocks of 6) at tiny
width. Writes <out>/ (config.json in the inkling2_loop multimodal-wrapper format, model.safetensors with model.llm.*
names) and returns the HF Inkling2LoopForCausalLM (fp32) used as the reference.
"""
import json, os, sys
import torch

TEXT = dict(hidden_size=256, num_hidden_layers=24, num_attention_heads=4, num_key_value_heads=2,
            swa_num_attention_heads=4, swa_num_key_value_heads=2, head_dim=128, swa_head_dim=128, d_rel=8,
            rel_extent=64, sliding_window_size=64, moe_intermediate_size=128, n_routed_experts=8,
            num_experts_per_tok=2, vocab_size=1024, unpadded_vocab_size=1000, loop_layer_index_start=6,
            loop_layer_index_end=18, loop_num_passes=3, loop_gate_rank=16, log_scaling_n_floor=32)


def hf_model(seed=0, scale=0.01):
    from transformers.models.inkling2_loop import configuration_inkling2_loop as C
    from transformers.models.inkling2_loop import modeling_inkling2_loop as M
    cfg = C.Inkling2LoopTextConfig()
    for k, v in TEXT.items():
        setattr(cfg, k, v)
    cfg.layer_types = ["hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(cfg.num_hidden_layers)]
    cfg._attn_implementation = "eager"
    cfg.eos_token_id = 999
    torch.manual_seed(seed)
    m = M.Inkling2LoopForCausalLM(cfg).eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "sconv" in name or "convolution" in name:
                # strong short convolutions, so a wrong conv window (the state handed between chunks and steps)
                # visibly changes the logits
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
            elif p.ndim == 1 or name.endswith(("norm.weight", ".scale")):
                p.copy_(1.0 + 0.05 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(scale * torch.randn(p.shape, generator=g))
        for name, b in m.named_buffers():
            if "e_score_correction_bias" in name:
                b.copy_(0.05 * torch.randn(b.shape, generator=g))
    return m


def real_text_config():
    """The checkpoint-style text_config keys the contrib's Inkling2Config.from_hf reads."""
    n = TEXT["num_hidden_layers"]
    return {"model_type": "inkling2_loop_text", "hidden_size": TEXT["hidden_size"], "num_hidden_layers": n,
            "vocab_size": TEXT["vocab_size"], "unpadded_vocab_size": TEXT["unpadded_vocab_size"],
            "num_attention_heads": TEXT["num_attention_heads"], "num_key_value_heads": TEXT["num_key_value_heads"],
            "head_dim": TEXT["head_dim"], "swa_head_dim": TEXT["head_dim"],
            "swa_num_attention_heads": TEXT["num_attention_heads"],
            "swa_num_key_value_heads": TEXT["num_key_value_heads"], "d_rel": TEXT["d_rel"],
            "rel_extent": TEXT["rel_extent"], "sliding_window_size": TEXT["sliding_window_size"],
            "log_scaling_n_floor": TEXT["log_scaling_n_floor"], "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
            "use_value_norm_no_gamma": True, "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0, "local_layer_ids": [i for i in range(n) if (i + 1) % 6],
            "sconv_kernel_size": 4, "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": True, "n_routed_experts": TEXT["n_routed_experts"],
            "num_experts_per_tok": TEXT["num_experts_per_tok"], "n_shared_experts": 0,
            "intermediate_size": TEXT["moe_intermediate_size"], "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,
            "route_scale": 8.0, "use_gate_bias": True, "model_max_length": 4096, "torch_dtype": "bfloat16",
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": TEXT["loop_gate_rank"],
                            "is_varloop": False}}


def make(out, scale=0.01):
    from safetensors.torch import load_file, save_file
    m = hf_model(scale=scale)
    os.makedirs(out + "/_hf", exist_ok=True)
    # the served checkpoint is bf16: round the reference's weights the same way, so the reference and the server
    # start from identical weights (a random model at this size is sensitive to weight rounding)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    m.save_pretrained(out + "/_hf", safe_serialization=True)
    sd = load_file(out + "/_hf/model.safetensors")
    sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in sd.items()}
    save_file(sd, out + "/model.safetensors", metadata={"format": "pt"})
    cfg = {"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
           "eos_token_id": 999, "dtype": "bfloat16", "text_config": real_text_config(), "vision_config": None,
           "mtp_config": None}
    json.dump(cfg, open(out + "/config.json", "w"), indent=1)
    return m


# tiny vision tower: real structure (ViT + class token + 2 x 2 merger / projector), tiny width
VISION = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, projection_hidden_dim=128,
              text_hidden_size=TEXT["hidden_size"])
# the image token: an id of the embedding table past the unpadded vocab (never sampled); the real one is 200054
IMAGE_TOKEN_ID = 1001
IMAGE_MARKER_ID = 1000  # stands in for <|content_image|> (200005): a plain text token in front of each image


def real_vision_config():
    """The checkpoint-style vision_config (as the real config.json writes it)."""
    return {"model_type": "inkling2_vision", "text_hidden_size": VISION["text_hidden_size"], "temporal_patch_size": 2,
            "native_patch_size": 20, "adapter_merge_size": 2, "projection_hidden_dim": VISION["projection_hidden_dim"],
            "projector_bias": False, "hidden_size": VISION["hidden_size"],
            "num_hidden_layers": VISION["num_hidden_layers"], "num_attention_heads": VISION["num_attention_heads"],
            "mlp_ratio": 4.0, "posemb_grid_size": 32, "layer_norm_eps": 1e-05}


def hf_mm_model(seed=0, scale=0.01, vision_scale=0.05):
    """HF ``Inkling2LoopForConditionalGeneration`` whose text part has exactly ``hf_model``'s weights."""
    from transformers.models.inkling2 import configuration_inkling2 as VC
    from transformers.models.inkling2_loop import configuration_inkling2_loop as C
    from transformers.models.inkling2_loop import modeling_inkling2_loop as M
    text = hf_model(seed=seed, scale=scale)
    v = VC.Inkling2VisionConfig(**VISION)
    cfg = C.Inkling2LoopConfig(text_config=text.config.to_dict(), vision_config=v.to_dict(),
                               image_token_id=IMAGE_TOKEN_ID)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    cfg.eos_token_id = 999
    torch.manual_seed(seed)
    m = M.Inkling2LoopForConditionalGeneration(cfg).eval()
    tsd = text.state_dict()
    with torch.no_grad():
        missing, unexpected = m.model.language_model.load_state_dict(
            {k[len("model."):]: v for k, v in tsd.items() if k.startswith("model.")}, strict=True)
        m.lm_head.weight.copy_(tsd["lm_head.weight"])
        g = torch.Generator().manual_seed(seed + 2)
        for n, p in m.model.vision_tower.named_parameters():
            if p.ndim > 1 or "embedding" in n:
                p.copy_(vision_scale * torch.randn(p.shape, generator=g))
            else:
                p.add_(vision_scale * torch.randn(p.shape, generator=g))
        # projector output at the scale of the normed text embeddings (rms ~1), so the image rows steer the logits
        m.model.vision_tower.merger.linear_2.weight.mul_(8.0)
    return m


def make_mm(out, scale=0.01):
    """The multimodal tiny checkpoint: text weights as ``make``, plus ``model.visual.*``; returns the fp32 HF
    ``Inkling2LoopForConditionalGeneration`` reference (bf16-rounded weights)."""
    from safetensors.torch import load_file, save_file
    m = hf_mm_model(scale=scale)
    os.makedirs(out + "/_hf", exist_ok=True)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    m.save_pretrained(out + "/_hf", safe_serialization=True)
    sd = load_file(out + "/_hf/model.safetensors")
    assert any(k.startswith("model.visual.backbone.") for k in sd) and any(k.startswith("model.llm.") for k in sd)
    sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in sd.items()}
    save_file(sd, out + "/model.safetensors", metadata={"format": "pt"})
    cfg = {"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
           "eos_token_id": 999, "dtype": "bfloat16", "image_token_id": IMAGE_TOKEN_ID,
           "text_config": real_text_config(), "vision_config": real_vision_config(), "mtp_config": None}
    json.dump(cfg, open(out + "/config.json", "w"), indent=1)
    return m


if __name__ == "__main__":
    make(sys.argv[1])
    print("ok")
