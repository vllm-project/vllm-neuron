# SPDX-License-Identifier: Apache-2.0
"""Decoder-with-audio-prefix multimodal processor for IndicCanary on vLLM Neuron.

The checkpoint is an encoder-decoder model. vLLM Neuron serves it as a decoder
with an audio prefix: this processor computes the mel features on the host and
inserts ``N`` placeholders at the start of the decoder prompt, one for each
valid encoder row of the clip (``N = ceil-ish(T_mel / 8)``, the three stride-2
stages of the subsampling). The decoder reads the encoder rows from these
positions. See ``model.py`` for the KV-cache layout.

The processor gives the mel at its true length. The model pads it to an
encoder bucket (it pads the mel, never the audio; the encoder masks the padded
frames).

The processor needs no tokenizer: the prompts are token IDs, and the
placeholders are token IDs too. So the engine can run with
``skip_tokenizer_init=True``.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from transformers import BatchFeature
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptIndexTargets,
    PromptInsertion,
    PromptUpdate,
)

from .encoder import encoder_rows_for_mel_len
from .feature_extractor import (
    HOP_LENGTH,
    SAMPLE_RATE,
    IndicCanaryFeatureExtractor,
)

# The token id of each audio placeholder (``<pad>``). The decoder does not read
# the embedding of a placeholder row.
AUDIO_PLACEHOLDER_TOKEN_ID = 2


@functools.lru_cache(maxsize=4)
def _feature_extractor(model_dir: str) -> IndicCanaryFeatureExtractor:
    return IndicCanaryFeatureExtractor.from_pretrained(model_dir)


def compute_features(model_dir: str, audio: np.ndarray) -> tuple[torch.Tensor, int]:
    """Give the ``[128, mel_len]`` fp32 mel of one 16 kHz clip and ``mel_len``."""
    wav = torch.as_tensor(np.asarray(audio, dtype=np.float32)).view(1, -1)
    feats, lens = _feature_extractor(model_dir)(wav, torch.tensor([wav.shape[1]]))
    mel_len = int(lens[0])
    return feats[0, :, :mel_len].contiguous(), mel_len


class IndicCanaryProcessingInfo(BaseProcessingInfo):
    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(
            target_sr=SAMPLE_RATE,
            target_channels=1,
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": 1}

    def get_max_encoder_rows(self) -> int:
        return int(getattr(self.get_hf_config(), "max_encoder_rows", 384))

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int] | None = None
    ) -> Mapping[str, int]:
        return {"audio": self.get_max_encoder_rows()}


class IndicCanaryDummyInputsBuilder(BaseDummyInputsBuilder[IndicCanaryProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return ""

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions | None = None,
    ):
        # The longest clip that still fits max_encoder_rows.
        rows = self.info.get_max_encoder_rows()
        length = (8 * rows - 1) * HOP_LENGTH
        return {
            "audio": self._get_dummy_audios(
                length=length,
                num_audios=mm_counts.get("audio", 0),
                overrides=(mm_options or {}).get("audio"),
            )
        }


class IndicCanaryMultiModalProcessor(
    BaseMultiModalProcessor[IndicCanaryProcessingInfo]
):
    """Compute the mel natively and insert the audio placeholders."""

    requires_tokenizer = False

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        model_dir = self.info.ctx.model_config.model
        audios = hf_data.get("audio") or []
        if not isinstance(audios, (list, tuple)):
            audios = [audios]
        max_rows = self.info.get_max_encoder_rows()
        feats, lens = [], []
        for audio in audios:
            mel, mel_len = compute_features(model_dir, audio)
            rows = encoder_rows_for_mel_len(mel_len)
            if rows > max_rows:
                raise ValueError(
                    f"The clip gives {rows} encoder rows, above max_encoder_rows "
                    f"({max_rows}). Split the audio or raise max_encoder_rows."
                )
            feats.append(mel)
            lens.append(mel_len)
        if len(feats) == 1:
            features = feats[0].unsqueeze(0)
        else:
            features = feats
        return BatchFeature(
            {
                "input_features": features,
                "feature_lens": torch.tensor(lens, dtype=torch.int32),
            }
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {
            "input_features": MultiModalFieldConfig.batched("audio"),
            "feature_lens": MultiModalFieldConfig.batched("audio"),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        out_mm_data = out_mm_kwargs.get_data()
        feature_lens = out_mm_data.get("feature_lens")

        def insertion(item_idx: int) -> list[int]:
            if feature_lens is None:
                raise ValueError("The processed audio item has no feature_lens.")
            mel_len = int(feature_lens[item_idx])
            return [AUDIO_PLACEHOLDER_TOKEN_ID] * encoder_rows_for_mel_len(mel_len)

        return [
            PromptInsertion(
                modality="audio",
                target=PromptIndexTargets.start(),
                insertion=insertion,
            )
        ]
