# SPDX-License-Identifier: Apache-2.0
"""Speculative-decoding primitives for the Neuron model runner V2.

Each verify step scores one fixed-stride row per decode request. Row ``r``
owns the ``K + 1`` consecutive token slots ``r * (K + 1) + j`` for
``j = 0 .. K``. Slot ``j = 0`` holds the carried last token of the request.
Slots ``j = 1 .. num_draft[r]`` hold draft tokens. The remaining slots are
padding: their KV writes go to the null slot, and they never emit a token.

The verify functions in this package are pure tensor functions with fixed
shapes. They contain no data-dependent Python control flow, so
``torch.compile`` can trace them inside one graph. With ``K = 0`` they
reproduce the non-speculative decode path bit for bit.

- :mod:`.rejection` accepts drafts greedily against the target tokens.
- :mod:`.state_commit` commits the emitted tokens to the device state.
- :mod:`.positions` derives verify-row positions and KV slots from the
  device computed-token counts.
- :mod:`.verify_adapter` is the target graph of a speculative step. It runs
  prefill unchanged and decode as one verify step.
- :mod:`.config` holds the V2 policy gate.

The draft model proposes the drafts in a second graph that runs after each
target graph and keeps the drafts on the device:

- :mod:`.draft_inputs` builds the draft-model inputs from the committed token
  history and stores the drafts per stable slot.
- :mod:`.drafter` reads the stored drafts in the verify graph.
- :mod:`.speculator` holds the draft-model plumbing that every method shares.
- :mod:`.hidden_state` holds the draft load and the draft graph of a draft
  model that reads target hidden states. EAGLE3 and MTP extend it.
- :mod:`.eagle` holds the EAGLE3 draft model.
- :mod:`.dflash` holds the DFlash draft model and its draft graph.
- :mod:`.mtp` loads a multi-token-prediction (MTP) draft model.

:func:`init_speculator` selects one by the speculative method.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig

    from .speculator import NeuronSpeculator


def init_speculator(vllm_config: VllmConfig, device: torch.device) -> NeuronSpeculator:
    """Return the speculator of the configured speculative method.

    The speculator module is imported only for the selected method.

    Args:
        vllm_config: Engine configuration with a ``speculative_config``.
        device: Device of the draft weights and graph.

    Returns:
        The speculator. Its draft model is not loaded yet.

    Raises:
        NotImplementedError: If the speculative method is not supported, or
            the MTP draft width is not a positive integer, or MTP is not
            validated with the target (a non-hybrid or Mixture-of-Experts
            model).
        ValueError: If the MTP draft architecture is not a registered MTP
            model.

    Example:
        >>> import torch
        >>> from types import SimpleNamespace
        >>> spec = SimpleNamespace(
        ...     method="eagle3", num_speculative_tokens=3, model="/draft",
        ...     draft_model_config=None,
        ... )
        >>> cfg = SimpleNamespace(speculative_config=spec, kv_transfer_config=None)
        >>> speculator = init_speculator(cfg, torch.device("cpu"))
        >>> type(speculator).__name__, speculator.num_spec_tokens
        ('NeuronEagle3Speculator', 3)
        >>> spec.method = "ngram"
        >>> init_speculator(cfg, torch.device("cpu"))
        Traceback (most recent call last):
        ...
        NotImplementedError: speculative method 'ngram' is not supported on the V2 runner
    """
    spec = vllm_config.speculative_config
    method = spec.method
    if method == "eagle3":
        from .eagle.speculator import NeuronEagle3Speculator

        return NeuronEagle3Speculator(
            vllm_config, device, num_spec_tokens=spec.num_speculative_tokens
        )
    if method == "dflash":
        from .dflash.speculator import NeuronDFlashSpeculator

        return NeuronDFlashSpeculator(
            vllm_config, device, num_spec_tokens=spec.num_speculative_tokens
        )
    if method == "mtp":
        from .mtp.speculator import NeuronMTPSpeculator

        return NeuronMTPSpeculator(
            vllm_config, device, num_spec_tokens=spec.num_speculative_tokens
        )
    raise NotImplementedError(
        f"speculative method {method!r} is not supported on the V2 runner"
    )
