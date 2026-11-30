# SPDX-License-Identifier: Apache-2.0
"""Skip the vLLM encoder output width probe on Neuron.

``EngineCore.__init__`` encodes one dummy item per modality on every EC producer and reads the
width from the tensor ``embed_multimodal`` returns. Neuron encoders write into the on-device
encoder cache and return nothing, so the probe fails and the engine never starts.
``NeuronNixlECConnector`` sizes its transfers without the measured widths.
"""


def apply_ec_output_width_patch() -> None:
    """Replace ``vllm.v1.engine.core.measure_encoder_output_widths`` with a no-op.

    ``EngineCore.__init__`` looks the name up as a module global at call time, so replacing
    it on the module is enough. Idempotent.
    """
    from vllm.v1.engine import core

    if getattr(core.measure_encoder_output_widths, "_neuron_ec_width_patch", False):
        return

    def measure_encoder_output_widths(vllm_config, collective_rpc):
        return None

    measure_encoder_output_widths._neuron_ec_width_patch = True  # type: ignore[attr-defined]
    core.measure_encoder_output_widths = measure_encoder_output_widths
