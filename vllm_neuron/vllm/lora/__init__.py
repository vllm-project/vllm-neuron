# SPDX-License-Identifier: Apache-2.0
"""Multi-LoRA serving for Neuron.

The LoRA weights of all adapter slots are model parameters, and the kernels
select the slot of each token from ``adapter_ids``. The graph shape does not
depend on which adapters are loaded, so a new adapter does not need a
recompile.
"""

from vllm_neuron.vllm.lora.checkpoint import load_adapter_to_slot
from vllm_neuron.vllm.lora.manager import NeuronLoRAManager
from vllm_neuron.vllm.lora.model import apply_lora_to_model

__all__ = [
    "NeuronLoRAManager",
    "apply_lora_to_model",
    "load_adapter_to_slot",
]
