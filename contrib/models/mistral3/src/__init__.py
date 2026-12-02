# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Mistral-Small-3.1 (``Mistral3ForConditionalGeneration``) text model for vLLM on Neuron.

Package ``mistral3_neuron`` when installed. Kept import-free: vLLM imports
``mistral3_neuron.plugin`` in every process at startup, and that should not
pull in torch or the modeling code. Import ``mistral3_neuron.factory`` or
``mistral3_neuron.config`` directly.
"""
