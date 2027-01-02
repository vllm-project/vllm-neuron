# SPDX-License-Identifier: Apache-2.0
"""Make ``src/`` importable as ``indic_speak_neuron`` when it is not installed."""

import importlib.util
import pathlib
import sys

NAME = "indic_speak_neuron"

if importlib.util.find_spec(NAME) is None:
    src = pathlib.Path(__file__).resolve().parents[1] / "src"
    spec = importlib.util.spec_from_file_location(
        NAME, src / "__init__.py", submodule_search_locations=[str(src)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = module
    spec.loader.exec_module(module)
