# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Load this contrib model's ``src/`` package by file location.

A contrib folder should keep working when it is copied into an application
(``contrib/README.md``, "Modeling code must be self-contained"). A test that
imports ``contrib.models.qwen2_moe.src`` works only while the repository root is
on ``sys.path``, and a plain ``import src`` collides with every other contrib
model. This helper loads the sibling ``src/`` directory from its own file
location instead, under the module name :data:`SRC_PACKAGE`, which is unique to
this model.

Load the helper itself by file location too, under a name unique to this
model::

    def _load_local_src():
        name = "contrib_qwen2_moe_local_src"
        if name not in sys.modules:
            path = Path(__file__).resolve().parents[1] / "_local_src.py"
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules[name]

Then::

    _local_src = _load_local_src()
    Qwen2MoeForCausalLM = _local_src.load().Qwen2MoeForCausalLM  # src/__init__.py
    model_module = _local_src.load("model")                # src/model.py

The package stays in ``sys.modules``, so a forked child process (an
``MPExecutor`` worker or the vLLM engine core) resolves the same classes.
"""

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

#: Top-level module name of ``src/``. It is unique to this contrib model, so
#: several contrib models can load in one process. ``mock.patch`` targets and
#: ``__module__`` checks in the tests are built from it.
SRC_PACKAGE = "contrib_qwen2_moe_src"

#: The ``src/`` directory of this contrib model.
SRC_DIR = Path(__file__).resolve().parent.parent / "src"


def load(submodule: str | None = None) -> ModuleType:
    """Import this model's ``src`` package, or one module inside it.

    Args:
        submodule: A module name inside ``src/``, for example ``"model"``.
            When ``None``, return the package (the exports of
            ``src/__init__.py``).

    Returns:
        The imported module.
    """
    if SRC_PACKAGE not in sys.modules:
        init_path = SRC_DIR / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            SRC_PACKAGE,
            init_path,
            submodule_search_locations=[str(SRC_DIR)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load the contrib src package at {init_path}")
        module = importlib.util.module_from_spec(spec)
        # Register the package before it runs, so that the relative imports
        # inside ``src/`` resolve against it.
        sys.modules[SRC_PACKAGE] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[SRC_PACKAGE]
            raise

    if submodule is None:
        return sys.modules[SRC_PACKAGE]
    return importlib.import_module(f"{SRC_PACKAGE}.{submodule}")
