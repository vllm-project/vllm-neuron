# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Load this contrib model's ``src/`` package, and the sibling test helpers,
by file location.

A contrib folder should keep working when it is copied into an application
(``contrib/README.md``, "Modeling code must be self-contained"). A test that
imports ``contrib.models.ernie4_5_moe.src`` works only while the repository
root is on ``sys.path``, and a plain ``import src`` collides with every other
contrib model. This helper loads the sibling ``src/`` directory from its own
file location instead, under the module name :data:`SRC_PACKAGE`, which is
unique to this model. Nothing here touches ``sys.path``.

Load the helper itself by file location too, under a name unique to this
model::

    def _load_local_src():
        name = "contrib_ernie4_5_moe_local_src"
        if name not in sys.modules:
            path = Path(__file__).resolve().parents[1] / "_local_src.py"
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules[name]

Then::

    _local_src = _load_local_src()
    factory_cls = _local_src.load().Ernie4_5_MoeForCausalLM  # src/__init__.py
    model_module = _local_src.load("model")                 # src/model.py
    utils = _local_src.load_helper("ernie_moe_utils")       # test/_ernie_moe_utils.py

Every loaded module stays in ``sys.modules``, so a forked child process (an
``MPExecutor`` worker or the vLLM engine core) resolves the same objects when
it unpickles a ``model_load`` callable, which pickle references by module
name.
"""

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

#: The module name of this file when a test loads it by file location.
LOCAL_SRC_NAME = "contrib_ernie4_5_moe_local_src"

#: Top-level module name of ``src/``. It is unique to this contrib model, so
#: several contrib models can load in one process.
SRC_PACKAGE = "contrib_ernie4_5_moe_src"

#: Prefix of the module names of the sibling test helpers.
HELPER_PREFIX = "contrib_ernie4_5_moe_test_"

#: The ``test/`` directory of this contrib model.
TEST_DIR = Path(__file__).resolve().parent

#: The ``src/`` directory of this contrib model.
SRC_DIR = TEST_DIR.parent / "src"


def _load_by_location(
    name: str, path: Path, package_dir: Path | None = None
) -> ModuleType:
    """Load one module from ``path`` under the module name ``name``, once."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name,
        path,
        submodule_search_locations=[str(package_dir)] if package_dir else None,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the contrib module at {path}")
    module = importlib.util.module_from_spec(spec)
    # Register the module before it runs, so that the relative imports inside
    # the ``src`` package resolve against it.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def load(submodule: str | None = None) -> ModuleType:
    """Import this model's ``src`` package, or one module inside it.

    Args:
        submodule: A module name inside ``src/``, for example ``"model"``.
            When ``None``, return the package (the exports of
            ``src/__init__.py``).

    Returns:
        The imported module.
    """
    _load_by_location(SRC_PACKAGE, SRC_DIR / "__init__.py", package_dir=SRC_DIR)
    if submodule is None:
        return sys.modules[SRC_PACKAGE]
    return importlib.import_module(f"{SRC_PACKAGE}.{submodule}")


def load_helper(name: str) -> ModuleType:
    """Import a sibling test helper of this file, by file location.

    ``name`` is the file stem without its leading underscore, so
    ``load_helper("ernie_moe_utils")`` loads ``test/_ernie_moe_utils.py``.

    Args:
        name: The helper name.

    Returns:
        The imported module.
    """
    return _load_by_location(f"{HELPER_PREFIX}{name}", TEST_DIR / f"_{name}.py")
