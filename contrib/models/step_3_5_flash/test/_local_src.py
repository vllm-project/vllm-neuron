# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Import this model folder's own code by file location.

A contrib model has to stay simple to copy into an application
(``contrib/README.md``, "Modeling code must be self-contained"). A test that
says ``from contrib.models.step_3_5_flash.src... import ...`` only imports
while the repository root is on ``sys.path``, so it breaks when the folder is
copied out of the repository.

This module loads ``src/`` from its own location on disk, under the module
name ``contrib_step_3_5_flash_src``, and the shared test helpers of
``test/helpers/`` under ``contrib_step_3_5_flash_test``. Both names are unique
to this model, so two contrib folders in one process never collide.

Load this helper by file location too, never with a plain ``import``: a plain
``import _local_src`` caches the first ``_local_src`` of the process, so a
pytest run that collects two contrib models would resolve the tests of the
second model against the ``src/`` of the first. Each test module of this
folder does this::

    _LOADER = importlib.util.spec_from_file_location(
        "contrib_step_3_5_flash_local_src",
        Path(__file__).resolve().parents[1] / "_local_src.py",
    )
    _local_src = importlib.util.module_from_spec(_LOADER)
    _LOADER.loader.exec_module(_local_src)

    tiny = _local_src.load_helper("tiny")
    Step3p5Config = _local_src.load("config").Step3p5Config

Executing this file more than once is harmless. The loaded packages stay
cached in ``sys.modules``, so every test module of this folder shares one copy
of the code under test. That one copy is also what lets ``MPExecutor`` ship a
``functools.partial`` of a helper to its workers: pickle stores the helper by
module name, and the workers are forked, so they already hold these module
names when they unpickle.
"""

import importlib
import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

#: The model folder (``contrib/models/step_3_5_flash``), found from this file.
MODEL_DIR = Path(__file__).resolve().parents[1]

#: The modeling code of this model.
SRC_DIR = MODEL_DIR / "src"

#: The module name of ``src/``. Unique to this model.
SRC_PACKAGE = "contrib_step_3_5_flash_src"

#: The module name of the shared test helpers in ``test/helpers/``.
TEST_PACKAGE = "contrib_step_3_5_flash_test"


def _load_src_package() -> ModuleType:
    """Load ``src/__init__.py`` as the package ``SRC_PACKAGE``."""
    package = sys.modules.get(SRC_PACKAGE)
    if package is not None:
        return package
    spec = importlib.util.spec_from_file_location(
        SRC_PACKAGE,
        SRC_DIR / "__init__.py",
        submodule_search_locations=[str(SRC_DIR)],
    )
    package = importlib.util.module_from_spec(spec)
    # Register before executing: ``src/__init__.py`` imports its own submodules.
    sys.modules[SRC_PACKAGE] = package
    try:
        spec.loader.exec_module(package)
    except BaseException:
        del sys.modules[SRC_PACKAGE]
        raise
    return package


def _test_package() -> ModuleType:
    """Register ``TEST_PACKAGE`` for the helper modules in ``test/helpers/``.

    ``test/helpers/`` holds no ``__init__.py``, so the package comes from a
    spec whose search path is that directory. Do not add an ``__init__.py``
    under this ``test/`` tree: the repository ships its own top-level ``test``
    package and puts the repository root on ``sys.path``, so a packaged test
    tree here would collide with it under the default pytest import mode.
    """
    package = sys.modules.get(TEST_PACKAGE)
    if package is not None:
        return package
    spec = importlib.machinery.ModuleSpec(TEST_PACKAGE, None, is_package=True)
    spec.submodule_search_locations = [str(MODEL_DIR / "test" / "helpers")]
    package = importlib.util.module_from_spec(spec)
    sys.modules[TEST_PACKAGE] = package
    return package


def load(submodule: str | None = None) -> ModuleType:
    """Import this folder's ``src/``, or one module of it.

    Args:
        submodule: A module of ``src/``, for example ``"model"``. ``None``
            returns the ``src`` package itself, which exports the factory and
            the config class.

    Returns:
        ModuleType: The imported module, cached in ``sys.modules`` under
            ``SRC_PACKAGE``.
    """
    package = _load_src_package()
    if submodule is None:
        return package
    return importlib.import_module(f"{SRC_PACKAGE}.{submodule}")


def load_helper(name: str) -> ModuleType:
    """Import one shared test helper of ``test/helpers/``.

    Args:
        name: The helper module, ``"reference"`` or ``"tiny"``.

    Returns:
        ModuleType: The imported module, cached in ``sys.modules`` under
            ``TEST_PACKAGE``.
    """
    _test_package()
    return importlib.import_module(f"{TEST_PACKAGE}.{name}")
