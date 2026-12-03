# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Load this contrib model's own code and test helpers by file location.

A contrib model is not part of the ``vllm_neuron`` package, so the tests cannot
import a ``vllm_neuron.model.cohere_compass``. The implementation sits in
``contrib/models/cohere_compass/src/``, which is not importable by name
either: every contrib model has a folder called ``src``, and this one is on no
import path. An absolute ``contrib.models.cohere_compass.src`` import would
work only while the repository root is on ``sys.path``, and it breaks when the
folder is copied into an application.

This module loads ``src/`` from its path, once, under a name that no other
contrib model can take. The shared helpers next to this file load the same
way, under names prefixed for this model. Each test module loads *this* file by
file location too, rather than with a plain ``import _local_src``: a plain
import binds the first ``_local_src`` that any contrib model put in
``sys.modules``.

The loaded modules stay in ``sys.modules``, so the ``MPExecutor`` workers (forks
of the test process) resolve the same classes when they unpickle a
``model_load`` callable.

Example::

    Factory = _local_src.load().CohereCompassForConditionalGeneration
    model = _local_src.load("model")
    utils = _local_src.helper("cohere_compass_test_utils")
"""

import importlib
import importlib.util
import pathlib
import sys

_TEST_DIR = pathlib.Path(__file__).resolve().parent

#: The ``src`` package of this contrib model, and the name it is loaded under.
SRC_DIR = _TEST_DIR.parent / "src"
SRC_PACKAGE = "contrib_cohere_compass_src"

#: Prefix for the shared test helpers that sit next to this file.
HELPER_PREFIX = "contrib_cohere_compass_"


def _load_by_location(module_name: str, path: pathlib.Path, is_package: bool = False):
    """Load ``path`` as ``module_name``, once, and return it."""
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            module_name,
            path,
            submodule_search_locations=[str(path.parent)] if is_package else None,
        )
        module = importlib.util.module_from_spec(spec)
        # Register before exec_module, so that the relative imports inside the
        # package resolve.
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[module_name]
            raise
    return sys.modules[module_name]


def load(submodule: str | None = None):
    """Return this contrib model's ``src`` package, or one of its modules.

    ``load()`` gives the package (``load().CohereCompassForConditionalGeneration``
    is the factory). ``load("model")`` gives ``src/model.py``.
    """
    _load_by_location(SRC_PACKAGE, SRC_DIR / "__init__.py", is_package=True)
    if submodule is None:
        return sys.modules[SRC_PACKAGE]
    return importlib.import_module(f"{SRC_PACKAGE}.{submodule}")


def helper(name: str):
    """Return a shared test helper from this ``test/`` directory.

    ``helper("cohere_compass_test_utils")`` loads ``test/cohere_compass_test_utils.py``.
    """
    return _load_by_location(HELPER_PREFIX + name, _TEST_DIR / f"{name}.py")
