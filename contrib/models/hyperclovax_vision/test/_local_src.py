# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Load this contrib model's own code and test helpers by file location.

A contrib model is not part of the ``vllm_neuron`` package, so the tests cannot
import ``vllm_neuron.model.hyperclovax_vision``. The implementation sits in
``contrib/models/hyperclovax_vision/src/``, which is not importable by name either:
every contrib model has a folder called ``src``, and this one is on no import
path. An absolute path such as ``contrib.models.hyperclovax_vision.src`` resolves only
while the repository root is on ``sys.path``, which stops being true once the
folder is copied into an application.

This module loads ``src/`` from its path, once, under a name that no other
contrib model can take. The shared helpers next to this file are loaded the
same way, under names prefixed per model, so collecting two contrib models in
one pytest session cannot resolve one model's tests against the other model's
code.

Each test module loads *this* file by file location too (a small
``_load_local_src()``), rather than importing the bare name ``_local_src``,
for the same reason: a plain import would bind the first ``_local_src`` that
any contrib model put in ``sys.modules``.

The loaded modules stay in ``sys.modules``, so the ``MPExecutor`` workers
(forks of the test process) resolve the same classes when they unpickle a
``model_load`` callable.

Example::

    Factory = _local_src.load().HCXVisionForCausalLM
    model_module = _local_src.load("model")
    reference = _local_src.helper("hcx_reference")
"""

import importlib
import importlib.util
import pathlib
import sys

_TEST_DIR = pathlib.Path(__file__).resolve().parent

#: The ``src`` directory of this contrib model, and the name it is loaded under.
#: Build module paths from these names (for example ``f"{SRC_PACKAGE}.model"``)
#: instead of writing them out.
SRC_DIR = _TEST_DIR.parent / "src"
SRC_PACKAGE = "contrib_hyperclovax_vision_src"

#: Prefix of the shared test helpers that sit next to this file.
HELPER_PREFIX = "contrib_hyperclovax_vision_"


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
        spec.loader.exec_module(module)
    return sys.modules[module_name]


def load(submodule: str | None = None):
    """Return this contrib model's ``src`` package, or one of its submodules.

    ``load()`` gives the package (``load().HCXVisionForCausalLM``
    is the factory); ``load("model")`` gives ``src/model.py``.
    """
    _load_by_location(SRC_PACKAGE, SRC_DIR / "__init__.py", is_package=True)
    if submodule is None:
        return sys.modules[SRC_PACKAGE]
    return importlib.import_module(f"{SRC_PACKAGE}.{submodule}")


def helper(name: str):
    """Return a shared test helper from this ``test/`` directory.

    ``helper("hcx_reference")`` loads ``test/hcx_reference.py``.
    """
    return _load_by_location(HELPER_PREFIX + name, _TEST_DIR / f"{name}.py")
