# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Load this contrib model's own code and test helpers by file location.

The implementation in ``contrib/models/phi4_siglip/src/`` is on no import path,
and every contrib model has a folder called ``src``. This module loads it from
its path, once, under a per-model name, and loads the shared helpers next to
this file under per-model names too, so collecting two contrib models in one
pytest session cannot resolve one model's tests against the other's code. Each
test module loads *this* file by file location (``_load_local_src()``) for the
same reason.

The loaded modules land in ``sys.modules``, so the ``MPExecutor`` workers (which
are forks of the test process) resolve the same classes when they unpickle a
``model_load`` callable.

Example::

    Phi4ForCausalLMV = _local_src.load().Phi4ForCausalLMV
    model_module = _local_src.load("model")
    reference = _local_src.helper("phi4_siglip_test_utils")
"""

import importlib
import importlib.util
import pathlib
import sys

_TEST_DIR = pathlib.Path(__file__).resolve().parent

#: The ``src`` package of this contrib model, and the name it is loaded under.
SRC_DIR = _TEST_DIR.parent / "src"
SRC_PACKAGE = "contrib_phi4_siglip_src"

#: Prefix for the shared test helpers that sit next to this file.
HELPER_PREFIX = "contrib_phi4_siglip_"


def _load_by_location(module_name: str, path: pathlib.Path, is_package: bool = False):
    """Load ``path`` as ``module_name``, once, and return it."""
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            module_name,
            path,
            submodule_search_locations=[str(path.parent)] if is_package else None,
        )
        module = importlib.util.module_from_spec(spec)
        # Register before exec_module, so the relative imports inside the
        # package resolve.
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[module_name]


def load(submodule: str | None = None):
    """Return this contrib model's ``src`` package, or one of its submodules.

    ``load()`` gives the package (so ``load().Phi4ForCausalLMV`` is the
    factory); ``load("model")`` gives ``src/model.py``.
    """
    _load_by_location(SRC_PACKAGE, SRC_DIR / "__init__.py", is_package=True)
    if submodule is None:
        return sys.modules[SRC_PACKAGE]
    return importlib.import_module(f"{SRC_PACKAGE}.{submodule}")


def helper(name: str):
    """Return a shared test helper from this ``test/`` directory.

    ``helper("phi4_siglip_test_utils")`` loads ``test/phi4_siglip_test_utils.py``.
    """
    return _load_by_location(HELPER_PREFIX + name, _TEST_DIR / f"{name}.py")
