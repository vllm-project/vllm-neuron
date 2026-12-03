# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Load this contrib model's own code and test helpers by file location.

Every contrib model has a ``src`` folder on no import path, so this module
loads ``contrib/models/nvlm_d/src/`` and the test helpers next to this file by
location, once, under names prefixed per model. Two contrib models collected
in one pytest session therefore cannot resolve each other's code. Each test
module loads this file by location too (``_load_local_src()``), for the same
reason.

The loaded modules land in ``sys.modules``, so the ``MPExecutor`` workers (forks
of the test process) resolve the same classes when they unpickle a
``model_load`` callable.

Example::

    Factory = _local_src.load().NVLMDForConditionalGeneration
    model_module = _local_src.load("model")
    reference = _local_src.helper("nvlm_d_reference")
"""

import importlib
import importlib.util
import pathlib
import sys

_TEST_DIR = pathlib.Path(__file__).resolve().parent

#: The ``src`` package of this contrib model, and the name it is loaded under.
SRC_DIR = _TEST_DIR.parent / "src"
SRC_PACKAGE = "contrib_nvlm_d_src"

#: Prefix for the shared test helpers that sit next to this file.
HELPER_PREFIX = "contrib_nvlm_d_"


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

    ``load()`` gives the package (so ``load().NVLMDForConditionalGeneration`` is the
    factory); ``load("model")`` gives ``src/model.py``.
    """
    _load_by_location(SRC_PACKAGE, SRC_DIR / "__init__.py", is_package=True)
    if submodule is None:
        return sys.modules[SRC_PACKAGE]
    return importlib.import_module(f"{SRC_PACKAGE}.{submodule}")


def helper(name: str):
    """Return a shared test helper from this ``test/`` directory.

    ``helper("nvlm_d_reference")`` loads ``test/nvlm_d_reference.py``.
    """
    return _load_by_location(HELPER_PREFIX + name, _TEST_DIR / f"{name}.py")
