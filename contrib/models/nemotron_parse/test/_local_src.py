# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Load this contrib model's ``src/`` package and test helpers by file location.

A contrib model is not part of the ``vllm_neuron`` package, so there is no
``vllm_neuron.model.nemotron_parse`` to import, and a plain ``import src`` would
collide with every other contrib model. An absolute namespace path
(``contrib.models.nemotron_parse.src...``) resolves only while the repository
root is on ``sys.path``, which stops being true as soon as this folder is copied
into an application. So load the sibling ``src/`` folder once, by file location,
under a module name that is unique to this model.

The package stays in ``sys.modules``, so a forked worker resolves the same
classes.

A test module loads this helper itself, by file location under its own unique
name, so that collecting two contrib models in one pytest run cannot resolve
one model's tests against the other model's ``src/``::

    import importlib.util
    import sys
    from pathlib import Path

    def _load_local_src():
        name = "contrib_nemotron_parse_local_src"
        if name not in sys.modules:
            path = Path(__file__).resolve().parents[1] / "_local_src.py"
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules[name]
"""

import importlib
import importlib.util
import sys
from pathlib import Path

_TEST_DIR = Path(__file__).resolve().parent

#: The ``src/`` directory of this contrib model, and the name it is loaded under.
SRC_DIR = _TEST_DIR.parent / "src"
SRC_PACKAGE = "contrib_nemotron_parse_src"

#: Prefix for the shared test helpers that sit next to this file.
HELPER_PREFIX = "contrib_nemotron_parse_"


def _load_by_location(module_name: str, path: Path, is_package: bool = False):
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
    """Return the ``src`` package, or one of its submodules.

    Args:
        submodule: A module of the package, for example ``"model"``. ``None``
            returns the package itself.

    Example::

        >>> factory = load().NemotronParseForConditionalGeneration  # doctest: +SKIP
        >>> config = load("config")                                # doctest: +SKIP
    """
    _load_by_location(SRC_PACKAGE, SRC_DIR / "__init__.py", is_package=True)
    if submodule is None:
        return sys.modules[SRC_PACKAGE]
    return importlib.import_module(f"{SRC_PACKAGE}.{submodule}")


def helper(name: str):
    """Return a shared test helper from this ``test/`` directory.

    ``helper("nemotron_parse_reference")`` loads
    ``test/nemotron_parse_reference.py``.
    """
    return _load_by_location(HELPER_PREFIX + name, _TEST_DIR / f"{name}.py")
