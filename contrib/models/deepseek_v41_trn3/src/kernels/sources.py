# SPDX-License-Identifier: Apache-2.0
"""One file on disk for kernel modules that several packages carry identical copies of.

Every optimized kernel package and every fused launch has its own copy of the helper modules it
uses (`mk_common`, `b1attn`, `moe_tp`, ...), and that is load-bearing: a launch's members keep
trace-time state in module globals, and identical copies import their own package's siblings.
Many copies are byte-identical, though, so only one of them is kept: `sources.json` maps
`package -> {module: file}` for each deleted copy, and `SourceFinder` loads that file *as the
package's own module* -- the package's module name, its relative imports, a module object and
globals of its own. Python, NKI and the model see exactly the modules the deleted copies gave.
A package's own file, when present, always wins; to change one package's copy, put the file back
in that package (and run this module, which drops the entry). An edit to a shared file changes
every package that lists it, as an edit to every copy would have.

`files(directory)` lists a directory's modules as if every copy were on disk, so the kernel hashes
(`mk_model.kernel_version`, `mk_kernels._tree_hash`) are the same as with the copies.

    python sources.py        rebuild sources.json: drop the duplicates of every file (keeping the
                             shallowest copy), and the entries whose own file is back
"""

import hashlib
import importlib.abc
import importlib.util
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(ROOT, "sources.json")
_SKIP = {"sources.py"}


def _load() -> dict:
    try:
        with open(MANIFEST) as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {}


_MAP = _load()


def _pkg_dir(pkg: str) -> str:
    return os.path.join(ROOT, *pkg.split(".")) if pkg else ROOT


class SourceFinder(importlib.abc.MetaPathFinder):
    """Loads a module or package listed in `sources.json` from its one file on disk."""

    def __init__(self, prefix: str):
        self.prefix = prefix + "."

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(self.prefix):
            return None
        rel = fullname[len(self.prefix):]
        parent, _, name = rel.rpartition(".")
        init = _MAP.get(rel, {}).get("__init__")
        if init and not os.path.exists(os.path.join(_pkg_dir(rel), "__init__.py")):
            return importlib.util.spec_from_file_location(
                fullname, os.path.join(ROOT, init), submodule_search_locations=[_pkg_dir(rel)])
        src = _MAP.get(parent, {}).get(name)
        if src and not os.path.exists(os.path.join(_pkg_dir(parent), name + ".py")):
            return importlib.util.spec_from_file_location(fullname, os.path.join(ROOT, src))
        return None


def install(prefix: str) -> None:
    """Put the finder for the kernels package `prefix` first on `sys.meta_path` (once)."""
    if not any(isinstance(f, SourceFinder) and f.prefix == prefix + "." for f in sys.meta_path):
        sys.meta_path.insert(0, SourceFinder(prefix))


def files(directory: str, recursive: bool = False) -> list:
    """`[(path, file)]`: the `.py` modules of `directory` (and below, `recursive`) sorted by path,
    each listed copy at the path it had in its package, with the file that holds its source."""
    base = os.path.realpath(directory)
    out = {}
    for d, ds, fs in os.walk(directory):
        ds[:] = sorted(x for x in ds if x != "__pycache__") if recursive else []
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                out[p] = p
    for pkg, entries in _MAP.items():
        for name, src in entries.items():
            logical = os.path.join(_pkg_dir(pkg), "__init__.py" if name == "__init__" else name + ".py")
            rel = os.path.relpath(os.path.realpath(os.path.dirname(logical)), base)
            if rel.startswith("..") or (not recursive and rel != "."):
                continue
            p = os.path.normpath(os.path.join(directory, rel, os.path.basename(logical)))
            out.setdefault(p, os.path.join(ROOT, src))
    return sorted(out.items())


def main() -> None:
    """Rebuild `sources.json` (see the module docstring)."""
    groups = {}
    for logical, src in files(ROOT, recursive=True):
        if os.path.basename(logical) in _SKIP:
            continue
        with open(src, "rb") as fh:
            key = (os.path.basename(logical), hashlib.sha256(fh.read()).hexdigest())
        groups.setdefault(key, []).append((logical, src))
    entries, removed = {}, 0
    for copies in groups.values():
        on_disk = [p for p, s in copies if p == s]
        keep = min(on_disk, key=lambda p: (os.path.relpath(p, ROOT).count(os.sep), p))
        for logical, src in copies:
            rel = os.path.relpath(logical, ROOT)
            if logical == keep or os.sep not in rel:
                continue   # (the kernels package's own top-level files stay)
            parts = rel[:-3].split(os.sep)
            entries.setdefault(".".join(parts[:-1]), {})[parts[-1]] = os.path.relpath(keep, ROOT)
            if logical == src:
                os.remove(logical)
                removed += 1
    for d, _, _ in sorted(os.walk(ROOT), reverse=True):
        if d != ROOT and not [f for f in os.listdir(d) if f != "__pycache__"]:
            shutil.rmtree(d)
    with open(MANIFEST, "w") as fh:
        json.dump({k: dict(sorted(v.items())) for k, v in sorted(entries.items())}, fh, indent=1)
        fh.write("\n")
    print(f"sources.json: {sum(map(len, entries.values()))} copies of {len(entries)} packages "
          f"served from a shared file; {removed} files removed")


if __name__ == "__main__":
    main()
