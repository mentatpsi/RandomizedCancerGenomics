"""Expose the computation section of preprint/build_compbio.py as a namespace.

build_compbio.py stays the single source of truth for every MSK-IMPACT number in the
manuscript. Rather than re-deriving those quantities here (which would create exactly the
second source of truth that v6 removed), this module executes the script's data/statistics
prefix -- everything above the figure-rendering banner -- and hands back the resulting globals.

    from msk_core import load
    g = load()
    g["N_P"], g["L"], g["sub_tab"]
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.normpath(os.path.join(HERE, "..", "preprint", "build_compbio.py"))
MARKER = "# 2. Figures and equation images"


def load(path: str = BUILD) -> dict:
    """Execute the computation prefix of the build script and return its globals."""
    src = open(path).read()
    if MARKER not in src:
        raise RuntimeError(
            f"marker {MARKER!r} not found in {path}; the build script's section layout changed "
            "and this loader must be updated rather than silently computing something else"
        )
    prefix = src[: src.index(MARKER)]
    # The script imports 'orthogonal' as a sibling module and resolves data paths from __file__.
    import sys
    pdir = os.path.dirname(path)
    if pdir not in sys.path:
        sys.path.insert(0, pdir)
    g = {"__file__": path, "__name__": "msk_core_exec", "__builtins__": __builtins__}
    exec(compile(prefix, path, "exec"), g)
    return g


if __name__ == "__main__":
    ns = load()
    print(f"loaded {len([k for k in ns if not k.startswith('_')])} names; "
          f"N_S={ns['N_S']} N_P={ns['N_P']} NF1-LoF={len(ns['L'])}")
