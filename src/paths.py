"""Cross-repository path resolution shared by the whole Talos backend.

The two engines — Digital_Humanities and yt-media-pipeline — are **vendored**
into ``engines/`` inside this repository (the runtime closure only, copied from
the engine checkouts; provenance and local patches are recorded in
``docs/VENDORED.md``). They are still imported through ``sys.path`` so their
internal absolute imports (``from src.*`` / ``from core.*``) resolve to
themselves.

This repository is the data owner. ``TALOS_PROJECT_ROOT`` is exported before
binding so the vendored Digital_Humanities config anchors its ``data/``,
``output/`` and ``.env`` to *this* root rather than to the vendored tree.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # DH_agentic_workflows
ENGINES_ROOT = PROJECT_ROOT / "engines"
DH_SRC = ENGINES_ROOT / "Digital_Humanities"
YT_SRC = ENGINES_ROOT / "yt-media-pipeline"


def bind_engine_paths() -> None:
    """Bind the vendored engine roots into ``sys.path``.

    Both roots go to ``sys.path[0]``, ahead of this repository's root, so the
    engines' absolute ``from src.*`` and ``from core.*`` imports always
    resolve to themselves. That is not a preference but a requirement: the
    name ``src`` on ``sys.path`` belongs to Digital_Humanities, which is why
    this repository's own package in ``src/`` is loaded as
    ``talos_src`` instead.

    Idempotent, and the single definition of the binding — ``app.py`` calls
    this rather than repeating it, and ``tests/conftest.py`` and the
    ``scripts/`` entry points mirror it for the runs that never import
    ``app``.

    Ordering matters and is preserved deliberately: the engine roots are
    *prepended* (so they win over this repository), the project root is
    *appended* (so ``import app`` works for the test suite without ever
    shadowing an engine module).

    ``TALOS_PROJECT_ROOT`` is set with ``setdefault``, so an explicit value
    from the environment always wins.
    """
    os.environ.setdefault("TALOS_PROJECT_ROOT", str(PROJECT_ROOT))
    for _p in (DH_SRC, YT_SRC):
        _s = str(_p)
        if _s not in sys.path:
            sys.path.insert(0, _s)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
