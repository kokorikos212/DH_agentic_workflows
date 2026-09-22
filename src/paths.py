"""Cross-repository path resolution shared by the whole Talos backend.

Digital_Humanities and yt-media-pipeline live next to this repository; the
engines are imported through ``sys.path`` so their internal absolute imports
(``from src.*`` / ``from core.*``) resolve to themselves.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # DH_agentic_workflows
WORKSPACE_ROOT = PROJECT_ROOT.parent
DH_SRC = WORKSPACE_ROOT / "Digital_Humanities"
YT_SRC = WORKSPACE_ROOT / "yt-media-pipeline"


def bind_engine_paths() -> None:
    """Bind the sibling engine roots into ``sys.path``.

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

    Ordering matters and is preserved deliberately: the sibling roots are
    *prepended* (so they win over this repository), the project root is
    *appended* (so ``import app`` works for the test suite without ever
    shadowing an engine module).
    """
    for _p in (DH_SRC, YT_SRC):
        _s = str(_p)
        if _s not in sys.path:
            sys.path.insert(0, _s)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
