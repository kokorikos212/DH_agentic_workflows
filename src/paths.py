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

    Both roots go to ``sys.path[0]``, BEFORE the UI root, so that
    Digital_Humanities' absolute ``from src.*`` imports always resolve to
    itself and never to this repository's shadow ``src/`` package.
    """
    for _p in (DH_SRC, YT_SRC):
        _s = str(_p)
        if _s not in sys.path:
            sys.path.insert(0, _s)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
