"""Repository-root CLI shim for ``python -m src.auth_keys``.

At runtime the engine's ``src`` package (``engines/Digital_Humanities/src``)
owns the name ``src``; from a bare repository-root interpreter the local
``src/`` package is imported first. This shim delegates the account CLI to
the engine module with the correct imports and project root, so both commands
work::

    venv/bin/python -m src.auth_keys create-user alice --password ...
    PYTHONPATH=engines/Digital_Humanities venv/bin/python -m src.auth_keys ...

It is not imported by the Studio (which loads this package as ``talos_src``).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE_ROOT = ROOT / "engines" / "Digital_Humanities"


def main(argv: list[str] | None = None) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ENGINE_ROOT)
    env.setdefault("TALOS_PROJECT_ROOT", str(ROOT))
    return subprocess.call(
        [sys.executable, "-m", "src.auth_keys", *(sys.argv[1:] if argv is None else argv)],
        cwd=str(ENGINE_ROOT),
        env=env,
    )


if __name__ == "__main__":
    raise SystemExit(main())
