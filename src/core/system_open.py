"""Open a server-side folder in the host's file manager.

The Studio runs on the user's machine (the launcher starts uvicorn locally),
so "Save" can end by showing the folder that received the file. The browser
cannot do that itself: an ``http`` page may not navigate to ``file://``. This
module is the small bridge, and it only ever receives a directory the caller
has already resolved and validated inside the user's sandbox.

The opener is spawned without a shell, with the path as a single argument, so
a filename can never be read as an option or a command.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Tuple

logger = logging.getLogger("talos.core.system_open")

#: How long to wait for xdg-open to hand the folder to the desktop. It
#: normally exits immediately; a long-lived child means a file manager is
#: already talking to the session bus, so that counts as success too.
_OPENER_TIMEOUT_SECONDS = 2.0


def open_folder(path: Path) -> Tuple[bool, str]:
    """Show ``path`` in the platform file manager.

    Returns ``(True, "")`` once the opener has accepted the folder, or
    ``(False, reason)`` when it is missing, not a directory, or exits
    non-zero. The caller keeps its successful save either way — opening the
    folder is a convenience, not part of the write.
    """
    folder = Path(path).resolve()
    if not folder.is_dir():
        return False, f"Not a directory: {folder}"

    opener = None
    try:
        if sys.platform.startswith("win"):
            # Present on Windows only; the attribute is absent elsewhere.
            os.startfile(str(folder))  # type: ignore[attr-defined]
            return True, ""
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        process = subprocess.Popen(
            [opener, str(folder)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except FileNotFoundError:
        return False, f"No file-manager opener ({opener}) is available."
    except OSError as exc:
        logger.warning("[open-folder] %s failed for %s: %s",
                       opener or "startfile", folder, exc)
        return False, f"Could not open {folder}: {exc}"

    try:
        status = process.wait(timeout=_OPENER_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        # The opener is still running (some desktops keep it attached); the
        # request that launched it has done its job.
        return True, ""
    if status != 0:
        logger.warning("[open-folder] %s exited %s for %s",
                       opener, status, folder)
        return False, f"{opener} exited with status {status}."
    return True, ""
