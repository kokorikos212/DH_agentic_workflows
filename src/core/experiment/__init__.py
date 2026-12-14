"""The canvas-driven deliberation experiment mechanism.

A scenario note names the topic; a schema canvas wires its own cast into a
pass chain. The two files are independent, so the console can pair any
scenario with any schema. A run records private consideration and the public
pass chain into one append-only Markdown log. Nothing here edits the vault's
notes or canvases: scenarios and schemas are authored in Obsidian.
"""

from __future__ import annotations

__all__ = ["types", "vault", "logbook", "overview", "prompts", "runner",
           "network", "network_live", "config", "campaign", "attitude",
           "prospect", "quality", "falsification", "envelope"]
