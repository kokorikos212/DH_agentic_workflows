"""The canvas-driven deliberation experiment mechanism.

A scenario note names the topic and (optionally) the cast; a schema canvas
wires the cast into a pass chain; a run records private consideration and the
public pass chain into one append-only Markdown log. Nothing here edits the
vault's notes or canvases: scenarios and schemas are authored in Obsidian.
"""

from __future__ import annotations

__all__ = ["types", "vault", "logbook", "overview", "prompts", "runner"]
