"""Obsidian research-vault ingestion: workflow notes as an RDF graph."""

from .parser import TALOS_WF, ObsidianWorkflowParser

__all__ = ["ObsidianWorkflowParser", "TALOS_WF"]
