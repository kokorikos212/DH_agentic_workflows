"""Obsidian research-vault ingestion: workflow notes → RDF graph.

A note becomes a workflow node when its YAML frontmatter declares
``type: agent-workflow-node``. Frontmatter fields carry the node metadata,
the note body carries the system prompt, and Obsidian wikilinks in the
``inputs`` / ``outputs`` lists become graph edges. Vault layout is
irrelevant: every ``*.md`` file below the vault root is considered and
notes of any other type are ignored.

Refactored persona notes append a ``<details>`` block holding the original
research dossier. That block is preserved on disk but stripped from the
graph's ``systemPrompt`` so inference sees only the lean prompt.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable, List

import frontmatter
from rdflib import Graph, Literal, Namespace, RDF

TALOS_WF = Namespace("http://talos.ai/ontology/workflow#")

logger = logging.getLogger(__name__)

_WORKFLOW_NODE_TYPE = "agent-workflow-node"
_WIKILINK = re.compile(r"\[\[([^\]|#]+)")

#: Refactored persona notes keep their original research dossier inside a
#: collapsible appendix so Obsidian users can audit it.  The appendix is
#: documentation, not a prompt: only the lean text above it reaches a model.
_ARCHIVED_DOSSIER = re.compile(
    r"(?:\n*---\s*\n)?\s*<details>\s*<summary>\s*"
    r"Empirical Dossier \(Archived\)\s*</summary>.*?</details>\s*\Z",
    re.DOTALL | re.IGNORECASE,
)


def strip_archived_dossier(body: str) -> str:
    """Drop the trailing ``<details>`` research archive from a prompt body.

    Notes that never received an archive are returned byte-for-byte, so the
    parser remains a no-op for every hand-written persona.
    """
    match = _ARCHIVED_DOSSIER.search(body)
    if match is None:
        return body
    return body[:match.start()].rstrip()


class ObsidianWorkflowParser:
    """Parses Obsidian markdown notes into an RDF workflow graph."""

    def __init__(self, vault_path: Path):
        self.vault_path = Path(vault_path).resolve()

    @staticmethod
    def _extract_wikilinks(raw: Any) -> List[str]:
        """Resolve ``[[target|alias]]`` / ``[[target#heading]]`` to targets.

        A scalar field is treated as a one-element list; a plain string
        without brackets is passed through as its own target.
        """
        if raw is None:
            return []
        items: Iterable[Any] = [raw] if isinstance(raw, str) else raw
        targets: List[str] = []
        for item in items:
            text = str(item).strip()
            match = _WIKILINK.search(text)
            target = (match.group(1) if match else text).strip()
            if target:
                targets.append(target)
        return targets

    def parse_workflow_graph(self) -> Graph:
        graph = Graph()
        graph.bind("talos_wf", TALOS_WF)

        for md_file in sorted(self.vault_path.glob("**/*.md")):
            try:
                post = frontmatter.load(md_file)
            except Exception:  # noqa: BLE001 — one bad note must not stop the scan
                logger.warning("Skipping unreadable vault note: %s", md_file)
                continue

            metadata = post.metadata or {}
            if metadata.get("type") != _WORKFLOW_NODE_TYPE:
                continue

            agent_id = str(metadata.get("agent_id") or md_file.stem)
            node = TALOS_WF[agent_id]

            # Core node metadata. Pipeline and model get an explicit marker so
            # the visualizer never has to render a missing field as a blank.
            graph.add((node, RDF.type, TALOS_WF.AgentNode))
            graph.add((node, TALOS_WF.label,
                       Literal(str(metadata.get("label")
                                   or metadata.get("title")
                                   or md_file.stem))))
            graph.add((node, TALOS_WF.pipeline,
                       Literal(str(metadata.get("pipeline") or "default"))))
            graph.add((node, TALOS_WF.model,
                       Literal(str(metadata.get("model") or "default"))))
            graph.add((node, TALOS_WF.systemPrompt,
                       Literal(strip_archived_dossier(post.content))))

            for key, predicate in (("stage", TALOS_WF.stage),
                                   ("temperature", TALOS_WF.temperature),
                                   ("seed", TALOS_WF.seed),
                                   ("top_p", TALOS_WF.topP),
                                   ("max_tokens", TALOS_WF.maxTokens),
                                   ("display_name", TALOS_WF.displayName),
                                   ("persona_anchor", TALOS_WF.personaAnchor),
                                   ("style_vector", TALOS_WF.styleVector),
                                   ("mining_provenance",
                                    TALOS_WF.miningProvenance),
                                   ("role", TALOS_WF.role)):
                value = metadata.get(key)
                if value is not None:
                    if isinstance(value, (dict, list)):
                        value = json.dumps(
                            value, ensure_ascii=False, sort_keys=True)
                    graph.add((node, predicate, Literal(value)))

            # Data-flow edges. Notes reference each other by wikilink, so a
            # target need not exist yet — RDF leaves the referenced node open
            # until its own note (or a later scan) contributes triples.
            for target in self._extract_wikilinks(metadata.get("outputs")):
                graph.add((node, TALOS_WF.passesOutputTo, TALOS_WF[target]))
            for target in self._extract_wikilinks(metadata.get("inputs")):
                graph.add((node, TALOS_WF.receivesInputFrom, TALOS_WF[target]))

        return graph
