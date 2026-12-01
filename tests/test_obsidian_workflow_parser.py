"""Obsidian workflow vault → RDF graph.

Every test writes real markdown notes to a temporary vault and reads the
resulting rdflib graph. There are no parsing doubles here: a parser that
drops frontmatter, mangles a wikilink or skips the prompt body fails.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds engine roots + loads talos_src
from rdflib import Literal  # noqa: E402
from rdflib.namespace import RDF  # noqa: E402

from talos_src.core.vault.parser import (  # noqa: E402
    ObsidianWorkflowParser,
    TALOS_WF,
)

SYNTHESIZER_BODY = """# Agent Profile & Mission
Target agent prompted to adopt a dynamic stance.

# System Prompt
```text
You are an adaptive behavioral agent in a deliberative argumentation pipeline.
Stay in character and defend the stance derived from the analysts.
```"""

SYNTHESIZER_NOTE = f"""---
type: agent-workflow-node
agent_id: "synthesizer_agent_03"
pipeline: "deliberative_triangulation"
title: "Behavioral Stance Synthesizer"
stage: 3
inputs:
  - "[[analyst_agent_01]]"
  - "[[analyst_agent_02]]"
outputs:
  - "[[behavioral_polishing_agent]]"
model: "claude-3-5-haiku"
temperature: 0.2
---

{SYNTHESIZER_BODY}
"""


def _write(vault: Path, rel_path: str, text: str) -> Path:
    note = vault / rel_path
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(text, encoding="utf-8")
    return note


def _parse(vault: Path):
    return ObsidianWorkflowParser(vault).parse_workflow_graph()


def _node(vault: Path, rel_path: str, note: str):
    _write(vault, rel_path, note)
    return _parse(vault)


@pytest.mark.parametrize(
    "attribute, expected",
    [
        ("label", Literal("Behavioral Stance Synthesizer")),
        ("pipeline", Literal("deliberative_triangulation")),
        ("model", Literal("claude-3-5-haiku")),
        ("stage", Literal(3)),
        ("temperature", Literal(0.2)),
    ],
)
def test_frontmatter_fields_become_node_metadata(tmp_path, attribute, expected):
    graph = _node(
        tmp_path,
        "04_Workflows/deliberative_triangulation/synthesizer_agent.md",
        SYNTHESIZER_NOTE,
    )
    node = TALOS_WF["synthesizer_agent_03"]

    assert graph.value(node, TALOS_WF[attribute]) == expected


def test_label_wins_over_title_and_stem(tmp_path):
    note = """---
type: agent-workflow-node
label: "Jürgen Habermas"
title: "Old title"
---
Body.
"""
    graph = _node(tmp_path, "Habermas.md", note)
    assert graph.value(TALOS_WF["Habermas"], TALOS_WF.label) == \
        Literal("Jürgen Habermas")


def test_title_wins_when_label_is_absent(tmp_path):
    note = """---
type: agent-workflow-node
title: "Old title"
---
Body.
"""
    graph = _node(tmp_path, "named.md", note)
    assert graph.value(TALOS_WF["named"], TALOS_WF.label) == Literal("Old title")


def test_workflow_note_is_typed_as_an_agent_node(tmp_path):
    graph = _node(tmp_path, "synthesizer_agent.md", SYNTHESIZER_NOTE)

    assert (TALOS_WF["synthesizer_agent_03"], RDF.type,
            TALOS_WF.AgentNode) in graph


def test_system_prompt_body_is_preserved_verbatim(tmp_path):
    graph = _node(tmp_path, "synthesizer_agent.md", SYNTHESIZER_NOTE)

    assert graph.value(TALOS_WF["synthesizer_agent_03"],
                       TALOS_WF.systemPrompt) == Literal(SYNTHESIZER_BODY)


def test_output_wikilinks_become_downstream_edges(tmp_path):
    note = """---
type: agent-workflow-node
agent_id: stage_two
outputs:
  - "[[polisher]]"
  - "[[critic]]"
---
Body.
"""
    graph = _node(tmp_path, "stage_two.md", note)
    node = TALOS_WF["stage_two"]

    assert (node, TALOS_WF.passesOutputTo, TALOS_WF["polisher"]) in graph
    assert (node, TALOS_WF.passesOutputTo, TALOS_WF["critic"]) in graph


def test_input_wikilinks_become_upstream_edges(tmp_path):
    graph = _node(
        tmp_path,
        "04_Workflows/deliberative_triangulation/synthesizer_agent.md",
        SYNTHESIZER_NOTE,
    )
    node = TALOS_WF["synthesizer_agent_03"]

    assert (node, TALOS_WF.receivesInputFrom,
            TALOS_WF["analyst_agent_01"]) in graph
    assert (node, TALOS_WF.receivesInputFrom,
            TALOS_WF["analyst_agent_02"]) in graph


def test_wikilink_aliases_and_headings_resolve_to_the_note_target(tmp_path):
    note = """---
type: agent-workflow-node
agent_id: linker
outputs:
  - "[[polisher|Behavioral Polisher]]"
  - "[[critic#Verdict]]"
---
Body.
"""
    graph = _node(tmp_path, "linker.md", note)
    node = TALOS_WF["linker"]

    assert (node, TALOS_WF.passesOutputTo, TALOS_WF["polisher"]) in graph
    assert (node, TALOS_WF.passesOutputTo, TALOS_WF["critic"]) in graph


def test_scalar_wikilink_field_is_one_target_not_characters(tmp_path):
    note = """---
type: agent-workflow-node
agent_id: solo
outputs: "[[single_target]]"
---
Body.
"""
    graph = _node(tmp_path, "solo.md", note)
    node = TALOS_WF["solo"]

    assert list(graph.objects(node, TALOS_WF.passesOutputTo)) == [
        TALOS_WF["single_target"]
    ]


def test_notes_without_the_workflow_type_are_ignored(tmp_path):
    note = """---
type: research-note
agent_id: not_a_workflow_node
---
Notes from the reading group.
"""
    graph = _node(tmp_path, "reading.md", note)

    assert len(graph) == 0


def test_malformed_frontmatter_is_skipped_without_losing_other_notes(tmp_path):
    _write(tmp_path, "broken.md",
           "---\nagent_id: [unclosed\n---\nBody.\n")
    note = """---
type: agent-workflow-node
agent_id: good_node
---
Body.
"""
    graph = _node(tmp_path, "good.md", note)

    assert set(graph.subjects(RDF.type, TALOS_WF.AgentNode)) == {
        TALOS_WF["good_node"]
    }


def test_absent_agent_id_and_title_fall_back_to_the_filename(tmp_path):
    note = """---
type: agent-workflow-node
---
Body.
"""
    graph = _node(tmp_path, "orphan_agent.md", note)
    node = TALOS_WF["orphan_agent"]

    assert (node, RDF.type, TALOS_WF.AgentNode) in graph
    assert graph.value(node, TALOS_WF.label) == Literal("orphan_agent")


def test_absent_pipeline_and_model_use_the_default_marker(tmp_path):
    note = """---
type: agent-workflow-node
agent_id: bare
---
Body.
"""
    graph = _node(tmp_path, "bare.md", note)
    node = TALOS_WF["bare"]

    assert graph.value(node, TALOS_WF.pipeline) == Literal("default")
    assert graph.value(node, TALOS_WF.model) == Literal("default")


def test_archived_dossier_stays_on_disk_but_not_in_the_prompt(tmp_path):
    """The refactoring archive is documentation, not model input."""
    archived = """---
type: agent-workflow-node
agent_id: refactored_agent
title: Refactored Agent
---

Είσαι ο/η **Refactored Agent** σε πολιτική διαβούλευση.

---

<details>
<summary>Empirical Dossier (Archived)</summary>

## IDENTITY AND EVIDENCE

- Display name in the pack: Refactored Agent.
- This full dossier must never reach the model.

</details>
"""
    graph = _node(tmp_path, "refactored_agent.md", archived)
    prompt = graph.value(TALOS_WF["refactored_agent"], TALOS_WF.systemPrompt)

    assert prompt == Literal(
        "Είσαι ο/η **Refactored Agent** σε πολιτική διαβούλευση.")
    assert "IDENTITY AND EVIDENCE" not in str(prompt)


def test_archive_without_separator_is_also_stripped(tmp_path):
    body = """Lean prompt.

<details>
<summary>Empirical Dossier (Archived)</summary>
Old dossier.
</details>
"""
    note = f"""---
type: agent-workflow-node
agent_id: no_separator
---

{body}"""
    graph = _node(tmp_path, "no_separator.md", note)

    assert graph.value(TALOS_WF["no_separator"],
                       TALOS_WF.systemPrompt) == Literal("Lean prompt.")
