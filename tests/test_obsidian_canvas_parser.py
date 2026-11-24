"""Obsidian ``.canvas`` ingestion — real JSON files against real notes.

Every test writes a canvas and its markdown notes to a temporary vault and
parses them through :class:`ObsidianCanvasParser`. There are no parser
doubles: a broken file reference, a malformed canvas or a path escape must
show up in the parser's own behaviour.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds engine roots + loads talos_src

from talos_src.core.vault.canvas_parser import (  # noqa: E402
    CanvasParseError,
    ObsidianCanvasParser,
    discover_canvas_files,
    list_canvases,
    resolve_canvas_file,
)

ND_NOTE = """---
type: agent-workflow-node
agent_id: nd_party_agent
pipeline: parliamentary_deliberation
title: "Nea Demokratia (ND) — research persona"
model: default
temperature: 0.3
---
You are a simulated research persona for ND.
"""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_canvas(path: Path, nodes, edges=None) -> None:
    _write(path, json.dumps(
        {"nodes": nodes, "edges": edges if edges is not None else []},
        ensure_ascii=False,
        indent=2,
    ))


def test_file_node_keeps_position_and_loads_the_agent_persona(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    note = (vault / "04_Workflows" / "parliamentary_deliberation"
            / "nd_party_agent.md")
    _write(note, ND_NOTE)
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "nd_node",
        "type": "file",
        "file": "04_Workflows/parliamentary_deliberation/nd_party_agent.md",
        "x": -300,
        "y": -150,
        "width": 380,
        "height": 260,
    }])

    payload = ObsidianCanvasParser(canvas, vault).parse_canvas()

    assert payload["ok"] is True
    assert payload["canvas_name"] == "party_debate"
    assert payload["path"] == "04_Workflows/party_debate.canvas"
    node = payload["nodes"][0]
    assert (node["x"], node["y"], node["width"], node["height"]) == (
        -300, -150, 380, 260)
    assert node["is_agent"] is True
    assert node["agent_id"] == "nd_party_agent"
    assert node["label"] == "Nea Demokratia (ND) — research persona"
    assert node["model"] == "default"
    assert node["pipeline"] == "parliamentary_deliberation"
    assert node["systemPrompt"].strip() == (
        "You are a simulated research persona for ND.")
    assert node["note_path"] == (
        "04_Workflows/parliamentary_deliberation/nd_party_agent.md")


def test_agent_note_label_wins_over_title_and_stem(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    _write(vault / "04_Workflows" / "deliberation" / "Habermas.md", """---
type: agent-workflow-node
label: "Jürgen Habermas"
title: "Old title"
---
You are Jürgen Habermas.
""")
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "habermas_node",
        "type": "file",
        "file": "04_Workflows/deliberation/Habermas.md",
    }])

    node = ObsidianCanvasParser(canvas, vault).parse_canvas()["nodes"][0]

    assert node["label"] == "Jürgen Habermas"
    assert node["agent_id"] == "Habermas"


def test_group_node_keeps_its_label_and_bounds(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "parliament",
        "type": "group",
        "label": "Parliamentary Deliberation Group",
        "x": -340,
        "y": -200,
        "width": 960,
        "height": 400,
    }])

    node = ObsidianCanvasParser(canvas, vault).parse_canvas()["nodes"][0]

    assert node["type"] == "group"
    assert node["label"] == "Parliamentary Deliberation Group"
    assert node["is_agent"] is False
    assert (node["x"], node["y"], node["width"], node["height"]) == (
        -340, -200, 960, 400)


def test_edges_keep_their_sides_ends_and_label(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    edge = {
        "id": "edge_1",
        "fromNode": "nd_node",
        "fromSide": "right",
        "toNode": "syriza_node",
        "toSide": "left",
        "label": "passesOutputTo",
        "fromEnd": "none",
        "toEnd": "arrow",
    }
    _write_canvas(canvas, [], [edge])

    payload = ObsidianCanvasParser(canvas, vault).parse_canvas()

    assert payload["edges"] == [edge]


def test_plain_note_is_rendered_but_not_exposed_as_a_chat_persona(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    _write(vault / "04_Workflows" / "briefing.md", """---
type: research-note
title: Briefing
---
Background reading.
""")
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "briefing_node",
        "type": "file",
        "file": "04_Workflows/briefing.md",
    }])

    node = ObsidianCanvasParser(canvas, vault).parse_canvas()["nodes"][0]

    assert node["is_agent"] is False
    assert node["label"] == "Briefing"
    assert node["note_path"] == "04_Workflows/briefing.md"
    assert "agent_id" not in node
    assert "systemPrompt" not in node


def test_missing_note_is_a_placeholder_not_a_failure(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "missing_node",
        "type": "file",
        "file": "04_Workflows/missing_agent.md",
    }])

    node = ObsidianCanvasParser(canvas, vault).parse_canvas()["nodes"][0]

    assert node["is_agent"] is False
    assert node["missing"] is True
    assert node["label"] == "missing_agent"
    assert "systemPrompt" not in node


def test_a_note_outside_the_vault_is_never_read(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    _write(tmp_path / "secret.md", ND_NOTE)
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "escape_node",
        "type": "file",
        "file": "../../../secret.md",
    }])

    node = ObsidianCanvasParser(canvas, vault).parse_canvas()["nodes"][0]

    assert node["missing"] is True
    assert "systemPrompt" not in node


def test_an_absolute_file_path_is_never_read(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    secret = tmp_path / "secret.md"
    _write(secret, ND_NOTE)
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "absolute_node",
        "type": "file",
        "file": str(secret),
    }])

    node = ObsidianCanvasParser(canvas, vault).parse_canvas()["nodes"][0]

    assert node["missing"] is True
    assert "systemPrompt" not in node


def test_a_path_prefixed_with_the_obsidian_vault_name_resolves(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    _write(
        vault / "04_Workflows" / "parliamentary_deliberation"
        / "nd_party_agent.md",
        ND_NOTE,
    )
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "nd_node",
        "type": "file",
        "file": (
            "Verse/02.research_vault/04_Workflows/"
            "parliamentary_deliberation/nd_party_agent.md"
        ),
    }])

    node = ObsidianCanvasParser(canvas, vault).parse_canvas()["nodes"][0]

    assert node["agent_id"] == "nd_party_agent"
    assert node["is_agent"] is True


def test_non_markdown_file_node_is_kept_without_agent_metadata(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    _write(vault / "04_Workflows" / "brief.pdf", "not really a pdf")
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "pdf_node",
        "type": "file",
        "file": "04_Workflows/brief.pdf",
    }])

    node = ObsidianCanvasParser(canvas, vault).parse_canvas()["nodes"][0]

    assert node["missing"] is False
    assert node["is_agent"] is False
    assert node["label"] == "brief"
    assert node["note_path"] == "04_Workflows/brief.pdf"


def test_text_node_keeps_its_text(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(canvas, [{
        "id": "agenda",
        "type": "text",
        "text": "Agenda: Article 16",
        "x": 10,
        "y": 20,
    }])

    node = ObsidianCanvasParser(canvas, vault).parse_canvas()["nodes"][0]

    assert node["type"] == "text"
    assert node["text"] == "Agenda: Article 16"
    assert node["is_agent"] is False


def test_malformed_json_is_a_canvas_parse_error(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    canvas = vault / "04_Workflows" / "broken.canvas"
    _write(canvas, "{not json")

    with pytest.raises(CanvasParseError):
        ObsidianCanvasParser(canvas, vault).parse_canvas()


def test_missing_canvas_file_raises_file_not_found(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"

    with pytest.raises(FileNotFoundError):
        ObsidianCanvasParser(vault / "nope.canvas", vault).parse_canvas()


def test_a_null_byte_in_a_canvas_path_is_a_parse_error(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    vault.mkdir(parents=True)

    with pytest.raises(CanvasParseError):
        resolve_canvas_file(vault, "\x00")


def test_node_without_an_id_is_a_canvas_parse_error(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    canvas = vault / "04_Workflows" / "broken.canvas"
    _write_canvas(canvas, [{"type": "group"}])

    with pytest.raises(CanvasParseError):
        ObsidianCanvasParser(canvas, vault).parse_canvas()


def test_duplicate_node_ids_are_a_canvas_parse_error(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    canvas = vault / "04_Workflows" / "broken.canvas"
    _write_canvas(canvas, [
        {"id": "same", "type": "group"},
        {"id": "same", "type": "group"},
    ])

    with pytest.raises(CanvasParseError):
        ObsidianCanvasParser(canvas, vault).parse_canvas()


def test_file_node_without_a_file_path_is_a_canvas_parse_error(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    canvas = vault / "04_Workflows" / "broken.canvas"
    _write_canvas(canvas, [{"id": "file_node", "type": "file"}])

    with pytest.raises(CanvasParseError):
        ObsidianCanvasParser(canvas, vault).parse_canvas()


def test_discovery_is_recursive_and_sorted(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    _write_canvas(vault / "b.canvas", [])
    _write_canvas(vault / "04_Workflows" / "a.canvas", [])

    paths = discover_canvas_files(vault)

    assert [path.relative_to(vault).as_posix() for path in paths] == [
        "04_Workflows/a.canvas",
        "b.canvas",
    ]


def test_discovery_skips_hidden_archive_canvases(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    _write_canvas(vault / "04_Workflows" / "kept.canvas", [])
    _write_canvas(
        vault / "EXPERIMENTS" / "Networks" / "run-1" / "Network.canvas", [])
    _write_canvas(
        vault / "EXPERIMENTS" / ".trash" / "stamp-run"
        / "EXPERIMENTS" / "Networks" / "run-1" / "Network.canvas", [])

    paths = [
        path.relative_to(vault).as_posix()
        for path in discover_canvas_files(vault)
    ]

    assert paths == [
        "04_Workflows/kept.canvas",
        "EXPERIMENTS/Networks/run-1/Network.canvas",
    ]


def test_list_canvases_reports_a_broken_canvas_without_hiding_the_rest(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    _write_canvas(vault / "good.canvas", [{"id": "a", "type": "group"}])
    _write(vault / "broken.canvas", "{not json")

    summaries = {summary["name"]: summary for summary in list_canvases(vault)}

    assert summaries["good"]["node_count"] == 1
    assert summaries["good"]["edge_count"] == 0
    assert summaries["broken"]["error"].startswith("Invalid canvas")
