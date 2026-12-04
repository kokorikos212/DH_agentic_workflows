"""EP ingestion for brand-new speakers: normalization, cards and stores."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src
from src.config import config as dh_config  # noqa: E402

from talos_src.core.parliament.europarl_client import (  # noqa: E402
    display_name_for,
    normalize_agent_id,
)
from talos_src.core.agent.registry import TOOL_REGISTRY  # noqa: E402
from talos_src.core.parliament.europarl_ingest import (  # noqa: E402
    agent_store_path_for,
    ingest_europarl_speaker,
    project_store_path_for,
)
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    PersonaMemoryStore,
    reset_stores,
)
from talos_src.core.vault.agents import (  # noqa: E402
    load_agents,
    resolve_agent_note,
)

TEXT = (
    "Κυρία Πρόεδρε, η Ευρώπη χρειάζεται μια σαφή πολιτική για την "
    "προστασία των συνόρων και την ασφάλεια των πολιτών. "
)


def _speech(activity: str, date: str, title: str) -> dict:
    return {
        "record_id": f"epar-{date.replace('-', '')}-{activity}",
        "base_chunk_id": f"epar-{date.replace('-', '')}-{activity}",
        "activity_id": f"MTG-PL-{activity}",
        "person_id": "256954",
        "sitting_date": date,
        "debate_title": title,
        "text": TEXT * 12,
        "source_uri": "https://data.europarl.europa.eu/api/v2/speeches/x",
        "source_url": "https://data.europarl.europa.eu/api/v2/speeches/x",
        "original_language": "el",
        "text_language": "el",
        "preferred_language": "el",
        "speaker_name": "Αφροδίτη Λατινοπούλου",
        "party": "NI",
        "stance": "speech",
    }


class FakeClient:
    def iter_speeches(self, person_id, **kwargs):
        assert person_id == "256954"
        assert kwargs["prefer_language"] == "el"
        yield _speech("2024-10-01-OTH-1", "2024-10-01",
                      "European border security (debate)")
        yield _speech("2024-11-02-OTH-2", "2024-11-02",
                      "Citizens' security in Europe (debate)")


def _settings() -> RagSettings:
    return RagSettings(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim=384,
        collection="persona_memory",
    )


def test_greek_name_normalizes_to_latin_snake_agent():
    assert normalize_agent_id("Αφροδίτη Λατινοπούλου") == (
        "afroditi_latinopoulou_agent")
    assert normalize_agent_id("Afroditi Latinopoulou") == (
        "afroditi_latinopoulou_agent")
    assert normalize_agent_id("afroditi_latinopoulou_agent") == (
        "afroditi_latinopoulou_agent")
    assert display_name_for("Αφροδίτη Λατινοπούλου") == (
        "Αφροδίτη Λατινοπούλου")


def test_brand_new_speaker_gets_cards_both_stores_and_retrieval(
        tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    project = tmp_path / "data" / "users" / "alice" / "projects" / "ep"
    project.mkdir(parents=True)
    settings = _settings()

    result = ingest_europarl_speaker(
        agent_id="Αφροδίτη Λατινοπούλου",
        person_id="256954",
        project_dir=project,
        user_id="alice",
        prefer_language="el",
        client=FakeClient(),
        settings=settings,
        index_for_search=False,
    )

    assert result["ok"] is True
    assert result["agent_id"] == "afroditi_latinopoulou_agent"
    assert result["display_name"] == "Αφροδίτη Λατινοπούλου"
    assert result["speeches_downloaded"] == 2
    assert result["chunks_indexed"] > 0
    assert result["oldest_date"] == "2024-10-01"
    assert result["newest_date"] == "2024-11-02"
    assert result["searchable"] is True
    assert result["staged"] is False
    assert result["project_stored"] > 0

    persona_md = Path(result["persona_md"])
    agent_md = Path(result["agent_md"])
    persona_json = Path(result["persona_json"])
    for path in (persona_md, agent_md, persona_json):
        assert path.is_file(), path

    frontmatter = yaml.safe_load(
        persona_md.read_text(encoding="utf-8").split("---", 2)[1])
    assert frontmatter["agent_id"] == "afroditi_latinopoulou_agent"
    assert frontmatter["display_name"] == "Αφροδίτη Λατινοπούλου"
    assert frontmatter["ep_person_id"] == "256954"
    assert frontmatter["chamber"] == "European Parliament"
    assert frontmatter["speech_count"] == 2
    assert frontmatter["date_range"] == "2024-10-01..2024-11-02"
    assert frontmatter["persona_anchor"]

    manifest = json.loads(persona_json.read_text(encoding="utf-8"))
    assert manifest["searchable"] is True
    assert manifest["persona_md"] == str(persona_md)
    assert manifest["agent_md"] == str(agent_md)

    # The canonical card is what the Studio's agent selector sees.
    resolved = resolve_agent_note("alice", "afroditi_latinopoulou_agent")
    assert resolved.source == "library"
    assert resolved.display_name == "Αφροδίτη Λατινοπούλου"
    assert "Αφροδίτη Λατινοπούλου" in resolved.system_prompt

    vault = project / "Verse" / "02.research_vault"
    vault.mkdir(parents=True)
    roster = {agent.agent_id: agent for agent in load_agents(
        vault, user_id="alice")}
    assert roster["afroditi_latinopoulou_agent"].display_name == (
        "Αφροδίτη Λατινοπούλου")

    # Both stores contain the new chunks.
    project_store = PersonaMemoryStore(
        project_store_path_for(project), settings=settings)
    try:
        assert project_store.count("afroditi_latinopoulou_agent") > 0
    finally:
        project_store.close()
    agent_store = PersonaMemoryStore(
        agent_store_path_for(project, "alice", "afroditi_latinopoulou_agent"),
        settings=settings)
    try:
        assert agent_store.count("afroditi_latinopoulou_agent") > 0
    finally:
        agent_store.close()

    # The same per-agent store is what the actual registry tool reads.
    try:
        retrieved = json.loads(TOOL_REGISTRY.dispatch(
            "search_persona_memory", "alice", "ep", {
                "agent_id": "afroditi_latinopoulou_agent",
                "query": "border security",
                "top_k": 2,
            }))
        assert retrieved["ok"] is True
        assert retrieved["count"] >= 1
        assert retrieved["chunks"]
        assert all(
            chunk["metadata"].get("chamber") == "European Parliament"
            for chunk in retrieved["chunks"])
        assert all(
            chunk["metadata"].get("sitting_date")
            for chunk in retrieved["chunks"])
    finally:
        reset_stores()


def test_omitted_project_dir_uses_the_configured_default(
        tmp_path, monkeypatch):
    default = tmp_path / "default_ep_project"
    monkeypatch.setenv("TALOS_EP_PROJECT_DIR", str(default))
    result = ingest_europarl_speaker(
        agent_id="Αφροδίτη Λατινοπούλου",
        person_id="256954",
        user_id="alice",
        client=FakeClient(),
        write_store=False,
        index_for_search=False,
    )
    assert result["ok"] is True
    assert result["project_dir"] == str(default.resolve())
    assert (default / "raw" / "europarl").is_dir()
    assert (default / "personas" / "afroditi_latinopoulou_agent.md").is_file()
