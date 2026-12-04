"""Offline tests for the canonical politician roster."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import frontmatter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.parliament.personas.roster import (  # noqa: E402
    build_roster,
    fold_name,
    is_role_artifact,
    make_agent_id,
    transliterate,
    write_roster,
)


def _author(name: str, author_id: str, speeches: int, chars: int,
            aliases=None) -> dict:
    return {
        "speaker_types": ["person"],
        "display_name": name,
        "author_id": author_id,
        "normalized_name": name,
        "aliases": aliases or [],
        "speech_turn_count": speeches,
        "turn_count": max(1, speeches),
        "total_chars": chars,
        "session_count": 1,
        "first_session_date": "2013-01-01",
        "last_session_date": "2020-01-01",
        "party_counts": {},
    }


def _write_authors(root: Path, rows) -> None:
    exports = root / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    with (exports / "authors.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (exports / "style_manifest.jsonl").write_text("", encoding="utf-8")


def _write_existing_agent(library: Path, agent_id: str, title: str) -> None:
    folder = library / agent_id
    folder.mkdir(parents=True, exist_ok=True)
    note = frontmatter.Post(
        "A curated persona.", agent_id=agent_id, title=title)
    (folder / "agent.md").write_text(
        frontmatter.dumps(note), encoding="utf-8")


def test_fold_name_repairs_latin_lookalikes_and_accents():
    assert fold_name("Δημητρioς Κουτσουμπας") == fold_name(
        "Δημήτριος Κουτσούμπας")
    assert fold_name("Ζωηκωνσταντοπουλου") == fold_name(
        "Ζωή Κωνσταντοπούλου")


def test_transliterate_greek_names():
    assert transliterate("Ζωή Κωνσταντοπούλου") == (
        "zoi konstantopoulou")
    assert transliterate("Ευάγγελος Βενιζέλος") == "evangelos venizelos"


def test_role_artifacts_are_removed_but_surnames_are_kept():
    assert is_role_artifact("Προεδρευων")
    assert is_role_artifact("Προεδρεύουσα")
    assert is_role_artifact("Ολοι Οι Βουλευτες")
    assert is_role_artifact("Αλαγη Σελιδας Προεδρευων")
    assert is_role_artifact("Προμετ 1")
    assert not is_role_artifact("Γεώργιος Βουλευτάκης")
    assert not is_role_artifact("Αλέξης Τσίπρας")


def test_make_agent_id_is_unique_and_filesystem_safe():
    used = {"alexis_tsipras_agent"}
    assert make_agent_id("Αλέξης Τσίπρας", used) == (
        "alexis_tsipras_2_agent")
    assert make_agent_id("Αλέξης Τσίπρας") == "alexis_tsipras_agent"


def test_build_roster_merges_variants_and_reports_tiers(tmp_path):
    root = tmp_path / "corpus"
    _write_authors(root, [
        _author("Δημητριος Κουτσουμπας", "a1", 351, 9000),
        _author("Δημητρioς Κουτσουμπας", "a2", 31, 800),
        _author("Προεδρευων", "a3", 10, 500),
        _author("Ολοι Οι Βουλευτες", "a4", 5, 100),
        _author("Ζωη Κωνσταντοπουλου", "a5", 3502, 90000),
        _author("Ζωηκωνσταντοπουλου", "a6", 0, 0),
        _author("Μαρια Γεωργιου", "a7", 3, 900),
        _author("Νικος Δενδιας", "a8", 0, 40),
    ])
    entries, summary = build_roster(
        root, with_export_counts=False)
    assert summary["role_artifacts_removed"] == 2
    assert summary["canonical_identities"] == 4
    assert summary["tiers"] == {"full": 2, "minimal": 1, "metadata": 1}
    by_name = {entry.display_name: entry for entry in entries}
    koutsoumpas = by_name["Δημητριος Κουτσουμπας"]
    assert set(koutsoumpas.author_ids) == {"a1", "a2"}
    assert koutsoumpas.speech_turns == 382
    assert koutsoumpas.tier == "full"
    zoe = by_name["Ζωη Κωνσταντοπουλου"]
    assert set(zoe.author_ids) == {"a5", "a6"}
    assert len({entry.agent_id for entry in entries}) == 4

    paths = write_roster(entries, tmp_path / "personas", summary)
    mapping = json.loads(Path(paths["author_id_map"]).read_text(
        encoding="utf-8"))
    assert mapping["a1"] == mapping["a2"] == koutsoumpas.agent_id
    assert mapping["a5"] == mapping["a6"] == zoe.agent_id
    full_lines = Path(paths["roster_full"]).read_text(
        encoding="utf-8").splitlines()
    assert len(full_lines) == 2


def test_build_roster_reuses_an_existing_curated_persona(tmp_path):
    root = tmp_path / "corpus"
    library = tmp_path / "agents"
    _write_authors(root, [
        _author("Ζωη Κωνσταντοπουλου", "a5", 3502, 90000),
        _author("Ζωη Κωνταντοπουλου", "a6", 0, 0),
    ])
    _write_existing_agent(
        library, "zoe_konstantopoulou_agent", "Zoe Konstantopoulou")
    entries, summary = build_roster(
        root, library_dir=library, with_export_counts=False)
    assert summary["existing_personas_matched"] == 1
    assert len({entry.agent_id for entry in entries}) == len(entries)
    existing = [entry for entry in entries if entry.status == "existing"]
    assert len(existing) == 1
    assert existing[0].agent_id == "zoe_konstantopoulou_agent"
    assert existing[0].speech_turns == 3502
