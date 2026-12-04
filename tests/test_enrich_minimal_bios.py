"""Minimal bio enrichment: one lookup, no LLM on misses, compact YAML."""

import importlib.util
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

_SCRIPT = PROJECT_ROOT / "scripts" / "enrich_minimal_bios.py"
_spec = importlib.util.spec_from_file_location("enrich_minimal_bios", _SCRIPT)
bio = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(bio)

import frontmatter  # noqa: E402


NOTE = """---
type: agent-workflow-node
agent_id: test_agent
title: Δοκιμαστικος Ομιλητης
display_name: Test Speaker
style_vector:
  combative_register: 3
  epistemic_grounding: 3
  figurative_concreteness: 3
  formality_syntax: 3
  emotional_temperature: 3
  deliberative_openness: 3
persona_anchor: "Core lens: Public services should be universal. Signature move: Start from a concrete case."
bio_enriched: false
---

You are **Test Speaker**, speaking in the first person.

---

<details>
<summary>Empirical Dossier (Archived)</summary>

## IDENTITY AND EVIDENCE

- Recorded name: Δοκιμαστικος Ομιλητης.
</details>
"""


def _write_note(tmp_path: Path) -> Path:
    note = tmp_path / "agents" / "test_agent" / "agent.md"
    note.parent.mkdir(parents=True)
    note.write_text(NOTE, encoding="utf-8")
    return note


def _manifest(tmp_path: Path, agent_id: str = "test_agent") -> Path:
    path = tmp_path / "split_manifest.json"
    path.write_text(json.dumps({
        "seed": 20261125,
        "ratio": 0.2,
        "agents": {
            agent_id: {
                "train_sessions": ["s1", "s2"],
                "train_chunks": 10,
                "held_out_chunks": 2,
            }
        },
    }), encoding="utf-8")
    return path


def test_merge_anchor_keeps_65_words_and_prepends_the_lead():
    existing = " ".join(f"word{i}" for i in range(60))
    merged = bio._merge_anchor(
        "She is a lawyer and former minister with the centre-left party.", existing)

    assert merged.startswith("She is a lawyer")
    assert len(merged.split()) <= 65


def test_valid_extract_rejects_disambiguation_and_short_leads():
    assert bio._valid_extract({"type": "disambiguation",
                               "extract": "x" * 200})[1] == "disambiguation"
    assert bio._valid_extract({"type": "standard", "extract": "x" * 20})[1] == \
        "short_extract"
    extract, error = bio._valid_extract(
        {"type": "standard", "extract": "x" * 200})
    assert not error and len(extract) == 200


def test_apply_preserves_style_vector_and_inserts_external_bio(tmp_path):
    note = _write_note(tmp_path)
    post = frontmatter.load(note)

    bio._apply(
        note, post,
        summary="A lawyer and MP for the centre-left, focused on justice.",
        lead="A lawyer and former minister with the centre-left party.",
        source="https://el.wikipedia.org/wiki/Test",
        provider="active", model="qwen-test", dry_run=False)

    parsed = frontmatter.load(note)
    assert parsed.metadata["bio_enriched"] is True
    assert parsed.metadata["bio_source"].endswith("/wiki/Test")
    assert parsed.metadata["style_vector"]["combative_register"] == 3
    assert parsed.metadata["persona_anchor"].startswith(
        "A lawyer and former minister")
    assert "## BIOGRAPHICAL CONTEXT (EXTERNAL)" in parsed.content
    assert "focused on justice" in parsed.content
    assert "You are **Test Speaker**" in parsed.content


def test_mark_miss_writes_false_and_keeps_anchor(tmp_path):
    note = _write_note(tmp_path)
    post = frontmatter.load(note)
    anchor = post.metadata["persona_anchor"]

    bio._mark_miss(note, post, "http_404", dry_run=False)

    parsed = frontmatter.load(note)
    assert parsed.metadata["bio_enriched"] is False
    assert parsed.metadata["bio_skip_reason"] == "http_404"
    assert parsed.metadata["persona_anchor"] == anchor


def test_miss_path_never_calls_the_llm(tmp_path, monkeypatch):
    note = _write_note(tmp_path)
    manifest = _manifest(tmp_path)
    monkeypatch.setattr(bio, "_wiki_lookup",
                        lambda *a, **k: (None, "http_404"))
    monkeypatch.setattr(bio, "_deepseek_client",
                        lambda *a, **k: (object(), "deepseek-chat"))
    monkeypatch.setattr(bio, "_extract_bio",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("DeepSeek must not be called")))
    monkeypatch.setattr(sys, "argv", [
        "enrich_minimal_bios.py",
        "--vault-dir", str(tmp_path / "agents"),
        "--manifest", str(manifest),
        "--agents", "test_agent",
    ])

    bio.main()

    parsed = frontmatter.load(note)
    assert parsed.metadata["bio_enriched"] is False
    assert parsed.metadata["bio_skip_reason"] == "http_404"


def test_existing_enrichment_is_skipped_without_lookup(tmp_path, monkeypatch):
    note = _write_note(tmp_path)
    parsed = frontmatter.load(note)
    parsed.metadata["bio_enriched"] = True
    note.write_text(frontmatter.dumps(parsed) + "\n", encoding="utf-8")
    manifest = _manifest(tmp_path)
    monkeypatch.setattr(bio, "_wiki_lookup",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("lookup must be skipped")))
    monkeypatch.setattr(sys, "argv", [
        "enrich_minimal_bios.py",
        "--vault-dir", str(tmp_path / "agents"),
        "--manifest", str(manifest),
        "--agents", "test_agent",
        "--dry-run",
    ])

    bio.main()

    assert frontmatter.load(note).metadata["bio_enriched"] is True


def test_select_includes_priority_and_required_agents(tmp_path):
    agents = {}
    for index in range(1, 31):
        agent_id = f"agent{index:02d}"
        agents[agent_id] = {
            "train_sessions": [f"s{j}" for j in range(index % 7)],
            "train_chunks": 10,
            "held_out_chunks": index,
        }
    agents["afroditi_ktena_agent"] = {
        "train_sessions": ["s1"], "train_chunks": 5, "held_out_chunks": 1}
    agents["adamantios_karanastasis_agent"] = {
        "train_sessions": ["s1"], "train_chunks": 5, "held_out_chunks": 1}
    manifest = {"agents": agents}
    index = {agent_id: Path(f"{agent_id}.md") for agent_id in agents}

    selected = bio._select(manifest, index, top_n=10)

    assert "afroditi_ktena_agent" in selected
    assert "adamantios_karanastasis_agent" in selected
    assert len(selected) >= 10
    # The 30-chunk agent is in the priority 20 and must survive top-N.
    assert "agent30" in selected


def test_deepseek_extraction_uses_only_the_wiki_extract(monkeypatch):
    captured = {}

    class _Message:
        content = ('{"bio_summary": "A lawyer and MP for the centre-left.", '
                   '"bio_lead_sentence": "A lawyer and former minister."}')

    class _Choice:
        message = _Message()

    class _Response:
        choices = [_Choice()]

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _Response()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    result = bio._extract_bio(
        _Client(), "deepseek-chat", "Greek Wikipedia extract only")

    assert result["bio_summary"].startswith("A lawyer")
    assert result["bio_lead_sentence"].endswith("minister.")
    assert captured["max_tokens"] == 180
    assert captured["temperature"] == 0.0
    assert "Greek Wikipedia extract only" in captured["messages"][1]["content"]
    assert "[grpar-" not in captured["messages"][1]["content"]


def test_merge_anchor_drops_a_simulation_header():
    merged = bio._merge_anchor(
        "A lawyer and PASOK MP for Kozani.",
        "## SIMULATION This is a simulated research persona built from the record.")

    assert merged.startswith("A lawyer")
    assert "SIMULATION" not in merged
