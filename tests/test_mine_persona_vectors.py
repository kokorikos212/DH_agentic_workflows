"""Persona mining: deterministic splits, leakage guards, vectors and YAML."""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.parliament.personas import mining  # noqa: E402


def _chunk(chunk_id: str, text: str, *, session: str,
           index: int = 1, date: str = "2024-01-01",
           title: str = "Debate") -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "topic": title,
        "metadata": {
            "session_id": session,
            "session_date": date,
            "session_title": title,
            "chunk_index": index,
            "is_presiding": False,
        },
    }


def _session_chunks(session: str, count: int = 1,
                    text: str | None = None) -> list[dict]:
    if text is None:
        text = f"Μιλάμε για τη μοναδική συνεδρίαση {session}."
    return [
        _chunk(f"grpar-20240101-{session}-t0001-c{index:02d}",
               f"{text} Αρθρο {index} και 12% στοιχεία.",
               session=session, index=index)
        for index in range(1, count + 1)
    ]


def _ten_sessions() -> list[dict]:
    chunks = []
    for index in range(20):
        session = f"s{index:02d}"
        chunks.extend(_session_chunks(
            session, count=1,
            text=(f"Μοναδικό θέμα {session} στη συνεδρίαση {index}. "
                  * (index + 1))))
    return chunks


def test_session_key_prefers_metadata_and_falls_back_to_chunk_id():
    chunk = _chunk("grpar-20240101-abcdef12-t0001-c01", "text",
                   session="real-session")
    assert mining.session_key(chunk) == "real-session"
    chunk["metadata"].pop("session_id")
    assert mining.session_key(chunk) == "grpar-20240101-abcdef12"


def test_load_rag_chunks_cutoff_is_strict_and_exclusive(tmp_path):
    chunks = [
        _chunk("grpar-20230509-aaaaaaaa-t0001-c01", "before", session="s1",
               date="2023-05-09"),
        _chunk("grpar-20230510-bbbbbbbb-t0001-c01", "on", session="s2",
               date="2023-05-10"),
        _chunk("grpar-20230511-cccccccc-t0001-c01", "after", session="s3",
               date="2023-05-11"),
    ]
    undated = _chunk("undated-chunk", "unknown", session="s4")
    undated["metadata"].pop("session_date")
    (tmp_path / "a.json").write_text(
        json.dumps(chunks + [undated], ensure_ascii=False),
        encoding="utf-8")

    assert len(mining.load_rag_chunks("a", tmp_path)) == 4
    loaded = mining.load_rag_chunks("a", tmp_path, cutoff_date="2023-05-10")

    assert [chunk["chunk_id"] for chunk in loaded] == [
        "grpar-20230509-aaaaaaaa-t0001-c01"]


def test_split_is_deterministic_and_session_level():
    chunks = _ten_sessions()
    first = mining.split_train_heldout(
        agent_id="a", chunks=chunks, seed=7, ratio=0.2)
    second = mining.split_train_heldout(
        agent_id="a", chunks=chunks, seed=7, ratio=0.2)
    other = mining.split_train_heldout(
        agent_id="a", chunks=chunks, seed=8, ratio=0.2)

    assert [c["chunk_id"] for c in first.train_chunks] == [
        c["chunk_id"] for c in second.train_chunks]
    assert first.held_out_sessions == second.held_out_sessions
    assert first.held_out_sessions != other.held_out_sessions
    assert len(first.held_out_sessions) == 4  # 20% of 20 sessions

    train_sessions = {mining.session_key(c) for c in first.train_chunks}
    held_sessions = {mining.session_key(c) for c in first.held_out_chunks}
    assert train_sessions.isdisjoint(held_sessions)


def test_split_keeps_all_chunks_of_a_session_together():
    chunks = _session_chunks("s1", count=3) + _session_chunks("s2", count=4)
    split = mining.split_train_heldout(
        agent_id="a", chunks=chunks, seed=1, ratio=0.5)

    for side in (split.train_chunks, split.held_out_chunks):
        by_session = {}
        for chunk in side:
            by_session.setdefault(mining.session_key(chunk), 0)
            by_session[mining.session_key(chunk)] += 1
        assert all(count in (3, 4) for count in by_session.values())


def test_one_session_produces_a_warning_and_no_holdout():
    split = mining.split_train_heldout(
        agent_id="a", chunks=_session_chunks("only"), seed=1)

    assert split.held_out_chunks == ()
    assert split.warnings


def test_same_session_in_both_sides_fails_closed():
    chunk = _chunk("grpar-20240101-abcdef12-t0001-c01", "text",
                   session="same")
    split = mining.SessionSplit(
        agent_id="a", seed=1, ratio=0.2,
        train_chunks=(chunk,), held_out_chunks=(chunk,),
        train_sessions=("same",), held_out_sessions=("same",))

    with pytest.raises(mining.LeakageError):
        mining.assert_no_leakage(split)


def test_procedural_boilerplate_is_stripped_before_shingles():
    base = ("Κύριε Πρόεδρε, κυρίες και κύριοι συνάδελφοι, ευχαριστώ. "
            "Σας ευχαριστώ πολύ. ")
    train = base + ("Η κυβέρνηση αυξάνει τις δαπάνες για την υγεία και "
                    "τα νοσοκομεία της χώρας με νέο πρόγραμμα.")
    held = base + ("Η αντιπολίτευση ζητά μείωση των φόρων και στήριξη "
                   "των νοικοκυριών με άμεσα μέτρα.")

    stripped = mining.strip_procedural(base)
    assert "κυριε προεδρε" not in stripped
    assert "ευχαριστω" not in stripped
    assert not (mining._shingles(train) & mining._shingles(held))


def test_substantive_shingles_survive_procedural_stripping():
    sentence = ("Η κυβέρνηση αυξάνει τις δαπάνες για την υγεία και τα "
                "νοσοκομεία της χώρας με νέο πρόγραμμα.")

    assert mining._shingles(sentence)
    assert mining._shingles(
        "Κύριε Πρόεδρε, " + sentence) == mining._shingles(sentence)


def test_eight_word_shingle_overlap_fails_closed():
    shared = ("the same long sentence appears in both the train and the "
              "held out speech today")
    train = _chunk("grpar-20240101-aaaaaaaa-t0001-c01", shared,
                   session="train")
    held = _chunk("grpar-20240201-bbbbbbbb-t0001-c01", shared,
                  session="held")
    split = mining.SessionSplit(
        agent_id="a", seed=1, ratio=0.2,
        train_chunks=(train,), held_out_chunks=(held,),
        train_sessions=("train",), held_out_sessions=("held",))

    with pytest.raises(mining.LeakageError):
        mining.assert_no_leakage(split)


def test_drop_leaky_heldout_chunks_removes_near_duplicate():
    shared = ("the same long substantive sentence appears in both the train "
              "and the held out speech today")
    train = _chunk("grpar-20240101-aaaaaaaa-t0001-c01", shared, session="train")
    held = _chunk("grpar-20240201-bbbbbbbb-t0001-c01", shared, session="held")
    split = mining.SessionSplit(
        agent_id="a", seed=1, ratio=0.2,
        train_chunks=(train,), held_out_chunks=(held,),
        train_sessions=("train",), held_out_sessions=("held",))

    cleaned = mining.drop_leaky_heldout_chunks(split)

    assert cleaned.train_chunks == (train,)
    assert cleaned.held_out_chunks == ()
    assert cleaned.held_out_sessions == ()
    assert any("dropped" in warning for warning in cleaned.warnings)


def test_drop_leaky_heldout_chunks_keeps_clean_chunk():
    train = _chunk(
        "grpar-20240101-aaaaaaaa-t0001-c01",
        "Η κυβέρνηση αυξάνει τις δαπάνες για την υγεία και τα νοσοκομεία "
        "της χώρας με νέο πρόγραμμα.", session="train")
    held = _chunk(
        "grpar-20240201-bbbbbbbb-t0001-c01",
        "Η αντιπολίτευση ζητά μείωση των φόρων και στήριξη των νοικοκυριών "
        "με άμεσα μέτρα.", session="held")
    split = mining.SessionSplit(
        agent_id="a", seed=1, ratio=0.2,
        train_chunks=(train,), held_out_chunks=(held,),
        train_sessions=("train",), held_out_sessions=("held",))

    cleaned = mining.drop_leaky_heldout_chunks(split)

    assert cleaned.held_out_chunks == (held,)
    assert cleaned.held_out_sessions == ("held",)


def test_split_drop_leaky_heldout_passes_guard():
    shared = ("the same long substantive sentence appears in both the train "
              "and the held out speech today")
    train = _chunk("grpar-20240101-aaaaaaaa-t0001-c01", shared, session="train")
    held = _chunk("grpar-20240201-bbbbbbbb-t0001-c01", shared, session="held")

    split = mining.split_train_heldout(
        agent_id="a", chunks=(train, held), seed=1, ratio=0.5,
        drop_leaky_heldout=True)

    assert len(split.train_chunks) == 1
    assert split.held_out_chunks == ()
    assert any("dropped" in warning for warning in split.warnings)


def test_metrics_reward_combative_language():
    conciliatory = _chunk(
        "grpar-20240101-aaaaaaaa-t0001-c01",
        "Συμφωνώ, αναγνωρίζω το δίκιο σας, ωστόσο θα ήθελα να συζητήσουμε.",
        session="s1")
    combative = _chunk(
        "grpar-20240101-bbbbbbbb-t0001-c01",
        "Κατηγορώ την κυβέρνηση για ψέματα! Είναι ανίκανοι! Ντροπή!",
        session="s2")

    low = mining.compute_style_metrics("low", [conciliatory])
    high = mining.compute_style_metrics("high", [combative])

    assert high.raw["combative_register"] > low.raw["combative_register"]
    assert high.raw["emotional_temperature"] > low.raw["emotional_temperature"]


def test_calibration_produces_vector_scores_in_range():
    texts = [
        "Αξία και δημοκρατία, χωρίς αριθμούς.",
        "Αρθρο 5, νόμος 12%, στοιχεία και Eurostat.",
        "Οπως στην οικογένεια, παράδειγμα από το χωριό.",
        "Ενώ, καθώς, παρότι, μολονότι, μια μακρά περίοδος λόγου.",
        "Αισχρός, ντροπή, οργή! Σκάνδαλο!",
        "Συμφωνώ, ωστόσο από την άλλη, αν και, πιθανόν.",
    ]
    metrics = {
        f"agent{index}": mining.compute_style_metrics(
            f"agent{index}", [_chunk(
                f"grpar-20240101-{index:08x}-t0001-c01", text,
                session=f"s{index}")])
        for index, text in enumerate(texts)
    }
    calibration = mining.calibrate_style(metrics)

    for agent_id, row in metrics.items():
        vector = mining.score_style(row, calibration)
        assert all(1 <= getattr(vector, axis) <= 5
                   for axis in mining.AXES)


def test_anchor_uses_self_description_and_method():
    dossier = """## IDENTITY AND EVIDENCE

- Self-description present in the samples: he speaks as a teacher and citizen.

## RECURRING POSITIONS

- Public services should be universal and funded from general taxation.

## DELIBERATIVE METHOD

- Start from a concrete case and then cite the statute. Add the remedy.
"""

    anchor = mining.extract_persona_anchor(dossier)

    assert anchor.startswith("Role and lens: he speaks as a teacher")
    assert "Signature move: Start from a concrete case" in anchor
    assert anchor.count(".") <= 3


def test_anchor_falls_back_to_the_first_position_without_self_description():
    dossier = """## IDENTITY AND EVIDENCE

- Display name in the pack: Test Speaker.

## RECURRING POSITIONS

- Public services should be universal and funded from general taxation.

## DELIBERATIVE METHOD

- Start from a concrete case and then cite the statute.
"""

    anchor = mining.extract_persona_anchor(dossier)

    assert anchor.startswith("Core lens: Public services should be universal")
    assert "Signature move: Start from a concrete case" in anchor


def test_held_out_records_are_one_per_session_and_ordered():
    chunks = (_session_chunks("s1", count=2, text="Πρώτη ομιλία.")
              + _session_chunks("s2", count=1, text="Δεύτερη ομιλία."))
    split = mining.split_train_heldout(
        agent_id="a", chunks=chunks, seed=1, ratio=0.5)
    records = mining.held_out_records(split)

    assert len(records) == len(split.held_out_sessions) == 1
    record = records[0]
    assert record["agent_id"] == "a"
    assert record["sitting_date"] == "2024-01-01"
    assert record["topic_prompt"].startswith("Parliamentary debate:")
    expected = ("Πρώτη" if split.held_out_sessions[0] == "s1"
                else "Δεύτερη")
    assert expected in record["ground_truth_speech"]
    assert record["chunk_ids"]


def test_update_note_metadata_preserves_body_and_archive(tmp_path):
    note = tmp_path / "agent.md"
    note.write_text(
        "---\n"
        "type: agent-workflow-node\n"
        "agent_id: a\n"
        "title: Test\n"
        "---\n\n"
        "You are **Test Speaker**, speaking in the first person.\n\n"
        "---\n\n"
        "<details>\n<summary>Empirical Dossier (Archived)</summary>\n\n"
        "## IDENTITY AND EVIDENCE\n- old\n</details>\n",
        encoding="utf-8")
    chunks = _session_chunks("s1", count=2) + _session_chunks("s2", count=2)
    metrics = {
        f"agent{index}": mining.compute_style_metrics(
            f"agent{index}", [_chunk(
                f"grpar-20240101-{index:08x}-t0001-c01",
                "Αρθρο 5, 12%, νόμος. " * (index + 1),
                session=f"cal{index}")])
        for index in range(6)
    }
    calibration = mining.calibrate_style(metrics)
    profile = mining.mine_profile(
        agent_id="a", note_path=note, chunks=chunks,
        calibration=calibration, seed=1, ratio=0.5)

    text = mining.write_profile(note, profile, dry_run=True)
    parsed = mining.frontmatter.loads(text)

    assert "Empirical Dossier (Archived)" in parsed.content
    assert parsed.metadata["style_vector"]["combative_register"] in range(1, 6)
    assert parsed.metadata["mining_provenance"]["train_chunks"] > 0
    # dry-run must not touch the file
    assert "style_vector" not in note.read_text(encoding="utf-8").split(
        "---", 2)[1]


def test_write_profile_persists_metadata(tmp_path):
    note = tmp_path / "agent.md"
    note.write_text(
        "---\ntype: agent-workflow-node\nagent_id: a\n---\n\n"
        "You are **Test Speaker**, speaking in the first person.\n",
        encoding="utf-8")
    chunks = _session_chunks("s1", count=1) + _session_chunks("s2", count=1)
    metrics = {
        f"agent{index}": mining.compute_style_metrics(
            f"agent{index}", [_chunk(
                f"grpar-20240101-{index:08x}-t0001-c01",
                "Αρθρο 5, 12%, νόμος. " * (index + 1),
                session=f"cal{index}")])
        for index in range(6)
    }
    profile = mining.mine_profile(
        agent_id="a", note_path=note, chunks=chunks,
        calibration=mining.calibrate_style(metrics), seed=1, ratio=0.5)

    mining.write_profile(note, profile)
    parsed = mining.frontmatter.load(note)

    assert parsed.metadata["display_name"] == "Test Speaker"
    assert parsed.metadata["persona_anchor"]
    assert parsed.metadata["style_vector"]["deliberative_openness"] in range(1, 6)
    assert "You are **Test Speaker**" in parsed.content


def test_judge_disagreements_are_logged():
    from talos_src.core.agent.persona_prompt_compiler import StyleVector

    deterministic = StyleVector(
        combative_register=3, epistemic_grounding=3,
        figurative_concreteness=3, formality_syntax=3,
        emotional_temperature=3, deliberative_openness=3)
    judge = deterministic.model_copy(update={
        "combative_register": 5,
        "deliberative_openness": 1,
    })

    assert mining._judge_disagreements(deterministic, judge) == {
        "combative_register": 2,
        "deliberative_openness": 2,
    }


def test_cache_roundtrip(tmp_path):
    metrics = mining.compute_style_metrics("a", _session_chunks("s"))
    path = tmp_path / "metrics.json"
    cache = {"a": {
        "rag_mtime_ns": 1,
        "rag_size": 2,
        "seed": 7,
        "ratio": 0.2,
        "metrics": metrics.as_dict(),
    }}
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import mine_persona_vectors as cli

    cli._cache_save(path, 7, 0.2, cache)
    loaded = cli._cache_load(path, 7, 0.2)

    assert loaded["a"]["metrics"]["word_count"] == metrics.word_count
    assert cli._cache_load(path, 8, 0.2) == {}


def test_small_formulaic_overlap_is_not_treated_as_leakage():
    """Repeated slogans are expected; only near-duplicate coverage fails."""
    shared = "αυτο ειναι ενα κοινο συνθηματικο που επαναλαμβανεται"
    train_text = " ".join(f"train{i}" for i in range(80)) + " " + shared
    held_text = " ".join(f"held{i}" for i in range(80)) + " " + shared
    train = _chunk("grpar-20240101-aaaaaaaa-t0001-c01", train_text,
                   session="train")
    held = _chunk("grpar-20240201-bbbbbbbb-t0001-c01", held_text,
                  session="held")
    split = mining.SessionSplit(
        agent_id="a", seed=1, ratio=0.2,
        train_chunks=(train,), held_out_chunks=(held,),
        train_sessions=("train",), held_out_sessions=("held",))

    mining.assert_no_leakage(split)  # must not raise


def test_overlapping_chunks_are_merged_without_duplication():
    left = _chunk("grpar-20240101-aaaaaaaa-t0001-c01",
                  "a b c d e f g h i j k", session="s1", index=1)
    right = _chunk("grpar-20240101-aaaaaaaa-t0001-c02",
                   "f g h i j k l m n o p", session="s1", index=2)

    merged = mining._merge_speech_texts([left, right])

    assert merged == "a b c d e f g h i j k l m n o p"


def test_curated_uppercase_headings_build_an_anchor():
    body = """You speak as a curated persona.

THEORETICAL ANCHOR
Popular sovereignty. A decision is legitimate only if the people can author it.

CORE POSITION
- The divide is the many against the few.

REPERTOIRE
Constitutional articles, parliamentary procedure, burden of proof.
"""
    anchor = mining.extract_persona_anchor(body)

    assert anchor.startswith("Core lens: Popular sovereignty")
    assert "Signature move: Constitutional articles" in anchor


def test_fallback_dossier_gets_a_generic_anchor_not_the_simulation_header():
    dossier = """## SIMULATION

This is a simulated research persona.

## IDENTITY AND EVIDENCE

- Recorded name: Christos Boukoros.
- Plenary speeches sampled: 779 across 270 sittings.

## RECURRING POSITIONS

The evidence pack did not support automated position extraction. Use only the retrieved passages.

## DELIBERATIVE METHOD

Argue from the retrieved parliamentary passages. Put the burden of proof on the proposal.

## STYLE RULES

- Keep replies to 2-4 short paragraphs.
"""

    anchor = mining.extract_persona_anchor(
        dossier, display_name="Christos Boukoros")

    assert "SIMULATION" not in anchor
    assert anchor.startswith("Role and lens: Christos Boukoros")
    assert "Signature move: Argue from the retrieved" in anchor
