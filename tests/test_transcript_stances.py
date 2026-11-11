"""Parliamentary transcript → validated persona memory chunks.

The transcript is the source of truth for what a persona believes; the
distiller only reformats passages it is given. These tests pin the parsing
boundaries, the JSON contract, and the chunk provenance, with the provider
call injected so no network is involved.
"""

import sys
from pathlib import Path

import pytest
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.rag.transcript_stances import (  # noqa: E402
    SpeechBlock,
    StanceExtractionError,
    distill_passages,
    extract_stances,
    parse_speeches,
    split_passages,
    substantive,
)

SAMPLE = """=== Τοποθετήσεις ομιλητή: ΖΩΗ ΚΩΝΣΤΑΝΤΟΠΟΥΛΟΥ (Βρέθηκαν: 3) ===

[1] Κυρίες και κύριοι, η σημερινή συζήτηση αφορά την κοινωνική πρόταση μομφής. Η δημοκρατία δεν είναι διακοσμητικό στοιχείο της ολιγαρχίας. Οι πολίτες απαιτούν λογοδοσία και διαφάνεια. Απαιτούν να μάθουν ποιοι αποφασίζουν, ποιοι πληρώνουν και ποιοι προστατεύονται.

[2] Επιστρέψτε.

[3] Το «όχι» του 2015 παραμένει ανοιχτή πληγή. Καμία κυβέρνηση δεν έχει δικαίωμα να καταπατά την ετυμηγορία του λαού. Απαιτούμε δημοψήφισμα για κάθε απόφαση που μεταβιβάζει κυριαρχία.
"""


def _complete_returning(payload):
    calls = []

    def complete(system, user):
        calls.append((system, user))
        return payload

    complete.calls = calls
    return complete


def test_parse_speeches_reads_every_numbered_block():
    blocks = parse_speeches(SAMPLE)
    assert [block.index for block in blocks] == [1, 2, 3]
    assert blocks[0].text.startswith("Κυρίες και κύριοι")
    assert blocks[1].text == "Επιστρέψτε."


def test_parse_speeches_refuses_a_file_without_blocks():
    with pytest.raises(StanceExtractionError, match="numbered speech"):
        parse_speeches("just a header\nwith no numbered speeches")


def test_substantive_drops_interjections():
    blocks = substantive(parse_speeches(SAMPLE), min_chars=100)
    assert [block.index for block in blocks] == [1, 3]


def test_split_passages_cuts_at_sentence_boundaries_under_the_limit():
    block = SpeechBlock(index=1, text=(
        "Πρώτη πρόταση με αρκετό κείμενο. Δεύτερη πρόταση που επίσης έχει "
        "νόημα. Τρίτη πρόταση. Τέταρτη πρόταση με περιεχόμενο."))
    passages = split_passages(block, max_chars=60)
    assert passages
    assert all(len(passage) <= 60 for passage in passages)
    assert all(passage.endswith((".", "!", ";")) for passage in passages)
    assert "Τρίτη πρόταση." in " ".join(passages)


def test_distill_accepts_fenced_json_and_builds_provenance():
    payload = """```json
[
  {"topic": "Rule of law", "stance": "demands",
   "text": "The government must be held accountable for the cover-up."},
  {"topic": "Popular sovereignty", "stance": "defends",
   "text": "The 2015 referendum result cannot be overturned."}
]
```"""
    complete = _complete_returning(payload)

    chunks = distill_passages(
        ["Η κυβέρνηση οφείλει λογοδοσία. Το δημοψήφισμα του 2015 είναι δεσμευτικό."],
        agent_id="zoe_konstantopoulou_agent", complete=complete,
        source="test_konstantopoulu.txt", sitting_date="2025-03-07",
        political_party="Course of Freedom", chunk_prefix="zoe")

    assert [chunk.chunk_id for chunk in chunks] == ["zoe-01-01", "zoe-01-02"]
    assert all(chunk.agent_id == "zoe_konstantopoulou_agent" for chunk in chunks)
    assert chunks[0].topic == "Rule of law"
    assert chunks[0].metadata == {
        "source": "test_konstantopoulu.txt", "sitting_date": "2025-03-07",
        "political_party": "Course of Freedom"}
    assert len(complete.calls) == 1
    assert "ΠΑΡΑΘΕΜΑ" in complete.calls[0][1] or "PASSAGE" in complete.calls[0][1]


def test_distill_skips_duplicate_statements():
    payload = """[
  {"topic": "Democracy", "stance": "defends", "text": "Democracy before the euro."},
  {"topic": "Democracy", "stance": "defends", "text": "Democracy before the euro."}
]"""
    chunks = distill_passages(
        ["Δημοκρατία πριν από το ευρώ."], agent_id="zoe",
        complete=_complete_returning(payload), source="s.txt",
        chunk_prefix="zoe")
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "zoe-01-01"


def test_distill_rejects_a_reply_that_is_not_a_json_array():
    with pytest.raises(StanceExtractionError, match="JSON array"):
        distill_passages(
            ["κείμενο"], agent_id="zoe",
            complete=_complete_returning("I could not do that."),
            source="s.txt", chunk_prefix="zoe")


def test_distill_rejects_items_missing_required_fields():
    with pytest.raises(StanceExtractionError, match="topic"):
        distill_passages(
            ["κείμενο"], agent_id="zoe",
            complete=_complete_returning('[{"stance": "for", "text": "x"}]'),
            source="s.txt", chunk_prefix="zoe")


def test_extract_stances_reads_a_file_and_skips_interjections(tmp_path):
    path = tmp_path / "speeches.txt"
    path.write_text(SAMPLE, encoding="utf-8")
    payload = """[
  {"topic": "Accountability", "stance": "demands",
   "text": "Power must answer to the people."}
]"""
    complete = _complete_returning(payload)

    chunks = extract_stances(
        path, agent_id="zoe", complete=complete, chunk_prefix="zoe",
        min_chars=100, sitting_date="2025-03-07")

    assert [chunk.chunk_id for chunk in chunks] == ["zoe-01-01", "zoe-02-01"]
    assert all("Επιστρέψτε" not in call[1] for call in complete.calls)
    assert chunks[0].metadata["source"] == "speeches.txt"


def test_the_extraction_cli_help_bootstraps():
    import subprocess

    result = subprocess.run(
        [sys.executable, "scripts/rag_extract_stances.py", "--help"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60)

    assert result.returncode == 0, result.stderr
    assert "--agent-id" in result.stdout
    assert "--output" in result.stdout
