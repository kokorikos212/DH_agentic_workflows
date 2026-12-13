"""Dense RAG query fidelity, current-turn isolation and chunk boundaries.

The probe audit showed three distinct failures: the dense bge-m3 query was
being keyword-distilled and accent-folded, a multi-turn caller concatenated
the previous full turn into the embedding query, and the corpus exporter
started overlapping chunks mid-word.  These tests pin the corrected
behaviour at the gate, the exporter and the sentence-aware chunker.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.parliament.corpus.export import (  # noqa: E402
    _split_long_text,
)
from talos_src.core.rag.chunking import (  # noqa: E402
    chunk_text,
    sanitize_and_chunk_text,
    split_context_prefix,
    starts_mid_word,
)
from talos_src.core.rag.service import consult  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402

Q09 = (
    "Ας υποθέσουμε ότι εφαρμόζετε αύριο την πρότασή σας για δημόσια bad "
    "bank («Οδυσσέας»). Ποιος θα καλύψει την κεφαλαιακή τρύπα των τραπεζών "
    "χωρίς νέο μνημόνιο;")
Q10 = (
    "Μα οι τράπεζες και οι δανειστές θα το απορρίψουν αμέσως αυτό ως "
    "μονομερή ενέργεια. Ποιο είναι το πρακτικό σας εργαλείο πίεσης;")
ACCENTED = (
    "Γιατί υποστηρίζετε ότι το Χρηματιστήριο Ενέργειας και οι επιδοτήσεις "
    "ρεύματος αναδιανέμουν πλούτο προς τους ολιγάρχες;")


class _CapturingStore:
    def __init__(self) -> None:
        self.queries = []

    def count(self, agent_id: str = "") -> int:
        return 1

    def search(self, query: str, **kwargs):
        self.queries.append(query)
        return []


def _install_store(monkeypatch) -> _CapturingStore:
    store = _CapturingStore()
    monkeypatch.setattr(
        "talos_src.core.rag.service.agent_store_path",
        lambda user_id, agent_id: Path("/tmp/fake-store"))
    monkeypatch.setattr(
        "talos_src.core.rag.service.get_store", lambda path: store)
    return store


def test_accented_greek_query_reaches_the_embedding_verbatim(monkeypatch):
    store = _install_store(monkeypatch)

    context = consult(
        user_id="alice", agent_id="varoufakis", query=ACCENTED,
        settings=RagSettings())

    assert store.queries == [ACCENTED]
    assert context.retrieval_query == ACCENTED
    assert context.query == ACCENTED
    assert "Ενέργειας" in store.queries[0]
    assert "επιδοτήσεις" in store.queries[0]


def test_a_second_turn_embeds_only_the_current_turn(monkeypatch):
    store = _install_store(monkeypatch)

    context = consult(
        user_id="alice", agent_id="varoufakis", query=Q10,
        history=[{"role": "user", "content": Q09},
                 {"role": "assistant", "content": "Η απάντηση στην Q09."}],
        settings=RagSettings())

    retrieval = store.queries[0]
    # The current turn stays verbatim; the prior turn is not concatenated.
    assert retrieval.endswith(Q10)
    assert Q09 not in retrieval
    # The demonstrative «αυτό» is resolved with a compact topic anchor.
    assert retrieval.startswith("[Θέμα:")
    assert context.query_coref_applied is True
    assert context.topic_anchor
    assert "τραπεζ" in context.topic_anchor.casefold()
    assert "Οδυσσέας" in context.topic_anchor
    assert context.query == Q10
    assert context.retrieval_query == retrieval


def _bare(token: str) -> str:
    return token.strip(".,;:·…!?»«\"'()[]")


def test_chunker_starts_and_ends_on_whole_words():
    sentence = ("Η δημόσια τράπεζα διαχειρίζεται τα κόκκινα δάνεια με "
                "διαφάνεια και λογοδοσία προς τους πολίτες. ")
    text = sentence * 40
    words = {_bare(token) for token in text.split()}
    chunks = chunk_text(text, target_words=40, overlap_words=12,
                        min_words=10, max_words=80)
    assert chunks
    for chunk in chunks:
        first = _bare(chunk.text.split()[0])
        last = _bare(chunk.text.split()[-1])
        assert first in words
        assert last in words
        assert not chunk.text.startswith(" ")


def test_export_overlap_never_starts_mid_word():
    sentence = ("Η κεφαλαιακή τρύπα των τραπεζών δεν καλύπτεται με νέο "
                "μνημόνιο αλλά με δημόσιο μηχανισμό διαφάνειας. ")
    text = sentence * 30
    chunks = _split_long_text(text, max_chars=400, overlap=120)
    assert len(chunks) > 1
    words = {_bare(token) for token in text.split()}
    for chunk, _start, _end in chunks:
        assert _bare(chunk.split()[0]) in words
        assert _bare(chunk.split()[-1]) in words


@pytest.mark.parametrize(
    "fragment", ["μεία", "ιδήποτε", "κο", "α", "υχώς", "ην"])
def test_sanitize_and_chunk_text_drops_a_partial_leading_fragment(fragment):
    noisy = (f"[Speaker: test_agent | Date: 2020-01-01] {fragment} που η "
             "κυβέρνηση απέτυχε. Η επόμενη πρόταση είναι καθαρή.")
    chunks = sanitize_and_chunk_text(
        noisy, target_words=40, overlap_words=0, min_words=0, max_words=80)

    assert len(chunks) == 1
    _prefix, body = split_context_prefix(chunks[0].text)
    assert body == "Η επόμενη πρόταση είναι καθαρή."
    assert not starts_mid_word(body)
    assert chunks[0].text.startswith(
        "[Speaker: test_agent | Date: 2020-01-01] ")


def test_sanitize_and_chunk_text_leaves_clean_greek_untouched():
    clean = ("[Speaker: test_agent] Η κυβέρνηση απέτυχε. "
             "Η αντιπολίτευση απάντησε.")
    chunks = sanitize_and_chunk_text(
        clean, target_words=40, overlap_words=0, min_words=0, max_words=80)

    assert len(chunks) == 1
    assert chunks[0].text == clean


def test_sanitize_and_chunk_text_does_not_repair_lowercase_fixtures():
    text = "word0 word1 word2 word3."
    chunks = sanitize_and_chunk_text(
        text, target_words=40, overlap_words=0, min_words=0, max_words=80)

    assert len(chunks) == 1
    assert chunks[0].text == text
