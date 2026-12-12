"""Policy-entity query distillation for RAG retrieval."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.rag.query import (  # noqa: E402
    distill_policy_query,
    policy_terms,
)
from talos_src.core.rag.schemas import RetrievalContext  # noqa: E402
from talos_src.core.rag.trace import trace_for  # noqa: E402

QUESTION = (
    "Κύριε Πρόεδρε, παρουσιάσατε το πρόγραμμά σας. Στη ΔΕΘ μας είχατε "
    "παρουσιάσει ένα πρόγραμμα ετήσιου κόστους 5,5 δις. Από τότε έχετε "
    "προσθέσει ακόμη 15 μέτρα ελάφρυνσης. Θα ρωτήσω πόσο δύσκολο θα ήταν "
    "να κάνετε μια πραγματικά αναλυτική κοστολόγηση, μέτρο-μέτρο. Στην "
    "ταβέρνα πάει κανείς και ο λογαριασμός πρέπει να έχει δίπλα το φαγητό "
    "και το κόστος. Υπάρχει κι άλλος ταβερνιάρης που σου λέει ένα ποσό στα "
    "αυτιά φεύγοντας.")


def test_metaphor_heavy_question_yields_policy_query():
    terms = policy_terms(QUESTION)
    assert "αναλυτική κοστολόγηση" in terms
    assert "μέτρα ελάφρυνσης" in terms
    assert "πρόγραμμα" in terms
    query = distill_policy_query(QUESTION)
    assert "αναλυτική κοστολόγηση" in query
    assert "5,5 δις" in query
    for metaphor in ("ταβέρνα", "λογαριασμός", "φαγητό", "αυτιά",
                     "ταβερνιάρης"):
        assert metaphor not in query


def test_clean_policy_question_keeps_its_mechanisms():
    query = distill_policy_query(
        "Ποια είναι η θέση σας για την αύξηση του κατώτατου μισθού, "
        "τη 13η σύνταξη και τη φορολόγηση των υπερκερδών;")
    assert "κατώτατος μισθός" in query
    assert "13η σύνταξη" in query
    assert "φορολόγηση υπερκερδών" in query


def test_blank_query_stays_blank():
    assert distill_policy_query("") == ""
    assert distill_policy_query("   ") == ""


def test_trace_keeps_raw_and_distilled_queries_separate():
    context = RetrievalContext(
        agent_id="a", query="raw question", retrieval_query="clean query")
    trace = trace_for(context, via="automatic")
    assert trace["query"] == "raw question"
    assert trace["retrieval_query"] == "clean query"
