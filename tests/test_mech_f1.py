"""Policy-mechanism recall (Mech_F1)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.parliament.personas.mech import mech_f1  # noqa: E402

ANCHORS = (
    "αναλυτική κοστολόγηση",
    "αύξηση μισθών",
    "13η σύνταξη",
    "φορολόγηση υπερκερδών",
    "προστασία πρώτης κατοικίας",
)


def test_ground_truth_mechanisms_score_positive():
    text = (
        "Δώσαμε αναλυτική κοστολόγηση. Να αυξήσουμε τους μισθούς στους "
        "δημοσίους υπαλλήλους και να δώσουμε τη 13η σύνταξη. Έσοδα από "
        "την φορολόγηση των υπερκερδών. Θα κοστίσει στα funds που δεν θα "
        "πάρουν τα σπίτια των ανθρώπων.")
    result = mech_f1(text, ANCHORS)
    assert result["f1"] > 0.5
    assert "13η σύνταξη" in result["matched"]
    assert "αναλυτική κοστολόγηση" in result["matched"]
    assert "αύξηση μισθών" in result["matched"]


def test_abstract_closing_scores_zero_mechanisms():
    result = mech_f1(
        "Η διαφάνεια δεν είναι διαπραγματεύσιμη, αλλά θεμελιώδης αρχή "
        "διακυβέρνησης.", ANCHORS)
    assert result["f1"] == 0.0
    assert result["matched"] == []


def test_no_expected_anchors_is_not_scored():
    result = mech_f1("Κείμενο.", ())
    assert result["f1"] is None
