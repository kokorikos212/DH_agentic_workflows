"""Policy-mechanism recall (`Mech_F1`) for Greek deliberation turns.

Cosine similarity rewards rhetorical and ideological alignment even when the
agent never names the concrete instruments in the ground-truth turn.  This
module scores overlap between the generated text and a turn's curated
``expected_policy_anchors`` (for example ``13η σύνταξη`` or
``φορολόγηση υπερκερδών``) with accent-folded, lightly stemmed matching.

``Mech_F1`` treats the expected anchors as the ground-truth mechanism set and
the policy terms recognised in the generated text as the predicted set:

    precision = matched / |generated policy terms|
    recall    = matched / |expected anchors|
    F1        = 2 * precision * recall / (precision + recall)

An anchor also counts as matched when its full phrase appears in the text even
if the lexicon did not extract it, so a paraphrased but explicit instrument is
never lost to extractor coverage.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

from ...rag.query import policy_terms

_GREEK = re.compile(r"[Α-Ωα-ωΆ-Ώά-ώΪΫϊϋΐΰ]")
_TOKEN = re.compile(r"[A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+")

_STOPWORDS = frozenset("""
και να το η ο οι τα των την της του σε με για που πως ως από αλλά ή αν όταν
είναι είναι ήταν θα δεν μην σας μας μου σου τι ποιος ποια πόσο πώς γιατί
επειδή λοιπόν τώρα σήμερα κύριε πρόεδρε συνάδελφοι ευχαριστώ παρακαλώ
μάλιστα δηλαδή όμως επίσης μόνο πολύ πιο αυτό αυτά εκείνο εδώ εκεί πριν
μετά μέχρι κατά μεταξύ χωρίς υπό πάνω κάτω μέσα έξω
""".split())

_SUFFIXES = (
    "οτητεσ", "οτητα", "ματοσ", "ματα", "ουμε", "ουν", "ουσ", "εισ", "εσ",
    "ων", "ου", "ησ", "ασ", "οι", "αι", "οσ", "ο", "η", "α", "ι", "σ", "ύ",
)


def _fold(text: str) -> str:
    value = unicodedata.normalize("NFD", str(text or ""))
    value = "".join(char for char in value if not unicodedata.combining(char))
    return value.replace("ς", "σ").casefold()


def _tokens(text: str) -> List[str]:
    return [token for token in _TOKEN.findall(_fold(text)) if token]


def _stem(token: str) -> str:
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _anchor_tokens(anchor: str) -> List[str]:
    return [_stem(token) for token in _tokens(anchor)
            if token not in _STOPWORDS]


def _anchor_present(generated_folded: str, anchor: str) -> bool:
    folded = _fold(anchor).strip()
    if not folded:
        return False
    if re.search(rf"(?<![\w]){re.escape(folded)}(?![\w])", generated_folded):
        return True
    wanted = _anchor_tokens(anchor)
    if not wanted:
        return False
    generated = {_stem(token) for token in _tokens(generated_folded)}
    return all(token in generated for token in wanted)


def mech_f1(generated: str,
            expected_anchors: Sequence[str]) -> Dict[str, Any]:
    """Return Mech_F1 and its components for one generated turn."""
    anchors = [str(anchor).strip() for anchor in expected_anchors
               if str(anchor).strip()]
    if not anchors:
        return {"f1": None, "precision": None, "recall": None,
                "matched": [], "expected": [], "generated_terms": []}

    folded_generated = " ".join(_fold(generated).split())
    expected = list(dict.fromkeys(_fold(anchor) for anchor in anchors))
    matched: Set[str] = set()
    canonical: Dict[str, str] = {}
    for anchor in anchors:
        key = _fold(anchor)
        if key not in canonical:
            canonical[key] = anchor
        if _anchor_present(folded_generated, anchor):
            matched.add(key)

    generated_terms = {_fold(term) for term in policy_terms(generated)}
    # An explicit anchor phrase found in the text is part of the predicted
    # set even when the lexicon does not list that exact surface form.
    generated_terms |= matched
    if not generated_terms:
        generated_terms = set(matched)

    hits = expected and matched
    precision = (len(hits) / len(generated_terms)) if generated_terms else 0.0
    recall = (len(hits) / len(expected)) if expected else 0.0
    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "matched": [canonical[key] for key in sorted(matched)],
        "expected": anchors,
        "generated_terms": sorted(policy_terms(generated)),
    }


__all__ = ["mech_f1"]
