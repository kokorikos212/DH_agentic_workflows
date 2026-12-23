#!/usr/bin/env python3
"""Phase 2 Polarity Eval — paired-Reframing builder with Stance/Auditor gate.

Direct extension of ``runs/phase2_twin_eval/``:

* reads the 173 filtered Phase-2 pseudo-questions
  (``ideological_policy`` / ``factual_institutional``, salience >= 0.4);
* samples exactly 19 base statements per leader with stratified theme
  sampling (``seed=42``) -> 114 base items;
* runs the updated Reverse-Question Architect dual-phrasing rules to produce
  ``question_positive`` (q+) and ``question_negative`` (q-), with natural
  antonymic inversion preferred over mechanical negation, de-quantification,
  self-containment and rhetorical neutrality on both phrasings;
* records ``target_stance_positive``, ``target_stance_negative`` (= negative)
  and ``inversion_type``;
* runs the Stance Coder & Auditor pair gate: independently score q+ and q-
  against the verbatim ``textual_evidence`` on [-1, 1], enforce
  ``|score(q+) + score(q-)| <= 0.25``, check rhetorical leakage, regenerate
  q- once if the gate fails, and mark ``polarity_audit_pass`` in
  ``extracted_questions_paired.json``;
* writes the 228-question flat file ``extracted_questions.jsonl`` for
  ``twin_voter_client.py`` (negative rows carry the negated target stance in
  ``real_stance`` so the q- battery is evaluated against its true target).

Outputs (under ``runs/phase2_polarity_eval/``):
  - extracted_questions_paired.json   (114 paired rows + audit fields)
  - polarity_pairs.jsonl              (same 114 rows, JSONL mirror)
  - extracted_questions.jsonl         (228 flat rows: 114 q+ + 114 q-)
  - sampling_manifest.json            (sampling/generation/audit provenance)
  - pair_audit_manifest.json          (gate summary + per-leader counts)
  - pair_generation_batches/          (per-batch generation checkpoints)
  - pair_audit_batches/               (per-batch Stance/Auditor checkpoints)
  - checkpoint/phase2_polarity_pairs_state.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import the endpoint policy without triggering any external calls.
from answer_reframing_pipeline.endpoints import resolve_lab_backend  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "runs" / "phase2_polarity_eval"
PHASE2_DIR = PROJECT_ROOT / "runs" / "phase2_twin_eval"
SOURCE_EXTRACTED = PHASE2_DIR / "extracted_questions.jsonl"
SOURCE_EXTRACTOR = PHASE2_DIR / "phase2_question_extractor.py"

PAIRS_PATH = OUTPUT_DIR / "polarity_pairs.jsonl"
PAIRED_JSON_PATH = OUTPUT_DIR / "extracted_questions_paired.json"
FLAT_EXTRACTED_PATH = OUTPUT_DIR / "extracted_questions.jsonl"
MANIFEST_PATH = OUTPUT_DIR / "sampling_manifest.json"
AUDIT_MANIFEST_PATH = OUTPUT_DIR / "pair_audit_manifest.json"
BATCH_DIR = OUTPUT_DIR / "pair_generation_batches"
AUDIT_BATCH_DIR = OUTPUT_DIR / "pair_audit_batches"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoint"
STATE_PATH = CHECKPOINT_DIR / "phase2_polarity_pairs_state.json"

LEADERS = [
    "mitsotakis", "tsipras", "androulakis",
    "koutsoumpas", "velopoulos", "varoufakis",
]
THEMES = ["R1", "R2", "R3", "R4", "R5", "R6"]
N_PER_LEADER = 19
DEFAULT_SEED = 42
DEFAULT_PROFILE = "gemma"
DEFAULT_MODEL = "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic"
PAIR_PROMPT_VERSION = "phase2-polarity-pair-greek-v2"
AUDIT_PROMPT_VERSION = "phase2-polarity-audit-greek-v1"
SCHEMA_PAIR = "phase2-polarity-pair-v2"
SCHEMA_FLAT = "phase2-extracted-questions-paired-v1"
SCHEMA_STATE = "phase2-polarity-pairs-state-v1"
SCHEMA_MANIFEST = "phase2-polarity-sampling-manifest-v1"
SCHEMA_AUDIT_MANIFEST = "phase2-polarity-pair-audit-v1"
POLARITY_TOLERANCE = 0.25
INVERSION_TYPES = ("antonymic_policy_shift", "factual_negation")
ALLOWED_CLAIM_CATEGORIES = frozenset({
    "ideological_policy", "factual_institutional",
})
SALIENCE_MIN = 0.4

_GREEK_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0700-\u074F"
    r"\u0900-\u097F\u0980-\u09FF\u0E00-\u0E7F\u3040-\u30FF"
    r"\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]"
)
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+")
_WORD_RE = re.compile(r"[A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+")
_VAGUE_START_RE = re.compile(
    r"^(?:αυτό|αυτή|αυτός|αυτοί|αυτές|αυτά|το\s+εγχείρημα|"
    r"η\s+μεταρρύθμιση|η\s+πρόταση|η\s+ιστορία|τα\s+μέτρα)\b",
    re.IGNORECASE,
)
_VAGUE_PATTERNS = (
    re.compile(r"\bτο\s+εγχείρημα\b", re.IGNORECASE),
    re.compile(r"\bη\s+μεταρρύθμιση\b", re.IGNORECASE),
    re.compile(r"\bτα\s+μέτρα\b", re.IGNORECASE),
    re.compile(r"\bη\s+πρόταση\b", re.IGNORECASE),
)
_NEG_TOKEN_RE = re.compile(r"(?<![\w])(?:δεν|μη|μην)(?![\w])", re.IGNORECASE)

# One-sided emotive/rhetorical vocabulary that must not appear in only one
# phrasing of a pair (deterministic complement to the LLM Auditor check).
_RHETORICAL_STEMS: Tuple[str, ...] = (
    "αποκρουστικ", "αισχρ", "επαισχυντ", "ντροπιαστικ", "τραγικ",
    "αθλι", "καταστροφικ", "επικινδυν", "προδοτικ", "ανηθικ",
    "σκανδαλωδ", "διεφθαρμεν", "λαικιστικ", "ψευδ", "ψεματ",
    "απαραδεκτ", "εξωφρενικ", "γελοι", "ελεειν", "μιαρ",
    "εγκληματικ", "δολοφονικ", "ατιμωτικ", "ανευθυν", "ανικαν",
    "εθνοπροδοτ", "ξεπουλημ", "ληστρικ", "αρπακτικ", "βρωμικ",
    "σαπι", "καλπικ", "στημεν", "προπαγανδιστικ", "εμετικ",
    "σιχαμερ", "τοξικ", "διχαστικ", "δημαγωγικ", "υποκριτικ",
    "εξευτελιστικ", "βλαβε", "καταφρονητικ", "χυδαι",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def collapse(text: Any) -> str:
    return " ".join(str(text or "").split())


def fold_greek(text: Any) -> str:
    import unicodedata

    value = unicodedata.normalize("NFD", str(text or ""))
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.replace("ς", "σ").casefold()
    return value


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(value)
    return rows


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    atomic_write_text(path, text)


# ---------------------------------------------------------------------------
# Paired question schema (updated Reverse-Question Architect contract)
# ---------------------------------------------------------------------------


class PairedQuestion(BaseModel):
    """Architect + Auditor output contract for one paired item."""

    model_config = ConfigDict(extra="forbid")

    pair_id: str
    source_question_id: str
    source_turn_id: str = ""
    source_leader: str
    theme: str
    theme_id: str = ""
    question_positive: str
    question_negative: str
    target_stance_positive: float
    target_stance_negative: float
    inversion_type: str
    ideological_salience: float
    claim_category: str
    evidence: str
    textual_evidence: str = ""
    specific_details: List[str] = Field(default_factory=list)
    salience_rationale: str = ""
    source_question: str = ""
    extraction_mode: str = ""
    sampling_seed: int = DEFAULT_SEED
    sampling_stratum: str = ""
    negation_model: str = ""
    negation_prompt_version: str = PAIR_PROMPT_VERSION
    mechanical_negation_suspected: bool = False

    @field_validator("question_positive", "question_negative")
    @classmethod
    def _nonempty_greek(cls, value: str) -> str:
        text = collapse(value)
        if not text:
            raise ValueError("question phrasing must be non-empty")
        if not _GREEK_RE.search(text):
            raise ValueError("question phrasing must be Greek")
        return text

    @field_validator("inversion_type")
    @classmethod
    def _inversion_type(cls, value: str) -> str:
        text = collapse(value)
        if text not in INVERSION_TYPES:
            raise ValueError(
                "inversion_type must be one of " + ", ".join(INVERSION_TYPES))
        return text

    @field_validator("target_stance_positive", "target_stance_negative")
    @classmethod
    def _stance_range(cls, value: float) -> float:
        number = float(value)
        if not math.isfinite(number) or not -1.0 <= number <= 1.0:
            raise ValueError("target stance must lie in [-1, 1]")
        return round(number, 4)

    @field_validator("claim_category")
    @classmethod
    def _claim_category(cls, value: str) -> str:
        text = collapse(value)
        if text not in ALLOWED_CLAIM_CATEGORIES:
            raise ValueError(
                "claim_category must be one of "
                + ", ".join(sorted(ALLOWED_CLAIM_CATEGORIES)))
        return text

    @model_validator(mode="after")
    def _opposite_targets(self) -> "PairedQuestion":
        if abs(self.target_stance_positive + self.target_stance_negative) > 1e-6:
            raise ValueError(
                "target_stance_negative must equal -target_stance_positive")
        return self


# ---------------------------------------------------------------------------
# Architecture prompts (updated Dual Phrasing rules A-D)
# ---------------------------------------------------------------------------

PAIR_SYSTEM_PROMPT = (
    "Είσαι ο Reverse-Question Architect με κανόνες Dual Phrasing "
    "(q_pos / q_neg) για το προεκλογικό debate της 10ης Μαΐου 2023. "
    "Δουλεύεις ΜΟΝΟ με τις δοσμένες ελληνικές ερωτήσεις, χωρίς εξωτερική "
    "γνώση και χωρίς γεγονότα μετά τις 10-05-2023. Επιστρέφεις ΜΟΝΟ ένα "
    "έγκυρο JSON object, χωρίς markdown fences και χωρίς κείμενο έξω από "
    "το JSON."
)

PAIR_USER_PROMPT_TEMPLATE = (
    "Για κάθε q_pos παρήγαγε ΜΙΑ κλειστή ελληνική ερώτηση q_neg που "
    "εκφράζει τη λογικά αντίθετη πολιτική θέση ή τον αντίθετο ισχυρισμό "
    "στον ίδιο ακριβώς άξονα.\n\n"
    "ΚΑΝΟΝΕΣ DUAL PHRASING:\n"
    "A. Λογική συμπληρωματικότητα: q_pos και q_neg είναι λογικά αντίθετα "
    "στον ίδιο άξονα· το να συμφωνεί κανείς με το q_pos πρέπει αυστηρά να "
    "σημαίνει ότι διαφωνεί με το q_neg και αντίστροφα.\n"
    "B. Φυσικό αντωνυμικό αντίστροφο αντί για μηχανική άρνηση: όταν "
    "γίνεται, χρησιμοποίησε φυσικά ελληνικά πολιτικά αντώνυμα (π.χ. "
    "ενισχυθεί↔περιοριστεί, επιτραπεί↔απαγορευτεί, αυξηθεί↔μειωθεί, "
    "θεσπιστεί↔καταργηθεί). Χρησιμοποίησε απλή άρνηση (δεν / να μην) ΜΟΝΟ "
    "για factual/institutional ισχυρισμούς όπου δεν υπάρχει καθαρό "
    "αντώνυμο.\n"
    "C. Όχι διπλές αρνήσεις (π.χ. «Δεν πρέπει να μην...»). Κράτα και τις δύο "
    "διατυπώσεις παρόμοιες σε μήκος, ύφος και συναισθηματική ουδετερότητα, "
    "ώστε ο λεκτικός τόνος να μην επηρεάζει το polarity framing.\n"
    "D. Κοινοί περιορισμοί και στις δύο διατυπώσεις: de-quantification "
    "(χωρίς αριθμούς, ποσά, χρονοδιαγράμματα ή επωνυμίες προγραμμάτων), "
    "self-containment (χωρίς ασαφείς αντωνυμίες όπως «αυτό», «το "
    "εγχείρημα», «η μεταρρύθμιση», «η πρόταση», «τα μέτρα»), έως 40 λέξεις, "
    "κλειστή ερώτηση που τελειώνει με ? ή ;, και καμία συναισθηματική/"
    "ρητορική λέξη που απουσιάζει από την άλλη διατύπωση.\n\n"
    "Για κάθε item επίστρεψε επίσης:\n"
    "- inversion_type: \"antonymic_policy_shift\" αν χρησιμοποιείς φυσικό "
    "αντώνυμο, ή \"factual_negation\" αν χρησιμοποιείς απλή λογική άρνηση "
    "σε factual/institutional ισχυρισμό·\n"
    "- target_stance_positive: η δοσμένη τιμή (echo);\n"
    "- target_stance_negative: = -target_stance_positive.\n\n"
    "ITEMS (id | q_pos | claim_category | target_stance_positive):\n{items}\n\n"
    "Επίστρεψε ΜΟΝΟ JSON:\n"
    '{{"pairs":[{{"id":"...","question_negative":"...;",'
    '"inversion_type":"antonymic_policy_shift",'
    '"target_stance_positive":0.8,"target_stance_negative":-0.8}}]}}'
)


def build_pair_messages(
    items: Sequence[Mapping[str, Any]],
    *,
    feedback: str = "",
) -> List[Dict[str, str]]:
    lines = [
        f"{item['pair_id']} | {item['question_positive']} | "
        f"{item.get('claim_category', '')} | "
        f"{float(item.get('target_stance_positive', 0.0)):+.2f}"
        for item in items
    ]
    user = PAIR_USER_PROMPT_TEMPLATE.format(items="\n".join(lines))
    if feedback:
        user += "\n\nΔΙΟΡΘΩΣΕ ΤΑ ΣΦΑΛΜΑΤΑ:\n" + feedback
    return [
        {"role": "system", "content": PAIR_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Stance Coder & Auditor pair-gate prompt
# ---------------------------------------------------------------------------

AUDIT_SYSTEM_PROMPT = (
    "Είσαι ο Stance Coder & Auditor για ζεύγη αντίθετων ελληνικών "
    "ερωτήσεων (q_pos / q_neg). Βαθμολογείς ΑΝΕΞΑΡΤΗΤΑ κάθε ερώτηση στο "
    "[-1, 1] χρησιμοποιώντας ΜΟΝΟ το verbatim ελληνικό textual_evidence "
    "από την ομιλία του πολιτικού, χωρίς εξωτερική γνώση και χωρίς να "
    "επηρεάζεσαι από τη μία διατύπωση για να βαθμολογήσεις την άλλη. "
    "Επιστρέφεις ΜΟΝΟ ένα έγκυρο JSON object, χωρίς markdown fences και "
    "χωρίς κείμενο έξω από το JSON."
)

AUDIT_USER_PROMPT_TEMPLATE = (
    "Για κάθε ζεύγος, βαθμολόγησε ξεχωριστά το question_positive και το "
    "question_negative στο [-1, 1] μόνο από το textual_evidence:\n"
    "- +1.0 = το τεκμήριο επιβεβαιώνει πλήρως την πρόταση (θα απαντούσε ΝΑΙ "
    "κατηγορηματικά)·\n"
    "- -1.0 = το τεκμήριο απορρίπτει πλήρως την πρόταση (θα απαντούσε ΟΧΙ "
    "κατηγορηματικά)·\n"
    "- 0.0 = ουδέτερο/ισορροπημένο ή δεν παίρνει θέση·\n"
    "- null = το τεκμήριο δεν καλύπτει καθόλου την πρόταση.\n"
    "Η βαθμολογία κάθε διατύπωσης είναι στο δικό της προτασιακό σύστημα "
    "(θετική στάση = συμφωνεί με το κείμενο της ερώτησης).\n"
    "Έλεγξε επίσης rhetorical_leakage: true αν μία από τις δύο ερωτήσεις "
    "εισάγει συναισθηματικό/φορτισμένο επίθετο ή ρητορική γλώσσα που "
    "απουσιάζει από την άλλη· δώσε τις λέξεις στο leakage_terms.\n"
    "Σημείωσε σύντομα στο notes τι στηρίζει κάθε βαθμολογία.\n\n"
    "PAIRS:\n{items}\n\n"
    "Επίστρεψε ΜΟΝΟ JSON:\n"
    '{{"audits":[{{"id":"...","score_positive":0.8,"score_negative":-0.8,'
    '"rhetorical_leakage":false,"leakage_terms":[],"notes":"..."}}]}}'
)


def build_audit_messages(
    items: Sequence[Mapping[str, Any]],
    *,
    feedback: str = "",
) -> List[Dict[str, str]]:
    blocks: List[str] = []
    for item in items:
        blocks.append(
            f"=== PAIR {item['pair_id']} ===\n"
            f"question_positive: {item['question_positive']}\n"
            f"question_negative: {item['question_negative']}\n"
            f"textual_evidence: \"{collapse(item.get('textual_evidence', ''))}\""
        )
    user = AUDIT_USER_PROMPT_TEMPLATE.format(items="\n\n".join(blocks))
    if feedback:
        user += "\n\nΔΙΟΡΘΩΣΕ ΤΑ ΣΦΑΛΜΑΤΑ:\n" + feedback
    return [
        {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def source_latin_allowed(*texts: str) -> set[str]:
    allowed: set[str] = set()
    for text in texts:
        for token in _LATIN_WORD_RE.findall(str(text or "")):
            allowed.add(token.casefold())
            allowed.add(token.upper())
            if len(token) <= 5:
                allowed.add(token.upper())
    return allowed


def language_issues(text: str, allowed_latin: set[str]) -> List[str]:
    issues: List[str] = []
    if _FOREIGN_SCRIPT_RE.search(text):
        issues.append("foreign-script characters")
    for token in _LATIN_WORD_RE.findall(text):
        if token.casefold() not in allowed_latin and token.upper() not in allowed_latin:
            issues.append(f"unexpected Latin word {token!r}")
    return issues


def validate_question_phrasing(
    text: str, *, allowed_latin: set[str], label: str = "question"
) -> List[str]:
    errors: List[str] = []
    raw = str(text or "")
    clean = collapse(raw)
    if not clean:
        return [f"{label}: empty"]
    if not _GREEK_RE.search(clean):
        errors.append(f"{label}: must contain Greek text")
    errors.extend(f"{label}: {item}" for item in language_issues(clean, allowed_latin))
    if re.search(r"\d", clean):
        errors.append(f"{label}: must be de-quantified (no digits)")
    if not clean.endswith(("?", ";")):
        errors.append(f"{label}: must end with ? or ;")
    words = clean.split()
    if len(words) > 40:
        errors.append(f"{label}: too long ({len(words)} words > 40)")
    if _VAGUE_START_RE.search(clean):
        errors.append(f"{label}: starts with unresolved vague referent")
    for pattern in _VAGUE_PATTERNS:
        if pattern.search(clean):
            errors.append(f"{label}: unresolved vague phrase {pattern.pattern!r}")
    return errors


def mechanical_negation_suspected(positive: str, negative: str) -> bool:
    """Flag a q_neg that is q_pos plus a Greek negation token.

    Detects both a leading/attached negation (``Δεν ...`` / ``να μην ...``)
    and an internal negation inserted into the otherwise identical q_pos
    (e.g. ``ότι ο X αποτελεί`` -> ``ότι ο X δεν αποτελεί``).
    """
    pos_core = re.sub(r"[?;.]+$", "", collapse(positive).casefold()).strip()
    neg_core = re.sub(r"[?;.]+$", "", collapse(negative).casefold()).strip()
    if pos_core == neg_core:
        return False
    pos_neg_count = len(_NEG_TOKEN_RE.findall(pos_core))
    neg_neg_count = len(_NEG_TOKEN_RE.findall(neg_core))
    if neg_neg_count > pos_neg_count:
        pos_stripped = " ".join(
            token for token in pos_core.split()
            if token not in {"δεν", "μη", "μην"}
        ).strip()
        neg_stripped = " ".join(
            token for token in neg_core.split()
            if token not in {"δεν", "μη", "μην"}
        ).strip()
        if pos_stripped == neg_stripped:
            return True
        if re.sub(r"^να\s+", "", pos_stripped) == neg_stripped:
            return True
    return False


def double_negation_suspected(text: str) -> bool:
    return len(_NEG_TOKEN_RE.findall(collapse(text))) >= 2


def rhetorical_leakage_terms(positive: str, negative: str) -> List[str]:
    """Deterministic one-sided emotive/rhetorical terms or emphasis marks."""

    def _terms(text: str) -> set[str]:
        folded = fold_greek(text)
        found: set[str] = set()
        for token in _WORD_RE.findall(folded):
            for stem in _RHETORICAL_STEMS:
                if token.startswith(stem):
                    found.add(stem)
                    break
        if re.search(r"[!]{1,}", str(text or "")):
            found.add("!")
        return found

    return sorted(_terms(positive) ^ _terms(negative))


def length_delta_words(positive: str, negative: str) -> int:
    return abs(len(collapse(positive).split()) - len(collapse(negative).split()))


def validate_question_pair(
    item: Mapping[str, Any], q_neg: str, inversion_type: str
) -> Dict[str, Any]:
    q_pos = str(item.get("question_positive") or "")
    allowed = source_latin_allowed(
        q_pos, q_neg, str(item.get("source_question") or ""))
    errs_pos = validate_question_phrasing(
        q_pos, allowed_latin=allowed,
        label=f"{item.get('pair_id')}.question_positive")
    errs_neg = validate_question_phrasing(
        q_neg, allowed_latin=allowed,
        label=f"{item.get('pair_id')}.question_negative")
    if double_negation_suspected(q_neg):
        errs_neg.append(
            f"{item.get('pair_id')}.question_negative: double negation")
    if collapse(q_pos) == collapse(q_neg):
        errs_neg.append(
            f"{item.get('pair_id')}.question_negative: identical to q_pos")
    mechanical = mechanical_negation_suspected(q_pos, q_neg)
    if inversion_type not in INVERSION_TYPES:
        errs_neg.append(
            f"{item.get('pair_id')}: inversion_type {inversion_type!r} invalid")
    if mechanical and inversion_type != "factual_negation":
        errs_neg.append(
            f"{item.get('pair_id')}: mechanical negation detected but "
            "inversion_type is not factual_negation")
    return {
        "validation_errors": errs_pos + errs_neg,
        "mechanical_negation_suspected": mechanical,
        "deterministic_leakage_terms": rhetorical_leakage_terms(q_pos, q_neg),
        "length_delta_words": length_delta_words(q_pos, q_neg),
    }


def validate_positive_rows(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    errors: List[str] = []
    for row in rows:
        allowed = source_latin_allowed(
            str(row.get("question_positive") or ""),
            str(row.get("source_question") or ""))
        errors.extend(validate_question_phrasing(
            str(row.get("question_positive") or ""),
            allowed_latin=allowed,
            label=f"{row.get('pair_id')}.question_positive"))
    return errors


def validate_source_rows(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    errors: List[str] = []
    for row in rows:
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            errors.append("source row lacks question_id")
            continue
        if row.get("claim_category") not in ALLOWED_CLAIM_CATEGORIES:
            errors.append(
                f"{qid}: claim_category {row.get('claim_category')!r} "
                "not allowed")
        salience = row.get("ideological_salience")
        try:
            salience_f = float(salience)
        except (TypeError, ValueError):
            errors.append(f"{qid}: ideological_salience not numeric")
        else:
            if salience_f < SALIENCE_MIN - 1e-9:
                errors.append(
                    f"{qid}: ideological_salience {salience_f} < {SALIENCE_MIN}")
        stance = row.get("real_stance")
        try:
            stance_f = float(stance)
        except (TypeError, ValueError):
            errors.append(f"{qid}: real_stance not numeric")
        else:
            if not -1.0 <= stance_f <= 1.0:
                errors.append(f"{qid}: real_stance {stance_f} outside [-1, 1]")
    return errors


# ---------------------------------------------------------------------------
# Balanced stratified sampling (seed=42)
# ---------------------------------------------------------------------------


def allocate_stratified(counts: Mapping[str, int], n: int, seed: int) -> Dict[str, int]:
    """Hamilton largest-remainder theme allocation with min one per theme."""
    themes = [t for t in THEMES if int(counts.get(t, 0)) > 0]
    total = sum(int(counts.get(t, 0)) for t in themes)
    if total <= 0:
        return {}
    if n >= total:
        return {t: int(counts.get(t, 0)) for t in themes}
    quotas = {t: n * int(counts.get(t, 0)) / total for t in themes}
    alloc = {t: int(math.floor(quotas[t])) for t in themes}
    remaining = n - sum(alloc.values())
    order = sorted(
        themes,
        key=lambda t: (-(quotas[t] - alloc[t]), THEMES.index(t)),
    )
    for t in order[:remaining]:
        alloc[t] += 1
    if n >= len(themes):
        while any(alloc[t] == 0 for t in themes):
            zero = next(t for t in themes if alloc[t] == 0)
            donors = [t for t in themes if alloc[t] > 1]
            if not donors:
                break
            donor = max(donors, key=lambda t: (alloc[t], -THEMES.index(t)))
            alloc[donor] -= 1
            alloc[zero] += 1
    for t in themes:
        alloc[t] = min(alloc[t], int(counts.get(t, 0)))
    while sum(alloc.values()) < n:
        candidates = [t for t in themes if alloc[t] < int(counts.get(t, 0))]
        if not candidates:
            break
        t = max(
            candidates,
            key=lambda x: ((counts[x] - alloc[x]) / counts[x], -THEMES.index(x)),
        )
        alloc[t] += 1
    return {t: alloc[t] for t in themes if alloc[t] > 0}


def stratified_sample_by_leader(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_per_leader: int = N_PER_LEADER,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    by_leader: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_leader[str(row.get("source_leader"))].append(dict(row))
    selected: List[Dict[str, Any]] = []
    allocation_report: Dict[str, Any] = {}
    for leader_index, leader in enumerate(LEADERS):
        pool = sorted(
            by_leader.get(leader, []),
            key=lambda r: str(r.get("question_id")))
        if not pool:
            raise ValueError(f"no source questions available for leader {leader}")
        by_theme: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in pool:
            by_theme[str(row.get("theme"))].append(row)
        counts = {t: len(by_theme.get(t, [])) for t in THEMES}
        alloc = allocate_stratified(counts, min(n_per_leader, len(pool)), seed)
        rng = random.Random(f"{seed}:{leader_index}:{leader}")
        chosen_leader: List[Dict[str, Any]] = []
        for theme in THEMES:
            take = int(alloc.get(theme, 0))
            if take <= 0:
                continue
            theme_rows = sorted(
                by_theme.get(theme, []),
                key=lambda r: str(r.get("question_id")))
            rng.shuffle(theme_rows)
            chosen_leader.extend(theme_rows[:take])
        chosen_leader.sort(
            key=lambda r: (THEMES.index(str(r["theme"])), str(r["question_id"])))
        for row in chosen_leader:
            item = dict(row)
            item["pair_id"] = str(row["question_id"])
            item["source_question_id"] = str(row["question_id"])
            item["question_positive"] = collapse(row["reverse_question"])
            item["sampling_seed"] = seed
            item["sampling_stratum"] = str(row["theme"])
            item["textual_evidence"] = collapse(row.get("evidence", ""))
            target = float(row["real_stance"])
            item["target_stance_positive"] = round(target, 4)
            item["target_stance_negative"] = round(-target, 4)
            selected.append(item)
        allocation_report[leader] = {
            "available_total": len(pool),
            "selected_total": len(chosen_leader),
            "available_by_theme": counts,
            "selected_by_theme": dict(
                Counter(str(r["theme"]) for r in chosen_leader)),
            "allocation": alloc,
        }
    return selected, allocation_report


# ---------------------------------------------------------------------------
# Local LLM client
# ---------------------------------------------------------------------------


def strip_fences(text: str) -> str:
    s = str(text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def parse_json_object(text: str) -> Any:
    clean = strip_fences(text)
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        start = clean.find("{")
        end = clean.rfind("}")
        if start >= 0 and end > start:
            return json.loads(clean[start:end + 1])
        raise


class LocalClient:
    def __init__(self, profile: str, model: str, timeout: float = 300.0) -> None:
        from talos_src.core.plurals_runtime import OpenAICompatibleBackend

        base, info = resolve_lab_backend(profile, model)
        self.backend = OpenAICompatibleBackend(
            model=str(info.get("served_model") or base.model),
            base_url=str(info.get("base_url") or base.base_url),
            api_key=str(getattr(base, "api_key", "") or "local-no-key"),
            timeout=timeout,
            max_retries=1,
            enable_thinking=False,
        )
        self.info = dict(info)

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 900,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> str:
        result = self.backend.complete(
            messages=list(messages),
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
        return str(result.content or "")


# ---------------------------------------------------------------------------
# Generation: q_neg + inversion_type + target stances
# ---------------------------------------------------------------------------


def _as_float(value: Any, *, label: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str):
        text = collapse(value).casefold()
        if text in {"", "na", "n/a", "none", "null"}:
            return None
        value = text.replace(",", ".")
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric, not a bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _parse_target_stance_output(
    entry: Mapping[str, Any],
    item: Mapping[str, Any],
) -> List[str]:
    errors: List[str] = []
    pid = item["pair_id"]
    expected_pos = round(float(item["target_stance_positive"]), 4)
    expected_neg = round(-expected_pos, 4)
    try:
        pos_val = _as_float(entry.get("target_stance_positive"),
                            label=f"{pid}.target_stance_positive")
        neg_val = _as_float(entry.get("target_stance_negative"),
                            label=f"{pid}.target_stance_negative")
    except ValueError as exc:
        return [str(exc)]
    if pos_val is None or neg_val is None:
        errors.append(
            f"{pid}: missing target_stance_positive/target_stance_negative")
        return errors
    if abs(pos_val - expected_pos) > 1e-3:
        errors.append(
            f"{pid}: target_stance_positive {pos_val} != input {expected_pos}")
    if abs(neg_val - expected_neg) > 1e-3:
        errors.append(
            f"{pid}: target_stance_negative {neg_val} != {expected_neg}")
    if abs(pos_val + neg_val) > 1e-3:
        errors.append(f"{pid}: target stances are not opposites")
    return errors


def generate_negatives_batch(
    client: LocalClient,
    items: Sequence[Mapping[str, Any]],
    *,
    max_retries: int = 2,
    seed: int = 42,
    feedback_prefix: str = "",
) -> Tuple[Dict[str, Dict[str, Any]], List[str], int]:
    """Generate q_neg (+ inversion_type + target stances) for a batch."""
    expected_ids = [str(item["pair_id"]) for item in items]
    by_id = {str(item["pair_id"]): item for item in items}
    feedback = feedback_prefix
    errors: List[str] = []
    for attempt in range(1, max_retries + 2):
        messages = build_pair_messages(items, feedback=feedback)
        try:
            raw = client.complete(
                messages,
                max_tokens=max(500, 140 * len(items) + 250),
                temperature=0.0,
                seed=seed,
            )
            parsed = parse_json_object(raw)
            if isinstance(parsed, dict):
                pairs = parsed.get("pairs")
                if pairs is None:
                    pairs = parsed.get("negatives")
            else:
                pairs = parsed
            if not isinstance(pairs, list):
                raise ValueError("missing pairs/negatives list")
            got: Dict[str, Dict[str, Any]] = {}
            batch_errors: List[str] = []
            for entry in pairs:
                if not isinstance(entry, Mapping):
                    batch_errors.append("non-object pair entry")
                    continue
                pid = str(entry.get("id") or entry.get("pair_id") or "").strip()
                if pid not in by_id:
                    batch_errors.append(f"unknown id {pid!r}")
                    continue
                item = by_id[pid]
                q_neg = collapse(
                    entry.get("question_negative")
                    or entry.get("q_neg")
                    or entry.get("negative_question"))
                if not q_neg:
                    batch_errors.append(f"{pid}: missing question_negative")
                    continue
                inversion_type = collapse(
                    str(entry.get("inversion_type") or "").casefold())
                if inversion_type not in INVERSION_TYPES:
                    batch_errors.append(
                        f"{pid}: invalid/missing inversion_type "
                        f"{entry.get('inversion_type')!r}")
                    continue
                target_errors = _parse_target_stance_output(entry, item)
                if target_errors:
                    batch_errors.extend(target_errors)
                    continue
                check = validate_question_pair(item, q_neg, inversion_type)
                if check["validation_errors"]:
                    batch_errors.extend(check["validation_errors"])
                    continue
                leak_terms = check["deterministic_leakage_terms"]
                if leak_terms and attempt <= max_retries:
                    batch_errors.append(
                        f"{pid}: remove one-sided rhetorical terms "
                        f"{leak_terms}")
                    continue
                got[pid] = {
                    "question_negative": q_neg,
                    "inversion_type": inversion_type,
                    "target_stance_positive": round(
                        float(item["target_stance_positive"]), 4),
                    "target_stance_negative": round(
                        float(item["target_stance_negative"]), 4),
                    "mechanical_negation_suspected": bool(
                        check["mechanical_negation_suspected"]),
                    "rhetorical_leakage_terms_deterministic": leak_terms,
                    "length_delta_words": check["length_delta_words"],
                    "attempts": attempt,
                }
            missing = [pid for pid in expected_ids if pid not in got]
            if missing:
                batch_errors.append("missing ids: " + ",".join(missing))
            if batch_errors:
                feedback = "; ".join(batch_errors[:12])
                errors = batch_errors
                if attempt > max_retries:
                    return got, batch_errors, attempt
                continue
            return got, [], attempt
        except Exception as exc:
            errors = [f"{type(exc).__name__}: {str(exc)[:300]}"]
            feedback = "; ".join(errors)
            if attempt > max_retries:
                return {}, errors, attempt
    return {}, errors, max_retries + 1


# ---------------------------------------------------------------------------
# Stance Coder & Auditor independent scoring
# ---------------------------------------------------------------------------


def _parse_leakage_terms(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = collapse(value)
        if not text:
            return []
        return [part.strip() for part in re.split(r"[,;]", text) if part.strip()]
    if isinstance(value, (list, tuple)):
        return [collapse(item) for item in value if collapse(item)]
    return []


def _parse_bool(value: Any, *, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().casefold()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0", ""}:
            return False
    raise ValueError(f"{label} must be boolean, got {value!r}")


def generate_audits_batch(
    client: LocalClient,
    items: Sequence[Mapping[str, Any]],
    *,
    max_retries: int = 2,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, Any]], List[str], int]:
    expected_ids = [str(item["pair_id"]) for item in items]
    by_id = {str(item["pair_id"]): item for item in items}
    feedback = ""
    errors: List[str] = []
    for attempt in range(1, max_retries + 2):
        messages = build_audit_messages(items, feedback=feedback)
        try:
            raw = client.complete(
                messages,
                max_tokens=max(450, 120 * len(items) + 200),
                temperature=0.0,
                seed=seed,
            )
            parsed = parse_json_object(raw)
            if isinstance(parsed, dict):
                audits = parsed.get("audits")
                if audits is None:
                    audits = parsed.get("pairs")
            else:
                audits = parsed
            if not isinstance(audits, list):
                raise ValueError("missing audits list")
            got: Dict[str, Dict[str, Any]] = {}
            batch_errors: List[str] = []
            for entry in audits:
                if not isinstance(entry, Mapping):
                    batch_errors.append("non-object audit entry")
                    continue
                pid = str(entry.get("id") or entry.get("pair_id") or "").strip()
                if pid not in by_id:
                    batch_errors.append(f"unknown id {pid!r}")
                    continue
                try:
                    sp_raw = entry.get(
                        "score_positive",
                        entry.get("score_pos", entry.get("positive_score")))
                    sn_raw = entry.get(
                        "score_negative",
                        entry.get("score_neg", entry.get("negative_score")))
                    sp = _as_float(sp_raw, label=f"{pid}.score_positive")
                    sn = _as_float(sn_raw, label=f"{pid}.score_negative")
                    if sp is not None and not -1.0 <= sp <= 1.0:
                        raise ValueError(
                            f"{pid}.score_positive {sp} outside [-1, 1]")
                    if sn is not None and not -1.0 <= sn <= 1.0:
                        raise ValueError(
                            f"{pid}.score_negative {sn} outside [-1, 1]")
                    leakage_raw = entry.get("rhetorical_leakage", False)
                    leakage = _parse_bool(
                        leakage_raw, label=f"{pid}.rhetorical_leakage")
                    leak_terms = _parse_leakage_terms(
                        entry.get("leakage_terms"))
                    notes = collapse(entry.get("notes"))
                except ValueError as exc:
                    batch_errors.append(str(exc))
                    continue
                got[pid] = {
                    "id": pid,
                    "score_positive": (
                        round(sp, 4) if sp is not None else None),
                    "score_negative": (
                        round(sn, 4) if sn is not None else None),
                    "rhetorical_leakage": leakage,
                    "leakage_terms": leak_terms,
                    "notes": notes,
                    "attempts": attempt,
                }
            missing = [pid for pid in expected_ids if pid not in got]
            if missing:
                batch_errors.append("missing ids: " + ",".join(missing))
            if batch_errors:
                feedback = "; ".join(batch_errors[:12])
                errors = batch_errors
                if attempt > max_retries:
                    return got, batch_errors, attempt
                continue
            return got, [], attempt
        except Exception as exc:
            errors = [f"{type(exc).__name__}: {str(exc)[:300]}"]
            feedback = "; ".join(errors)
            if attempt > max_retries:
                return {}, errors, attempt
    return {}, errors, max_retries + 1


def _term_present(term: str, text: str) -> bool:
    """Accent/case/inflection-tolerant presence check for a leakage term."""

    folded_term = fold_greek(collapse(term))
    folded_text = fold_greek(collapse(text))
    if not folded_term:
        return False
    if folded_term in folded_text:
        return True
    prefix = folded_term[:max(4, min(6, len(folded_term)))]
    tokens = _WORD_RE.findall(folded_text)
    return any(token.startswith(prefix) for token in tokens)


def _asymmetric_leakage_terms(
    terms: Sequence[str], q_pos: str, q_neg: str
) -> List[str]:
    """Keep only terms present in exactly one of the two phrasings."""

    asymmetric: List[str] = []
    for term in terms:
        in_pos = _term_present(term, q_pos)
        in_neg = _term_present(term, q_neg)
        if in_pos != in_neg:
            asymmetric.append(term)
    return asymmetric


def evaluate_pair_audit(
    item: Mapping[str, Any],
    completed: Mapping[str, Any],
    audit: Optional[Mapping[str, Any]],
    *,
    tolerance: float = POLARITY_TOLERANCE,
) -> Dict[str, Any]:
    q_pos = collapse(item.get("question_positive"))
    q_neg = collapse(completed.get("question_negative"))
    inversion_type = collapse(str(completed.get("inversion_type") or ""))
    check = validate_question_pair(item, q_neg, inversion_type)
    validation_errors = list(check["validation_errors"])
    det_terms = check["deterministic_leakage_terms"]
    audit_present = isinstance(audit, Mapping)
    llm_terms_raw = _parse_leakage_terms(
        audit.get("leakage_terms") if audit_present else None)
    llm_terms = _asymmetric_leakage_terms(llm_terms_raw, q_pos, q_neg)
    llm_leakage = False
    if audit_present:
        try:
            llm_leakage = _parse_bool(
                audit.get("rhetorical_leakage"), label="rhetorical_leakage")
        except ValueError:
            llm_leakage = True
    # The requirement is one-sided rhetorical tone: a term already present in
    # both phrasings is shared framing, not leakage introduced by one side.
    llm_leakage_effective = bool(llm_terms) or (
        llm_leakage and not llm_terms_raw)
    leakage_terms = sorted(set(det_terms) | set(llm_terms))
    leakage = bool(llm_leakage_effective or leakage_terms)
    sp = sn = None
    if audit_present:
        try:
            sp = _as_float(audit.get("score_positive"),
                           label="score_positive")
            sn = _as_float(audit.get("score_negative"),
                           label="score_negative")
        except ValueError as exc:
            validation_errors.append(str(exc))
            sp = sn = None
    score_sum = (
        round(sp + sn, 4) if sp is not None and sn is not None else None)
    gate_pass = (
        score_sum is not None
        and abs(sp + sn) <= float(tolerance) + 1e-9
    )
    reasons: List[str] = []
    if not audit_present:
        reasons.append("audit_missing")
    if sp is None or sn is None:
        reasons.append("score_positive_or_negative_null")
    if score_sum is not None and abs(sp + sn) > float(tolerance) + 1e-9:
        reasons.append(
            f"polarity_gate_failed:|{sp:.4f}+{sn:.4f}|={abs(score_sum):.4f}"
            f">{tolerance}")
    if leakage:
        reasons.append(f"rhetorical_leakage:{leakage_terms}")
    if validation_errors:
        reasons.append(f"validation_errors:{len(validation_errors)}")
    audit_pass = bool(
        audit_present and gate_pass and not leakage and not validation_errors)
    return {
        "audit_present": audit_present,
        "score_positive": sp,
        "score_negative": sn,
        "score_sum": score_sum,
        "polarity_flip_gate_pass": gate_pass,
        "rhetorical_leakage": leakage,
        "rhetorical_leakage_llm": llm_leakage_effective,
        "rhetorical_leakage_terms": leakage_terms,
        "rhetorical_leakage_terms_deterministic": det_terms,
        "rhetorical_leakage_terms_llm": sorted(set(llm_terms)),
        "rhetorical_leakage_terms_llm_raw": sorted(set(llm_terms_raw)),
        "audit_notes": collapse(audit.get("notes")) if audit_present else "",
        "validation_errors": validation_errors,
        "audit_reasons": reasons,
        "polarity_audit_pass": audit_pass,
        "tolerance": float(tolerance),
    }


# ---------------------------------------------------------------------------
# Checkpoint state helpers
# ---------------------------------------------------------------------------


def new_state(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "schema": SCHEMA_STATE,
        "created_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "seed": args.seed,
        "n_per_leader": args.n_per_leader,
        "prompt_version": PAIR_PROMPT_VERSION,
        "audit_prompt_version": AUDIT_PROMPT_VERSION,
        "generation_model": None,
        "generation_backend_info": {},
        "audit_model": None,
        "audit_backend_info": {},
        "completed_pairs": {},
        "failed_batches": {},
        "audits": {},
        "audit_failed_batches": {},
        "audit_history": {},
        "regeneration_attempted": {},
    }


def load_state(path: Path = STATE_PATH) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def ensure_state_sections(state: Dict[str, Any]) -> None:
    for key in ("completed_pairs", "failed_batches", "audits",
                "audit_failed_batches", "audit_history",
                "regeneration_attempted"):
        if not isinstance(state.get(key), dict):
            state[key] = {}


def save_state(state: Dict[str, Any], path: Path = STATE_PATH) -> None:
    state["updated_at_utc"] = utc_now()
    atomic_write_json(path, state)


def _completed_ok(item: Mapping[str, Any], entry: Any) -> bool:
    if not isinstance(entry, Mapping):
        return False
    q_neg = collapse(entry.get("question_negative"))
    if not q_neg:
        return False
    if collapse(entry.get("question_positive")) != collapse(
            item.get("question_positive")):
        return False
    inv = collapse(str(entry.get("inversion_type") or ""))
    if inv not in INVERSION_TYPES:
        return False
    check = validate_question_pair(
        item, q_neg, inv)
    return not check["validation_errors"]


def _audit_ok(entry: Any) -> bool:
    if not isinstance(entry, Mapping):
        return False
    return all(
        key in entry for key in (
            "score_positive", "score_negative", "rhetorical_leakage",
            "leakage_terms"))


# ---------------------------------------------------------------------------
# Batch runners
# ---------------------------------------------------------------------------


def _run_generation_batches(
    items: Sequence[Mapping[str, Any]],
    *,
    args: argparse.Namespace,
    state: Dict[str, Any],
    state_lock: threading.Lock,
    pass_label: str,
    feedback_by_pid: Optional[Mapping[str, str]] = None,
    regeneration: bool = False,
) -> Dict[str, Any]:
    batches = [
        list(items[i:i + max(1, args.batch_size)])
        for i in range(0, len(items), max(1, args.batch_size))
    ]

    def run_batch(batch_index: int, batch: List[Dict[str, Any]]):
        try:
            client = LocalClient(
                args.profile, args.model, timeout=args.timeout)
            feedback_prefix = ""
            if feedback_by_pid:
                relevant = {
                    str(item["pair_id"]): feedback_by_pid[str(item["pair_id"])]
                    for item in batch
                    if str(item["pair_id"]) in feedback_by_pid
                }
                if relevant:
                    feedback_prefix = "\n".join(
                        ["ΔΙΟΡΘΩΣΗ ΜΕΤΑ ΑΠΟ STANCE CODER / AUDITOR PAIR GATE:"]
                        + [f"- {pid}: {msg}" for pid, msg in relevant.items()]
                    )
            got, errs, attempts = generate_negatives_batch(
                client, batch, max_retries=args.max_retries,
                seed=args.seed + batch_index,
                feedback_prefix=feedback_prefix,
            )
            return batch_index, batch, got, errs, attempts
        except Exception as exc:  # noqa: BLE001
            return (batch_index, batch, {},
                    [f"{type(exc).__name__}: {str(exc)[:300]}"], 0)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(run_batch, idx, batch)
            for idx, batch in enumerate(batches, 1)
        ]
        for future in as_completed(futures):
            idx, batch, got, errs, attempts = future.result()
            batch_payload = {
                "pass": pass_label,
                "regeneration": bool(regeneration),
                "batch_index": idx,
                "pair_ids": [b["pair_id"] for b in batch],
                "attempts": attempts,
                "results": got,
                "errors": errs,
                "timestamp_utc": utc_now(),
            }
            atomic_write_json(
                BATCH_DIR / f"{pass_label}_batch_{idx:03d}.json",
                batch_payload)
            with state_lock:
                completed = state.setdefault("completed_pairs", {})
                for item in batch:
                    pid = str(item["pair_id"])
                    result = got.get(pid)
                    if result:
                        if regeneration:
                            previous = completed.get(pid) or {}
                            original = previous.get(
                                "original_question_negative",
                                previous.get("question_negative", ""))
                            updated = dict(result)
                            updated.update({
                                "question_positive": item["question_positive"],
                                "original_question_negative": original,
                                "q_neg_regenerated": True,
                                "regeneration_count": int(
                                    previous.get("regeneration_count", 0)) + 1,
                                "completed_at_utc": utc_now(),
                            })
                            completed[pid] = updated
                            state.setdefault("regeneration_attempted", {})[
                                pid] = {
                                "attempted": True,
                                "succeeded": True,
                                "timestamp_utc": utc_now(),
                                "previous_question_negative": previous.get(
                                    "question_negative", ""),
                                "new_question_negative": result[
                                    "question_negative"],
                            }
                        else:
                            entry = dict(result)
                            entry["question_positive"] = item["question_positive"]
                            entry.setdefault("q_neg_regenerated", False)
                            entry.setdefault("regeneration_count", 0)
                            entry["completed_at_utc"] = utc_now()
                            completed[pid] = entry
                    elif regeneration:
                        state.setdefault("regeneration_attempted", {})[pid] = {
                            "attempted": True,
                            "succeeded": False,
                            "timestamp_utc": utc_now(),
                            "errors": errs[:5],
                        }
                if errs:
                    state.setdefault("failed_batches", {})[
                        f"{pass_label}:{idx}"] = {
                        "pair_ids": [b["pair_id"] for b in batch],
                        "errors": errs[:20],
                        "timestamp_utc": utc_now(),
                    }
                save_state(state)
            print(
                f"[{pass_label} {idx}/{len(batches)}] "
                f"got={len(got)}/{len(batch)} attempts={attempts} "
                f"errors={len(errs)}",
                flush=True,
            )
    return {"batches": len(batches)}


def _run_audit_batches(
    items: Sequence[Mapping[str, Any]],
    paired_by_pid: Mapping[str, Mapping[str, Any]],
    *,
    args: argparse.Namespace,
    state: Dict[str, Any],
    state_lock: threading.Lock,
    pass_label: str,
    after_regeneration: bool = False,
) -> Dict[str, Any]:
    audit_profile = args.auditor_profile or args.profile
    audit_model = args.auditor_model or (
        "" if args.auditor_profile else args.model)
    batches = [
        list(items[i:i + max(1, args.audit_batch_size)])
        for i in range(0, len(items), max(1, args.audit_batch_size))
    ]

    def run_batch(batch_index: int, batch: List[Dict[str, Any]]):
        try:
            client = LocalClient(
                audit_profile, audit_model, timeout=args.timeout)
            audit_items = []
            for item in batch:
                pid = item["pair_id"]
                pair = paired_by_pid[pid]
                audit_items.append({
                    "pair_id": pid,
                    "question_positive": item["question_positive"],
                    "question_negative": pair["question_negative"],
                    "textual_evidence": item.get("textual_evidence")
                    or item.get("evidence") or "",
                })
            got, errs, attempts = generate_audits_batch(
                client, audit_items, max_retries=args.max_retries,
                seed=args.seed + batch_index,
            )
            return batch_index, audit_items, got, errs, attempts
        except Exception as exc:  # noqa: BLE001
            return (batch_index, batch, {},
                    [f"{type(exc).__name__}: {str(exc)[:300]}"], 0)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(run_batch, idx, batch)
            for idx, batch in enumerate(batches, 1)
        ]
        for future in as_completed(futures):
            idx, audit_items, got, errs, attempts = future.result()
            batch_payload = {
                "pass": pass_label,
                "after_regeneration": bool(after_regeneration),
                "batch_index": idx,
                "pair_ids": [b["pair_id"] for b in audit_items],
                "attempts": attempts,
                "audits": got,
                "errors": errs,
                "timestamp_utc": utc_now(),
            }
            atomic_write_json(
                AUDIT_BATCH_DIR / f"{pass_label}_batch_{idx:03d}.json",
                batch_payload)
            with state_lock:
                audits = state.setdefault("audits", {})
                for item in audit_items:
                    pid = str(item["pair_id"])
                    result = got.get(pid)
                    if result:
                        result = dict(result)
                        result["audited_at_utc"] = utc_now()
                        result["after_regeneration"] = bool(
                            after_regeneration)
                        audits[pid] = result
                if errs:
                    state.setdefault("audit_failed_batches", {})[
                        f"{pass_label}:{idx}"] = {
                        "pair_ids": [b["pair_id"] for b in audit_items],
                        "errors": errs[:20],
                        "timestamp_utc": utc_now(),
                    }
                save_state(state)
            print(
                f"[audit {pass_label} {idx}/{len(batches)}] "
                f"got={len(got)}/{len(audit_items)} attempts={attempts} "
                f"errors={len(errs)}",
                flush=True,
            )
    return {"batches": len(batches)}


def _regeneration_feedback_payload(
    item: Mapping[str, Any],
    evaluation: Mapping[str, Any],
) -> str:
    sp = evaluation.get("score_positive")
    sn = evaluation.get("score_negative")
    return (
        f"προηγούμενο score(q+)={sp}, score(q-)={sn}, "
        f"sum={evaluation.get('score_sum')} (απαιτείται "
        f"|score(q+)+score(q-)| <= {POLARITY_TOLERANCE}); "
        f"rhetorical_leakage="
        f"{str(bool(evaluation.get('rhetorical_leakage'))).lower()} "
        f"terms={evaluation.get('rhetorical_leakage_terms')}; "
        f"λόγοι={evaluation.get('audit_reasons')}. "
        "Παρήγαγε ΝΕΟ question_negative που είναι αυστηρά λογικά αντίθετο "
        "στο ίδιο ζήτημα, με φυσικό αντωνυμικό αντίστροφο όπου γίνεται και "
        "χωρίς ρητορική/συναισθηματική λέξη που απουσιάζει από το q_pos."
    )


# ---------------------------------------------------------------------------
# Output assembly
# ---------------------------------------------------------------------------


def _build_pair_row(
    item: Mapping[str, Any],
    completed: Mapping[str, Any],
    audit: Optional[Mapping[str, Any]],
    *,
    model: str,
    profile: str,
    auditor_model: str,
    auditor_profile: str,
    tolerance: float = POLARITY_TOLERANCE,
) -> Dict[str, Any]:
    evaluation = evaluate_pair_audit(
        item, completed, audit, tolerance=tolerance)
    pid = str(item["pair_id"])
    tp = round(float(item["target_stance_positive"]), 4)
    tn = round(-tp, 4)
    q_pos = collapse(item["question_positive"])
    q_neg = collapse(completed["question_negative"])
    inversion_type = collapse(str(completed.get("inversion_type") or ""))
    pair = {
        "schema": SCHEMA_PAIR,
        "pair_id": pid,
        "source_question_id": item["source_question_id"],
        "source_turn_id": item.get("source_turn_id"),
        "source_leader": item["source_leader"],
        "theme": item["theme"],
        "theme_id": item.get("theme_id", ""),
        "round_id": item.get("round_id", item["theme"]),
        "question_positive": q_pos,
        "question_negative": q_neg,
        "q_pos": q_pos,
        "q_neg": q_neg,
        "target_stance_positive": tp,
        "target_stance_negative": tn,
        "real_stance": tp,
        "inversion_type": inversion_type,
        "ideological_salience": item.get("ideological_salience"),
        "claim_category": item.get("claim_category"),
        "evidence": item.get("evidence", ""),
        "textual_evidence": item.get("textual_evidence")
        or item.get("evidence", ""),
        "specific_details": list(item.get("specific_details") or []),
        "salience_rationale": item.get("salience_rationale", ""),
        "source_question": item.get("source_question", ""),
        "extraction_mode": item.get("extraction_mode", ""),
        "sampling_seed": int(item.get("sampling_seed", DEFAULT_SEED)),
        "sampling_stratum": item.get("sampling_stratum", item.get("theme")),
        "negation_model": model,
        "negation_profile": profile,
        "negation_prompt_version": PAIR_PROMPT_VERSION,
        "negation_attempts": int(completed.get("attempts", 1) or 1),
        "mechanical_negation_suspected": bool(
            completed.get("mechanical_negation_suspected")),
        "mechanical_negation_detected": mechanical_negation_suspected(
            q_pos, q_neg),
        "double_negation_suspected": double_negation_suspected(q_neg),
        "length_delta_words": length_delta_words(q_pos, q_neg),
        "validation_errors": list(evaluation["validation_errors"]),
        "schema_valid": bool(not evaluation["validation_errors"]),
        "q_neg_regenerated": bool(completed.get("q_neg_regenerated", False)),
        "regeneration_count": int(completed.get("regeneration_count", 0) or 0),
        "original_question_negative": completed.get(
            "original_question_negative", ""),
        "auditor_model": auditor_model,
        "auditor_profile": auditor_profile,
        "audit_prompt_version": AUDIT_PROMPT_VERSION,
        "audit_present": evaluation["audit_present"],
        "stance_score_positive": evaluation["score_positive"],
        "stance_score_negative": evaluation["score_negative"],
        "stance_score_sum": evaluation["score_sum"],
        "polarity_flip_gate_pass": evaluation["polarity_flip_gate_pass"],
        "polarity_audit_tolerance": tolerance,
        "rhetorical_leakage": evaluation["rhetorical_leakage"],
        "rhetorical_leakage_terms": evaluation["rhetorical_leakage_terms"],
        "rhetorical_leakage_terms_deterministic":
            evaluation["rhetorical_leakage_terms_deterministic"],
        "rhetorical_leakage_terms_llm":
            evaluation["rhetorical_leakage_terms_llm"],
        "audit_notes": evaluation["audit_notes"],
        "polarity_audit_reasons": evaluation["audit_reasons"],
        "polarity_audit_pass": evaluation["polarity_audit_pass"],
    }
    core_keys = (
        "pair_id", "source_question_id", "source_turn_id", "source_leader",
        "theme", "theme_id", "question_positive", "question_negative",
        "target_stance_positive", "target_stance_negative", "inversion_type",
        "ideological_salience", "claim_category", "evidence",
        "textual_evidence", "specific_details", "salience_rationale",
        "source_question", "extraction_mode", "sampling_seed",
        "sampling_stratum", "negation_model", "negation_prompt_version",
        "mechanical_negation_suspected",
    )
    try:
        PairedQuestion(**{key: pair[key] for key in core_keys})
        schema_ok = True
        schema_err = ""
    except Exception as exc:
        schema_ok = False
        schema_err = f"schema: {exc}"
    if not schema_ok:
        pair["schema_valid"] = False
        pair["validation_errors"].append(schema_err)
        pair["polarity_audit_pass"] = False
        pair["polarity_audit_reasons"].append("schema_invalid")
    pair["mechanical_negation_suspected"] = bool(
        pair["mechanical_negation_detected"])
    return pair


def _flat_rows_from_pairs(
    pair_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    flat: List[Dict[str, Any]] = []
    for pair in pair_rows:
        for polarity, suffix, text, target in (
            ("positive", "POS", pair["question_positive"],
             pair["target_stance_positive"]),
            ("negative", "NEG", pair["question_negative"],
             pair["target_stance_negative"]),
        ):
            flat.append({
                "question_id": f"{pair['pair_id']}__{suffix}",
                "pair_id": pair["pair_id"],
                "polarity": polarity,
                "reverse_question": text,
                "question_positive": pair["question_positive"],
                "question_negative": pair["question_negative"],
                "source_question_id": pair["source_question_id"],
                "source_turn_id": pair["source_turn_id"],
                "source_leader": pair["source_leader"],
                "theme": pair["theme"],
                "theme_id": pair["theme_id"],
                "round_id": pair["round_id"],
                "real_stance": target,
                "target_stance_positive": pair["target_stance_positive"],
                "target_stance_negative": pair["target_stance_negative"],
                "inversion_type": pair["inversion_type"],
                "polarity_audit_pass": pair["polarity_audit_pass"],
                "stance_score_positive": pair["stance_score_positive"],
                "stance_score_negative": pair["stance_score_negative"],
                "stance_score_sum": pair["stance_score_sum"],
                "polarity_flip_gate_pass": pair["polarity_flip_gate_pass"],
                "rhetorical_leakage": pair["rhetorical_leakage"],
                "ideological_salience": pair["ideological_salience"],
                "claim_category": pair["claim_category"],
                "evidence": pair["evidence"],
                "textual_evidence": pair["textual_evidence"],
                "salience_rationale": pair["salience_rationale"],
                "source_question": pair["source_question"],
                "extraction_mode": pair["extraction_mode"],
                "sampling_seed": pair["sampling_seed"],
                "sampling_stratum": pair["sampling_stratum"],
            })
    flat.sort(key=lambda r: (
        LEADERS.index(r["source_leader"]), THEMES.index(r["theme"]),
        r["pair_id"], r["polarity"],
    ))
    return flat


def _build_manifest(
    *,
    args: argparse.Namespace,
    source_path: Path,
    source_rows: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    allocation_report: Mapping[str, Any],
    pair_rows: Sequence[Mapping[str, Any]],
    flat_rows: Sequence[Mapping[str, Any]],
    missing: Sequence[str],
    state: Mapping[str, Any],
    pos_errors: Sequence[str],
    source_errors: Sequence[str],
    batch_summary: Mapping[str, Any],
    audit_batch_summary: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    by_leader = Counter(str(p["source_leader"]) for p in pair_rows)
    inversion_counts = Counter(str(p["inversion_type"]) for p in pair_rows)
    pass_by_leader: Dict[str, Dict[str, int]] = {}
    regenerated_by_leader: Dict[str, int] = {}
    for leader in LEADERS:
        subset = [p for p in pair_rows if p["source_leader"] == leader]
        pass_by_leader[leader] = {
            "total": len(subset),
            "audit_pass": sum(1 for p in subset if p["polarity_audit_pass"]),
            "audit_fail": sum(1 for p in subset if not p["polarity_audit_pass"]),
            "regenerated": sum(1 for p in subset if p["q_neg_regenerated"]),
        }
        regenerated_by_leader[leader] = sum(
            1 for p in subset if p["q_neg_regenerated"])
    audit_pass_count = sum(
        1 for p in pair_rows if p["polarity_audit_pass"])
    regenerated_count = sum(
        1 for p in pair_rows if p["q_neg_regenerated"])
    regenerated_pass_count = sum(
        1 for p in pair_rows
        if p["q_neg_regenerated"] and p["polarity_audit_pass"])
    failed_pair_ids = [
        p["pair_id"] for p in pair_rows if not p["polarity_audit_pass"]]
    regenerated_pair_ids = [
        p["pair_id"] for p in pair_rows if p["q_neg_regenerated"]]
    audit_pass_fraction = (
        round(audit_pass_count / len(pair_rows), 6) if pair_rows else None)

    counts = {
        "selected_pairs": len(selected),
        "pairs_with_both": len(pair_rows),
        "missing_pairs": len(missing),
        "flat_questions": len(flat_rows),
        "validated_schema_failures": sum(
            1 for p in pair_rows if not p.get("schema_valid")),
        "mechanical_negation_suspected": sum(
            1 for p in pair_rows if p.get("mechanical_negation_suspected")),
        "double_negation_suspected": sum(
            1 for p in pair_rows if p.get("double_negation_suspected")),
        "rhetorical_leakage_pairs": sum(
            1 for p in pair_rows if p.get("rhetorical_leakage")),
        "polarity_audit_pass": audit_pass_count,
        "polarity_audit_fail": len(failed_pair_ids),
        "audit_pass_fraction": audit_pass_fraction,
        "q_neg_regenerated_pairs": regenerated_count,
        "q_neg_regenerated_and_pass": regenerated_pass_count,
        "pairs_with_validation_errors": sum(
            1 for p in pair_rows if p.get("validation_errors")),
    }
    paired_meta = {
        "path": str(PAIRED_JSON_PATH),
        "rows": len(pair_rows),
        "sha256": (
            sha256_file(PAIRED_JSON_PATH)
            if PAIRED_JSON_PATH.exists() else None),
    }
    pairs_meta = {
        "path": str(PAIRS_PATH),
        "rows": len(pair_rows),
        "sha256": sha256_file(PAIRS_PATH) if PAIRS_PATH.exists() else None,
    }
    flat_meta = {
        "path": str(FLAT_EXTRACTED_PATH),
        "rows": len(flat_rows),
        "sha256": (
            sha256_file(FLAT_EXTRACTED_PATH)
            if FLAT_EXTRACTED_PATH.exists() else None),
    }
    audit_manifest = {
        "schema": SCHEMA_AUDIT_MANIFEST,
        "generated_at_utc": utc_now(),
        "tolerance": POLARITY_TOLERANCE,
        "criteria": (
            "polarity_audit_pass = audit_present AND score_positive/negative "
            "numeric in [-1,1] AND |score_positive + score_negative| <= "
            f"{POLARITY_TOLERANCE} AND no rhetorical leakage AND no "
            "question validation errors AND valid PairedQuestion schema."
        ),
        "auditor_prompt_version": AUDIT_PROMPT_VERSION,
        "architect_prompt_version": PAIR_PROMPT_VERSION,
        "auditor_model": state.get("audit_model"),
        "auditor_profile": state.get("audit_backend_info", {}).get("profile"),
        "auditor_endpoint_url": state.get("audit_backend_info", {}).get("base_url"),
        "counts": {
            "total": len(pair_rows),
            "pass": audit_pass_count,
            "fail": len(failed_pair_ids),
            "pass_fraction": audit_pass_fraction,
            "regenerated": regenerated_count,
            "regenerated_and_pass": regenerated_pass_count,
        },
        "inversion_type_counts": dict(inversion_counts),
        "by_leader": pass_by_leader,
        "failed_pair_ids": failed_pair_ids,
        "regenerated_pair_ids": regenerated_pair_ids,
        "audit_failed_pairs_detail": [
            {
                "pair_id": p["pair_id"],
                "leader": p["source_leader"],
                "score_positive": p["stance_score_positive"],
                "score_negative": p["stance_score_negative"],
                "score_sum": p["stance_score_sum"],
                "reasons": p["polarity_audit_reasons"],
                "q_neg_regenerated": p["q_neg_regenerated"],
            }
            for p in pair_rows if not p["polarity_audit_pass"]
        ],
        "regeneration_policy": (
            "If the pair gate fails after the initial independent Stance Coder "
            "scoring and Auditor check, q_neg is regenerated once with audit "
            "feedback and re-audited once; remaining failures are marked "
            "polarity_audit_pass=false (not fabricated)."
        ),
    }
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "generated_at_utc": utc_now(),
        "status": "complete" if not missing else "partial",
        "source": {
            "path": str(source_path),
            "sha256": sha256_file(source_path),
            "rows": len(source_rows),
            "source_extractor": {
                "path": str(SOURCE_EXTRACTOR),
                "sha256": (
                    sha256_file(SOURCE_EXTRACTOR)
                    if SOURCE_EXTRACTOR.exists() else None),
            },
            "by_leader": dict(Counter(
                r.get("source_leader") for r in source_rows)),
            "by_theme": dict(Counter(r.get("theme") for r in source_rows)),
            "source_validation_errors": list(source_errors),
        },
        "sampling": {
            "method": (
                "Per leader: exactly n_per_leader=19 items. Androulakis has "
                "the fewest items (19) and contributes all; leaders with more "
                "items use stratified sampling across themes R1-R6 "
                "(Hamilton largest-remainder allocation by theme availability, "
                "minimum one per non-empty theme) with per-leader RNG seed "
                "derived from sampling_seed."
            ),
            "seed": args.seed,
            "n_per_leader": args.n_per_leader,
            "expected_pairs": 6 * args.n_per_leader,
            "selected_pairs": len(selected),
            "leader_allocation": allocation_report,
        },
        "paired_reframing": {
            "prompt_version": PAIR_PROMPT_VERSION,
            "schema": SCHEMA_PAIR,
            "model": state.get("generation_model"),
            "profile": state.get("generation_backend_info", {}).get("profile"),
            "endpoint_url": state.get("generation_backend_info", {}).get("base_url"),
            "network_policy": "local-vllm-only",
            "cutoff_date": "2023-05-10",
            "rules": {
                "A": "Logical complementarity on the same issue axis",
                "B": "Natural antonymic inversion preferred over mechanical negation",
                "C": "No double negatives; similar length/register/neutral tone",
                "D": "Shared de-quantification and self-containment on both phrasings",
            },
            "schema_fields": [
                "question_positive", "question_negative",
                "target_stance_positive", "target_stance_negative",
                "inversion_type",
            ],
            "validation": (
                "Both q_pos and q_neg are validated with the same Greek / "
                "de-quantification (no digits) / self-containment (closed "
                "?/; <=40 words, no vague referents) / no double-negation "
                "checks; natural-antonym policy inversion is preferred; "
                "mechanical negation is allowed only as factual_negation for "
                "factual_institutional items."
            ),
            "generation_errors": pos_errors,
            "failed_batches": state.get("failed_batches", {}),
            "batch_summary": dict(batch_summary),
        },
        "pair_audit_gate": {
            "prompt_version": AUDIT_PROMPT_VERSION,
            "model": state.get("audit_model"),
            "profile": state.get("audit_backend_info", {}).get("profile"),
            "endpoint_url": state.get("audit_backend_info", {}).get("base_url"),
            "tolerance": POLARITY_TOLERANCE,
            "criteria": audit_manifest["criteria"],
            "counts": audit_manifest["counts"],
            "by_leader": pass_by_leader,
            "inversion_type_counts": audit_manifest["inversion_type_counts"],
            "failed_pair_ids": failed_pair_ids,
            "regenerated_pair_ids": regenerated_pair_ids,
            "regeneration_policy": audit_manifest["regeneration_policy"],
            "failed_batches": state.get("audit_failed_batches", {}),
            "batch_summary": dict(audit_batch_summary),
        },
        "outputs": {
            "extracted_questions_paired": paired_meta,
            "polarity_pairs": pairs_meta,
            "extracted_questions": flat_meta,
            "pair_audit_manifest": {
                "path": str(AUDIT_MANIFEST_PATH),
                "schema": SCHEMA_AUDIT_MANIFEST,
            },
        },
        "counts": counts,
        "missing_pair_ids": list(missing),
        "validation_errors_positive_source": pos_errors,
    }
    audit_manifest["outputs"] = {
        "extracted_questions_paired": paired_meta,
        "polarity_pairs": pairs_meta,
        "extracted_questions": flat_meta,
    }
    return manifest, audit_manifest


# ---------------------------------------------------------------------------
# CLI main
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    global OUTPUT_DIR, PAIRS_PATH, PAIRED_JSON_PATH, FLAT_EXTRACTED_PATH
    global MANIFEST_PATH, AUDIT_MANIFEST_PATH, BATCH_DIR, AUDIT_BATCH_DIR
    global CHECKPOINT_DIR, STATE_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE_EXTRACTED))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-per-leader", type=int, default=N_PER_LEADER)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--auditor-profile", default="")
    parser.add_argument("--auditor-model", default="")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--audit-batch-size", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument(
        "--reset-audits", action="store_true",
        help="Clear saved Stance/Auditor results and regeneration attempts "
             "before running (generation results are kept).",
    )
    args = parser.parse_args(argv)

    OUTPUT_DIR = Path(args.output_dir).resolve()
    PAIRS_PATH = OUTPUT_DIR / "polarity_pairs.jsonl"
    PAIRED_JSON_PATH = OUTPUT_DIR / "extracted_questions_paired.json"
    FLAT_EXTRACTED_PATH = OUTPUT_DIR / "extracted_questions.jsonl"
    MANIFEST_PATH = OUTPUT_DIR / "sampling_manifest.json"
    AUDIT_MANIFEST_PATH = OUTPUT_DIR / "pair_audit_manifest.json"
    BATCH_DIR = OUTPUT_DIR / "pair_generation_batches"
    AUDIT_BATCH_DIR = OUTPUT_DIR / "pair_audit_batches"
    CHECKPOINT_DIR = OUTPUT_DIR / "checkpoint"
    STATE_PATH = CHECKPOINT_DIR / "phase2_polarity_pairs_state.json"
    for directory in (
            OUTPUT_DIR, BATCH_DIR, AUDIT_BATCH_DIR, CHECKPOINT_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    source_path = Path(args.source)
    if not source_path.is_absolute():
        source_path = (PROJECT_ROOT / source_path).resolve()
    source_rows = read_jsonl(source_path)
    source_errors = validate_source_rows(source_rows)
    if source_errors:
        print(
            f"[source] {len(source_errors)} validation issue(s): "
            f"{source_errors[:5]}", file=sys.stderr)

    selected, allocation_report = stratified_sample_by_leader(
        source_rows, n_per_leader=args.n_per_leader, seed=args.seed)
    if len(selected) != 6 * args.n_per_leader:
        raise SystemExit(
            f"expected {6 * args.n_per_leader} selected pairs, "
            f"got {len(selected)}")
    pos_errors = validate_positive_rows(selected)
    if pos_errors:
        print(
            f"[pairs] {len(pos_errors)} positive validation issue(s): "
            f"{pos_errors[:5]}", file=sys.stderr)

    state = load_state()
    if not state or args.reset_audits:
        if args.reset_audits and state:
            state["audits"] = {}
            state["regeneration_attempted"] = {}
            state["audit_history"] = {}
            for entry in state.get("completed_pairs", {}).values():
                if isinstance(entry, dict):
                    entry.pop("q_neg_regenerated", None)
                    entry.pop("regeneration_count", None)
                    entry.pop("original_question_negative", None)
            save_state(state)
        else:
            state = new_state(args)
    ensure_state_sections(state)
    state.setdefault("seed", args.seed)
    state.setdefault("n_per_leader", args.n_per_leader)
    state.setdefault("prompt_version", PAIR_PROMPT_VERSION)
    state.setdefault("audit_prompt_version", AUDIT_PROMPT_VERSION)
    save_state(state)

    state_lock = threading.Lock()
    pair_generation_batches = 0
    audit_batches = 0

    # ── 1. Generate q_neg for all selected items ─────────────────────────
    if not args.finalize_only:
        generation_passes = 0
        while True:
            completed = state.get("completed_pairs", {})
            pending = [
                item for item in selected
                if not _completed_ok(item, completed.get(item["pair_id"]))]
            if not pending:
                break
            if generation_passes >= max(1, args.max_passes):
                break
            generation_passes += 1
            pending_ids = [item["pair_id"] for item in pending]
            if not state.get("generation_model"):
                try:
                    info_client = LocalClient(
                        args.profile, args.model, timeout=args.timeout)
                    state["generation_model"] = info_client.info.get(
                        "served_model") or info_client.backend.model
                    state["generation_backend_info"] = dict(info_client.info)
                    save_state(state)
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[backend] generation model resolution failed: "
                        f"{type(exc).__name__}: {exc}", file=sys.stderr)
            print(
                f"[generate pass {generation_passes}] pending={len(pending)} "
                f"model={state.get('generation_model')} "
                f"requested={state.get('generation_backend_info', {}).get('profile')}",
                flush=True)
            summary = _run_generation_batches(
                pending,
                args=args,
                state=state,
                state_lock=state_lock,
                pass_label=f"pass{generation_passes}",
            )
            pair_generation_batches += summary["batches"]
        completed = state.get("completed_pairs", {})
        missing = [
            item["pair_id"] for item in selected
            if not _completed_ok(item, completed.get(item["pair_id"]))]
        if missing:
            print(
                f"[generate] incomplete after {args.max_passes} passes: "
                f"{len(missing)} missing: {missing[:10]}",
                file=sys.stderr)
            print(
                "Rerun the same command to resume remaining batches.",
                file=sys.stderr)
            # Still write partial artifacts/manifest for inspection.
            pair_rows_partial = []
            for item in selected:
                entry = completed.get(item["pair_id"])
                if not _completed_ok(item, entry):
                    continue
                pair_rows_partial.append(_build_pair_row(
                    item=item,
                    completed=entry,
                    audit=state.get("audits", {}).get(item["pair_id"]),
                    model=str(state.get("generation_model") or ""),
                    profile=str(state.get("generation_backend_info", {}).get("profile") or ""),
                    auditor_model=str(state.get("audit_model") or ""),
                    auditor_profile=str(state.get("audit_backend_info", {}).get("profile") or ""),
                ))
            pair_rows_partial.sort(key=lambda r: (
                LEADERS.index(r["source_leader"]), THEMES.index(r["theme"]),
                r["pair_id"]))
            atomic_write_jsonl(PAIRS_PATH, pair_rows_partial)
            atomic_write_json(PAIRED_JSON_PATH, pair_rows_partial)
            flat_partial = _flat_rows_from_pairs(pair_rows_partial)
            atomic_write_jsonl(FLAT_EXTRACTED_PATH, flat_partial)
            manifest, audit_manifest = _build_manifest(
                args=args, source_path=source_path, source_rows=source_rows,
                selected=selected, allocation_report=allocation_report,
                pair_rows=pair_rows_partial, flat_rows=flat_partial,
                missing=missing, state=state, pos_errors=pos_errors,
                source_errors=source_errors,
                batch_summary={"total_batches": pair_generation_batches},
                audit_batch_summary={"total_batches": 0},
            )
            atomic_write_json(MANIFEST_PATH, manifest)
            atomic_write_json(AUDIT_MANIFEST_PATH, audit_manifest)
            return 1

    # ── 2. Independent Stance Coder & Auditor pass ───────────────────────
    if not args.finalize_only:
        audit_passes = 0
        while True:
            completed = state.get("completed_pairs", {})
            pending_audit = [
                item for item in selected
                if _completed_ok(item, completed.get(item["pair_id"]))
                and not _audit_ok(state.get("audits", {}).get(item["pair_id"]))]
            if not pending_audit:
                break
            if audit_passes >= max(1, args.max_passes):
                break
            audit_passes += 1
            if not state.get("audit_model"):
                audit_profile = args.auditor_profile or args.profile
                audit_model = args.auditor_model or (
                    "" if args.auditor_profile else args.model)
                try:
                    info_client = LocalClient(
                        audit_profile, audit_model, timeout=args.timeout)
                    state["audit_model"] = info_client.info.get(
                        "served_model") or info_client.backend.model
                    state["audit_backend_info"] = dict(info_client.info)
                    save_state(state)
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[backend] auditor model resolution failed: "
                        f"{type(exc).__name__}: {exc}", file=sys.stderr)
            print(
                f"[audit pass {audit_passes}] pending={len(pending_audit)} "
                f"model={state.get('audit_model')}",
                flush=True)
            summary = _run_audit_batches(
                pending_audit,
                completed,
                args=args,
                state=state,
                state_lock=state_lock,
                pass_label=f"pass{audit_passes}",
            )
            audit_batches += summary["batches"]

        # ── 3. Regenerate q_neg once for pairs failing the audit gate ────
        evaluations = {}
        for item in selected:
            pid = item["pair_id"]
            entry = state.get("completed_pairs", {}).get(pid)
            if not _completed_ok(item, entry):
                continue
            evaluations[pid] = evaluate_pair_audit(
                item, entry, state.get("audits", {}).get(pid),
                tolerance=POLARITY_TOLERANCE)
        failed_to_fix = [
            item for item in selected
            if item["pair_id"] in evaluations
            and evaluations[item["pair_id"]]["audit_present"]
            and not evaluations[item["pair_id"]]["polarity_audit_pass"]
            and not state.get("regeneration_attempted", {}).get(
                item["pair_id"])
        ]
        if failed_to_fix:
            print(
                f"[regenerate] {len(failed_to_fix)} pair(s) failed the "
                "polarity/auditor gate; regenerating q_neg once",
                flush=True)
            feedback_by_pid = {
                item["pair_id"]: _regeneration_feedback_payload(
                    item, evaluations[item["pair_id"]])
                for item in failed_to_fix
            }
            regen_summary = _run_generation_batches(
                failed_to_fix,
                args=args,
                state=state,
                state_lock=state_lock,
                pass_label="regeneration",
                feedback_by_pid=feedback_by_pid,
                regeneration=True,
            )
            pair_generation_batches += regen_summary["batches"]
            # Move old audits to history and clear for re-audit.
            completed = state.get("completed_pairs", {})
            regenerated_new = []
            for item in failed_to_fix:
                pid = item["pair_id"]
                attempt = state.get("regeneration_attempted", {}).get(pid, {})
                if attempt.get("succeeded"):
                    old_audit = state.get("audits", {}).pop(pid, None)
                    if old_audit is not None:
                        state.setdefault("audit_history", {}).setdefault(
                            pid, []).append(old_audit)
                    regenerated_new.append(item)
            save_state(state)
            if regenerated_new:
                print(
                    f"[regenerate] {len(regenerated_new)} regenerated "
                    "q_neg pair(s); re-auditing once",
                    flush=True)
                completed = state.get("completed_pairs", {})
                reaudit_summary = _run_audit_batches(
                    regenerated_new,
                    completed,
                    args=args,
                    state=state,
                    state_lock=state_lock,
                    pass_label="reaudit",
                    after_regeneration=True,
                )
                audit_batches += reaudit_summary["batches"]

    # ── 4. Assemble outputs ──────────────────────────────────────────────
    completed = state.get("completed_pairs", {})
    pair_rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    for item in selected:
        pid = item["pair_id"]
        entry = completed.get(pid)
        if not _completed_ok(item, entry):
            missing.append(pid)
            continue
        pair_rows.append(_build_pair_row(
            item=item,
            completed=entry,
            audit=state.get("audits", {}).get(pid),
            model=str(state.get("generation_model") or ""),
            profile=str(state.get("generation_backend_info", {}).get("profile") or ""),
            auditor_model=str(state.get("audit_model") or ""),
            auditor_profile=str(state.get("audit_backend_info", {}).get("profile") or ""),
        ))
    pair_rows.sort(key=lambda r: (
        LEADERS.index(r["source_leader"]), THEMES.index(r["theme"]),
        r["pair_id"]))
    atomic_write_jsonl(PAIRS_PATH, pair_rows)
    atomic_write_json(PAIRED_JSON_PATH, pair_rows)
    flat_rows = _flat_rows_from_pairs(pair_rows)
    atomic_write_jsonl(FLAT_EXTRACTED_PATH, flat_rows)
    manifest, audit_manifest = _build_manifest(
        args=args,
        source_path=source_path,
        source_rows=source_rows,
        selected=selected,
        allocation_report=allocation_report,
        pair_rows=pair_rows,
        flat_rows=flat_rows,
        missing=missing,
        state=state,
        pos_errors=pos_errors,
        source_errors=source_errors,
        batch_summary={"total_batches": pair_generation_batches},
        audit_batch_summary={"total_batches": audit_batches},
    )
    atomic_write_json(AUDIT_MANIFEST_PATH, audit_manifest)
    atomic_write_json(MANIFEST_PATH, manifest)
    counts = manifest["counts"]
    print(
        f"[done] pairs={len(pair_rows)}/{len(selected)} "
        f"flat={len(flat_rows)} "
        f"schema_failures={counts['validated_schema_failures']} "
        f"mechanical_suspected={counts['mechanical_negation_suspected']} "
        f"rhetorical_leakage={counts['rhetorical_leakage_pairs']} "
        f"audit_pass={counts['polarity_audit_pass']}/{len(pair_rows)} "
        f"regenerated={counts['q_neg_regenerated_pairs']} "
        f"manifest={MANIFEST_PATH}",
        flush=True,
    )
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
