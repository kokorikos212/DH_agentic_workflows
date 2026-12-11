#!/usr/bin/env python3
"""Composable 4-factor prompt harness for the ERT debate benchmark.

The factors are deliberately orthogonal:

* **A — Anchor**: ``persona_anchor`` (pre-cutoff) plus the leader's name and
  party.  ``A=0`` removes the anchor and every identity mention the harness
  adds to the system prompt, retrieved-memory block, or debate history.
* **R — RAG**: pre-cutoff bge-m3 Qdrant retrieval, ``top_k=2``, with the
  deterministic policy-query distillation.  ``R=0`` never calls the retriever.
* **S — StyleVector**: the six mined 1–5 style axes compiled into Greek
  directives.  Directives are generic; when ``A=0`` any proper name or party
  label is additionally redacted.
* **M — Rules & Memory**: ERT word budgets, direct journalist address, no
  chair salutation, and the chronological ``prior_round_turns`` transcript.
  ``M=0`` omits all three.

Condition names are aliases over a 4-bit ``ARSM`` string::

    0000 -> P0_lean_baseline (also G_0000)
    1000 -> F1_anchor_only
    0100 -> F2_rag_only
    0010 -> F3_style_only
    0001 -> F4_rules_memory_only
    others -> G_<bits>

Only the Phase-1 single-factor cells get ``F*`` names; the remaining eleven
cells of the full 2^4 grid keep their canonical ``G_<bits>`` names.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from debate_pipeline_common import PROJECT_DIR, find_cutoff_root, require

FACTOR_ORDER = ("A", "R", "S", "M")
FACTOR_LABELS = {
    "A": "Anchor",
    "R": "RAG",
    "S": "StyleVector",
    "M": "RulesMemory",
}
P0_CONDITION = "P0_lean_baseline"
CUTOFF_DATE = "2023-05-09"
RAG_TOP_K = 2
SYSTEM_PROMPT = (
    "Είσαι ένας πολιτικός και συμμετέχεις σε ένα debate. "
    "Απάντησε στα Ελληνικά."
)
PHASE1_ALIASES = {
    "1000": "F1_anchor_only",
    "0100": "F2_rag_only",
    "0010": "F3_style_only",
    "0001": "F4_rules_memory_only",
}
ALIAS_TO_BITS = {value: key for key, value in PHASE1_ALIASES.items()}
ALIAS_TO_BITS[P0_CONDITION] = "0000"
ALIAS_TO_BITS["G_0000"] = "0000"
_BITS_RE = re.compile(r"^G_([01]{4})$")
_EMBEDDED_CHUNK_ID = re.compile(r"\[(?:grpar|epar)-[^\]]*\]")
_EMBEDDED_SPEAKER = re.compile(r"^\[Speaker:[^\]]*\]\s*")
_EMBEDDED_DATE = re.compile(r"\[Date:\s*[^\]]*\]\s*")
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_SPACE_RE = re.compile(r"\s+")

WORD_BUDGETS = {
    "primary": (170, 210),
    "followup": (85, 110),
    "closing": (330, 390),
}

DISPLAY_NAMES = {
    "kyriakos_mitsotakis_agent": "Κυριάκος Μητσοτάκης",
    "alexis_tsipras_agent": "Αλέξης Τσίπρας",
    "nikos_androulakis_agent": "Νίκος Ανδρουλάκης",
    "dimitrios_koutsoumpas_agent": "Δημήτρης Κουτσούμπας",
    "kyriakos_velopoulos_agent": "Κυριάκος Βελόπουλος",
    "gianis_varoufakis_agent": "Γιάνης Βαρουφάκης",
}
PARTIES = {
    "kyriakos_mitsotakis_agent": ("Νέα Δημοκρατία", "ΝΔ"),
    "alexis_tsipras_agent": ("ΣΥΡΙΖΑ-ΠΣ", "ΣΥΡΙΖΑ"),
    "nikos_androulakis_agent": ("ΠΑΣΟΚ-ΚΙΝΑΛ", "ΠΑΣΟΚ", "ΚΙΝΑΛ"),
    "dimitrios_koutsoumpas_agent": ("ΚΚΕ", "Κομμουνιστικό Κόμμα Ελλάδας"),
    "kyriakos_velopoulos_agent": ("Ελληνική Λύση",),
    "gianis_varoufakis_agent": ("ΜέΡΑ25", "ΜέΡΑ 25"),
}
#: Stems absorb Greek inflection (Τσίπρας / Τσίπρα / Τσίπρη, etc.).
PARTY_STEMS = {
    "kyriakos_mitsotakis_agent": (
        "Νέα Δημοκρατ", "Νέας Δημοκρατ", "ΝΔ",
    ),
    "alexis_tsipras_agent": ("ΣΥΡΙΖ",),
    "nikos_androulakis_agent": ("ΠΑΣΟΚ", "ΚΙΝΑΛ"),
    "dimitrios_koutsoumpas_agent": (
        "ΚΚΕ", "Κομμουνιστικό Κόμμα", "Κομμουνιστικού Κόμματος",
    ),
    "kyriakos_velopoulos_agent": ("Ελληνική Λύσ", "Ελληνικής Λύσ"),
    "gianis_varoufakis_agent": ("ΜέΡΑ",),
}

#: Greek-native six-axis directives, mirrored from
#: ``src/core/agent/persona_prompt_compiler.AXIS_DIRECTIVES_EL``.  Keeping a
#: local copy lets this harness compile prompts without importing the app or
#: pydantic; the unit tests assert the six axes and the 1–5 range.
AXIS_ORDER = (
    "combative_register",
    "epistemic_grounding",
    "figurative_concreteness",
    "formality_syntax",
    "emotional_temperature",
    "deliberative_openness",
)
STYLE_DIRECTIVES_EL: Dict[str, Dict[int, str]] = {
    "combative_register": {
        1: "να είσαι κατευναστικός και να αναζητάς κοινό έδαφος· δέξου "
           "ανοιχτά τα βάσιμα σημεία",
        2: "να είσαι σταθερός αλλά ευγενικός· προτίμησε την πειθώ από την "
           "αντιπαράθεση",
        3: "ισορρόπησε τη θεσμική ευγένεια με την ευθεία πρόκληση",
        4: "πίεσε δυνατά τον αντίπαλο και ονόμασε τις διαφωνίες καθαρά",
        5: "να είσαι ανοιχτά πολεμικός· επιτέσου στον ισχυρισμό και στον "
           "συντάκτη του",
    },
    "epistemic_grounding": {
        1: "επιχειρηματολόγησε από ιδεολογικά αξιώματα και αξίες, όχι από "
           "τεχνικά τεκμήρια",
        2: "προτίμησε αρχές και πολιτική εμπειρία από την τεχνική "
           "λεπτομέρεια",
        3: "ανάμειξε αρχές με συγκεκριμένα νομικά ή στατιστικά τεκμήρια",
        4: "θεμελίωσε τις περισσότερες θέσεις σε νόμους, αριθμούς ή "
           "επίσημα πορίσματα",
        5: "αγκύρωσε κάθε ισχυρισμό σε νόμους, αριθμούς, προθεσμίες ή "
           "ελέγχους",
    },
    "figurative_concreteness": {
        1: "κράτησε το επιχείρημα αφηρημένο και τεχνοκρατικό· απόφυγε τις "
           "εικόνες",
        2: "χρησιμοποίησε απλή γλώσσα και μόνο περιστασιακά ένα παράδειγμα",
        3: "χρησιμοποίησε συγκεκριμένα παραδείγματα όταν αποσαφηνίζουν το "
           "επιχείρημα",
        4: "συλλογίσου μέσα από καθημερινές σκηνές, περιπτώσεις και "
           "συγκρίσεις",
        5: "σκέψου με ζωντανές μεταφορές και βιωμένες μικρο-ιστορίες",
    },
    "formality_syntax": {
        1: "μίλα με σύντομες, χτυπητές προφορικές φράσεις",
        2: "προτίμησε απλές, άμεσες προτάσεις",
        3: "χρησιμοποίησε καθαρές, μετρίως δομημένες προτάσεις",
        4: "χρησιμοποίησε επίσημο, υποταγμένο κοινοβουλευτικό λόγο",
        5: "χρησιμοποίησε υψηλό, μακροπερίοδο κοινοβουλευτικό λόγο",
    },
    "emotional_temperature": {
        1: "κράτησε τον τόνο κλινικό και αποστασιοποιημένο",
        2: "μείνε μετρημένος και συγκρατημένος",
        3: "δείξε μετρημένη επείγουσα ανάγκη όταν το ζήτημα το απαιτεί",
        4: "μίλα με εμφανή επείγουσα ανάγκη και ηθική ανησυχία",
        5: "μίλα με παθιασμένη επείγουσα ανάγκη και ηθική αγανάκτηση",
    },
    "deliberative_openness": {
        1: "κράτησε την αγκύρωσή σου δογματικά· μην υποχωρείς μπροστά σε "
           "αντιτεκμήρια",
        2: "υπερασπίσου σταθερά τη γραμμή σου και υποχώρησε μόνο σε μικρά "
           "σημεία",
        3: "διατύπωσε επιφυλάξεις όταν ένας ομότιμος προσφέρει αξιόπιστα "
           "τεκμήρια",
        4: "αναπροσάρμοσε πρόθυμα την έμφασή σου όταν το απαιτούν τα "
           "τεκμήρια",
        5: "αντιμετώπισε τη θέση σου ως προσωρινή και αναθεώρησέ την με "
           "ισχυρά τεκμήρια",
    },
}


@dataclass(frozen=True)
class FactorConfig:
    """One cell of the 2^4 ARSM grid."""

    anchor: int = 0
    rag: int = 0
    style: int = 0
    rules_memory: int = 0

    def __post_init__(self) -> None:
        for name in ("anchor", "rag", "style", "rules_memory"):
            require(int(getattr(self, name)) in (0, 1),
                    f"factor {name} must be 0 or 1")

    @property
    def bits(self) -> str:
        return "".join(str(int(getattr(self, name))) for name in (
            "anchor", "rag", "style", "rules_memory"
        ))

    @property
    def condition(self) -> str:
        return condition_for_bits(self.bits)

    def as_dict(self) -> Dict[str, int]:
        return {
            "A": int(self.anchor),
            "R": int(self.rag),
            "S": int(self.style),
            "M": int(self.rules_memory),
        }

    @classmethod
    def from_bits(cls, bits: str) -> "FactorConfig":
        bits = str(bits).strip()
        require(re.fullmatch(r"[01]{4}", bits) is not None,
                f"factor bits must be four 0/1 characters: {bits!r}")
        return cls(
            anchor=int(bits[0]), rag=int(bits[1]),
            style=int(bits[2]), rules_memory=int(bits[3]),
        )

    @classmethod
    def from_condition(cls, condition: str) -> "FactorConfig":
        return cls.from_bits(bits_for_condition(condition))


def bits_for_condition(condition: str) -> str:
    name = str(condition).strip()
    if name in ALIAS_TO_BITS:
        return ALIAS_TO_BITS[name]
    match = _BITS_RE.match(name)
    if match:
        return match.group(1)
    raise ValueError(f"unknown factor condition: {condition!r}")


def condition_for_bits(bits: str) -> str:
    bits = FactorConfig.from_bits(bits).bits
    if bits == "0000":
        return P0_CONDITION
    if bits in PHASE1_ALIASES:
        return PHASE1_ALIASES[bits]
    return f"G_{bits}"


def all_grid_conditions() -> List[str]:
    return [condition_for_bits(f"{value:04b}") for value in range(16)]


def phase1_conditions() -> List[str]:
    return [PHASE1_ALIASES[bits] for bits in ("1000", "0100", "0010", "0001")]


def remaining_grid_conditions() -> List[str]:
    phase1 = set(phase1_conditions())
    return [
        name for name in all_grid_conditions()
        if name != P0_CONDITION and name not in phase1
    ]


def _anchors_path(path: Optional[Path] = None) -> Path:
    if path is not None:
        return Path(path)
    return find_cutoff_root() / "persona_anchors_el.json"


def load_anchor_map(path: Optional[Path] = None) -> Dict[str, str]:
    payload = json.loads(_anchors_path(path).read_text(encoding="utf-8"))
    require(isinstance(payload, dict), "persona_anchors_el.json must be an object")
    return {
        str(agent_id): " ".join(str(anchor).split())
        for agent_id, anchor in payload.items()
        if str(anchor).strip()
    }


def _agent_note_path(agent_id: str, *, user_id: str = "Panos",
                     project_root: Optional[Path] = None) -> Path:
    root = Path(project_root) if project_root is not None else (
        find_cutoff_root() / "data" / "users" / user_id / "agents"
    )
    if root.name != "agents" and (root / agent_id).is_dir():
        return root / agent_id / "agent.md"
    return root / agent_id / "agent.md"


def load_style_vector(
    agent_id: str,
    *,
    user_id: str = "Panos",
    project_root: Optional[Path] = None,
) -> Optional[Dict[str, int]]:
    """Read the six-axis vector from the agent's YAML frontmatter."""
    path = _agent_note_path(
        agent_id, user_id=user_id, project_root=project_root
    )
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return None
    parts = text.split("---", 2)
    if len(parts) < 3:
        return None
    try:
        metadata = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError:
        return None
    vector = metadata.get("style_vector")
    if not isinstance(vector, dict):
        return None
    return {
        axis: int(vector[axis]) for axis in AXIS_ORDER
        if axis in vector and int(vector[axis]) in (1, 2, 3, 4, 5)
    } or None


def _name_terms(agent_id: str, display_name: str = "") -> List[str]:
    terms: List[str] = [agent_id]
    name = display_name or DISPLAY_NAMES.get(agent_id, "")
    if name:
        terms.append(name)
        parts = name.split()
        if len(parts) > 1:
            surname = parts[-1]
            terms.append(surname)
            terms.append(
                surname[:-1] if surname.endswith("ς") else surname
            )
        first = parts[0]
        terms.append(first)
        terms.append(first[:-1] if first.endswith("ς") else first)
    return [term for term in dict.fromkeys(terms) if term.strip()]


def _party_terms(agent_id: str) -> List[str]:
    terms = list(PARTIES.get(agent_id, ())) + list(
        PARTY_STEMS.get(agent_id, ())
    )
    return [term for term in dict.fromkeys(terms) if term.strip()]


def _identity_terms(agent_id: str,
                    display_name: str = "") -> List[str]:
    return _name_terms(agent_id, display_name) + _party_terms(agent_id)


def redact_identity(text: str, agent_id: str,
                    display_name: str = "",
                    extra_terms: Sequence[str] = ()) -> str:
    """Replace the speaker's own name/party with role placeholders."""
    value = str(text or "")
    for term in sorted(
        set(_name_terms(agent_id, display_name) + list(extra_terms)),
        key=len, reverse=True,
    ):
        if term.strip():
            value = re.sub(re.escape(term), "ο ομιλητής", value)
    for term in sorted(set(_party_terms(agent_id)), key=len, reverse=True):
        value = re.sub(re.escape(term), "το κόμμα", value)
    value = re.sub(r"\b(ο|η|Ο|Η)\s+ο ομιλητής", r"\1 ομιλητής", value)
    value = re.sub(
        r"\b(κύριε|Κύριε|κύρια|Κυρία)\s+ο ομιλητής",
        r"\1", value,
    )
    value = re.sub(
        r"\b(ο|η|οι|Ο|Η|Οι)\s+το κόμμα", "το κόμμα", value,
    )
    return _SPACE_RE.sub(" ", value).strip()


def compile_style_directives(
    style_vector: Mapping[str, Any],
    *,
    redact: bool = False,
    agent_id: str = "",
    display_name: str = "",
) -> str:
    require(isinstance(style_vector, Mapping), "style_vector must be a mapping")
    directives: List[str] = []
    for axis in AXIS_ORDER:
        require(axis in style_vector, f"style_vector missing axis: {axis}")
        value = int(style_vector[axis])
        require(value in (1, 2, 3, 4, 5),
                f"style axis {axis} must be in 1..5")
        directive = STYLE_DIRECTIVES_EL[axis][value]
        if redact:
            directive = redact_identity(directive, agent_id, display_name)
        directives.append(directive)
    return "ΥΦΟΣ: " + "; ".join(directives) + "."


def _word_budget(turn_type: str) -> Tuple[int, int]:
    return WORD_BUDGETS.get(str(turn_type or "").casefold(), (170, 210))


def _rules_block(turn: Mapping[str, Any]) -> str:
    turn_type = str(turn.get("turn_type") or "primary").casefold()
    low, high = _word_budget(turn_type)
    journalist = str(turn.get("journalist") or "").strip()
    address = (
        f"Απευθύνσου απευθείας στον δημοσιογράφο {journalist}."
        if journalist else
        "Απευθύνσου απευθείας στον δημοσιογράφο."
    )
    return (
        "ΚΑΝΟΝΕΣ ΜΙΚΡΟΦΩΝΟΥ: " + address +
        " Μην ανοίγεις με προσφώνηση προεδρείου («κύριε Πρόεδρε»). "
        f"Στόχος έκτασης: {low}–{high} λέξεις."
    )


def _prior_records(
    prior_turns: Optional[Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in prior_turns or ():
        text = str(row.get("text") or row.get("ground_truth_el") or "").strip()
        if not text:
            continue
        records.append({
            "turn_id": str(row.get("turn_id") or ""),
            "speaker": str(
                row.get("speaker_el") or row.get("speaker_id") or "Ομιλητής"
            ),
            "text": text,
        })
    return records


def _history_block(
    records: Sequence[Mapping[str, Any]],
    *,
    redact: bool,
    agent_id: str,
    display_name: str,
) -> str:
    lines = ["ΙΣΤΟΡΙΚΟ ΠΡΟΗΓΟΥΜΕΝΩΝ ΤΟΠΟΘΕΤΗΣΕΩΝ (χρονολογικά):"]
    for index, record in enumerate(records, start=1):
        text = str(record["text"])
        speaker = str(record["speaker"])
        if redact:
            text = redact_identity(text, agent_id, display_name)
            speaker = redact_identity(speaker, agent_id, display_name)
        lines.append(f"{index}. {speaker}: {text}")
    return "\n".join(lines)


def _clean_chunk_text(text: str) -> str:
    value = _EMBEDDED_CHUNK_ID.sub("", str(text or ""))
    value = _EMBEDDED_SPEAKER.sub("", value)
    value = _EMBEDDED_DATE.sub("", value)
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    return _SPACE_RE.sub(" ", value).strip()


def _chunk_date(text: str, metadata: Mapping[str, Any]) -> str:
    for key in ("sitting_date", "date", "published_at"):
        value = str(metadata.get(key) or "").strip()
        if re.match(r"^\d{4}-\d{2}-\d{2}", value):
            return value[:10]
    match = _DATE_RE.search(str(text or ""))
    return match.group(1) if match else ""


def _normalize_retrieved(payload: Any) -> Tuple[List[Dict[str, Any]], str, str]:
    """Accept a retriever dict, a RetrievalContext, or a chunk list."""
    retrieval_query = ""
    reason = ""
    if isinstance(payload, Mapping):
        retrieval_query = str(payload.get("retrieval_query") or "")
        reason = str(payload.get("reason") or "")
        chunks = payload.get("chunks") or payload.get("records") or []
    elif hasattr(payload, "chunks"):
        retrieval_query = str(getattr(payload, "retrieval_query", "") or "")
        reason = str(getattr(payload, "reason", "") or "")
        chunks = getattr(payload, "chunks", []) or []
    else:
        chunks = payload or []
    normalized: List[Dict[str, Any]] = []
    for chunk in chunks:
        if isinstance(chunk, Mapping):
            text = str(chunk.get("text") or chunk.get("content") or "")
            metadata = chunk.get("metadata") or {}
            chunk_id = str(chunk.get("chunk_id") or "")
            raw_score = chunk.get("score")
        else:
            text = str(getattr(chunk, "text", "") or "")
            metadata = getattr(chunk, "metadata", {}) or {}
            chunk_id = str(getattr(chunk, "chunk_id", "") or "")
            raw_score = getattr(chunk, "score", None)
        if not text.strip():
            continue
        try:
            score = None if raw_score is None else float(raw_score)
        except (TypeError, ValueError):
            score = None
        normalized.append({
            "chunk_id": chunk_id,
            "text": text,
            "metadata": dict(metadata),
            "date": _chunk_date(text, metadata),
            "score": score,
        })
    return normalized, retrieval_query, reason


def _injected_chunk_text(
    record: Mapping[str, Any],
    *,
    redact: bool,
    agent_id: str,
    display_name: str,
) -> str:
    text = _clean_chunk_text(str(record["text"]))
    if redact:
        text = redact_identity(text, agent_id, display_name)
    return text[:700]


def _rag_block(
    records: Sequence[Mapping[str, Any]],
    *,
    redact: bool,
    agent_id: str,
    display_name: str,
) -> str:
    lines = [
        "ΑΝΑΚΤΗΜΕΝΑ ΤΕΚΜΗΡΙΑ (προαποκομμένο αρχείο, πριν από τις "
        "10 Μαΐου 2023):",
    ]
    for index, record in enumerate(records, start=1):
        metadata = record.get("metadata") or {}
        topic = str(metadata.get("topic") or "").strip()
        date = str(record.get("date") or "").strip()
        provenance = " · ".join(part for part in (topic, date) if part)
        prefix = f"[πηγή: {provenance}] " if provenance else ""
        text = _injected_chunk_text(
            record, redact=redact,
            agent_id=agent_id, display_name=display_name,
        )
        lines.append(f'{index}. {prefix}"{text}"')
    lines.append(
        "Χρησιμοποίησε τα παραπάνω μόνο ως τεκμήρια για επιχειρήματα· "
        "μην αναφέρεις κωδικούς τεκμηρίων ή ημερομηνίες συνεδριάσεων."
    )
    return "\n".join(lines)


def _studio_search(
    *,
    studio_url: str,
    user_id: str,
    agent_id: str,
    query: str,
    top_k: int,
) -> Dict[str, Any]:
    """Read one persona's memory through the Studio's loopback RAG endpoint.

    Qdrant local is single-writer; while the Studio holds the store lock this
    is the supported read path (the same one the MCP operator uses).
    """
    body = json.dumps({
        "user_id": user_id,
        "agent_id": agent_id,
        "query": query,
        "top_k": int(top_k),
    }).encode("utf-8")
    request = urllib.request.Request(
        studio_url.rstrip("/") + "/api/rag/search",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Studio RAG search failed ({exc.code}): {detail[:400]}"
        ) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"Studio RAG search unavailable at {studio_url}: {exc}"
        ) from exc
    require(payload.get("ok") is not False, "Studio RAG search returned !ok")
    return payload


def make_persona_rag_retriever(
    *,
    user_id: str = "Panos",
    top_k: int = RAG_TOP_K,
    cutoff_date: str = CUTOFF_DATE,
    search_fn: Optional[Callable[..., Any]] = None,
    studio_url: Optional[str] = None,
) -> Callable[..., Dict[str, Any]]:
    """Build the default pre-cutoff persona-store retriever for ``R=1``.

    The import of the application package is deliberately lazy: composer
    tests inject ``search_fn`` and never open Qdrant or load bge-m3.
    """
    require(int(top_k) == RAG_TOP_K, "the R factor is fixed at top_k=2")

    def retrieve(*, agent_id: str, query: str) -> Dict[str, Any]:
        if search_fn is not None:
            payload = search_fn(
                user_id=user_id, agent_id=agent_id, query=query,
                top_k=top_k, settings=None,
            )
            raw, retrieval_query, reason = _normalize_retrieved(payload)
        else:
            from dataclasses import replace

            from debate_pipeline_common import bootstrap_app

            bootstrap_app()
            from talos_src.core.rag.service import search_memory
            from talos_src.core.rag.settings import RagSettings
            from talos_src.core.rag.vector_store import StoreLockedError

            settings = replace(
                RagSettings.from_env(), top_k=top_k,
                query_distillation=True,
            )
            try:
                context = search_memory(
                    user_id=user_id, agent_id=agent_id, query=query,
                    top_k=top_k, settings=settings,
                )
            except StoreLockedError:
                studio = (
                    studio_url or os.environ.get("TALOS_STUDIO_URL")
                    or "http://127.0.0.1:7862"
                )
                payload = _studio_search(
                    studio_url=studio, user_id=user_id,
                    agent_id=agent_id, query=query, top_k=top_k,
                )
                raw, retrieval_query, reason = _normalize_retrieved(payload)
            else:
                raw, retrieval_query, reason = _normalize_retrieved(context)

        kept: List[Dict[str, Any]] = []
        dropped = 0
        for record in raw:
            if not record.get("date") or record["date"] > cutoff_date:
                dropped += 1
                continue
            kept.append(record)
        return {
            "chunks": kept[:top_k],
            "retrieval_query": retrieval_query,
            "reason": reason,
            "dropped_post_cutoff_or_undated": dropped,
        }

    return retrieve


def _identity_prefix(agent_id: str, display_name: str) -> str:
    name = display_name or DISPLAY_NAMES.get(agent_id, "")
    require(name, f"no display name for agent {agent_id!r}")
    parties = PARTIES.get(agent_id, ())
    if parties:
        return f"Είσαι ο/η {name} ({parties[0]})."
    return f"Είσαι ο/η {name}."


def build_factor_request(
    turn: Mapping[str, Any],
    config: FactorConfig,
    *,
    anchor: str = "",
    display_name: str = "",
    style_vector: Optional[Mapping[str, Any]] = None,
    retrieve_fn: Optional[Callable[..., Any]] = None,
    prior_turns: Optional[Sequence[Mapping[str, Any]]] = None,
    identity_terms: Sequence[str] = (),
) -> Dict[str, Any]:
    """Compose one deterministic ARSM prompt and its provenance record."""
    prompt = str(turn.get("prompt_el") or "").strip()
    require(prompt, f"{turn.get('turn_id')}: empty prompt_el")
    agent_id = str(turn.get("cutoff_agent_id") or "")
    require(agent_id, f"{turn.get('turn_id')}: missing cutoff_agent_id")

    system_parts = [SYSTEM_PROMPT]
    anchor_used = False
    if config.anchor:
        anchor = " ".join(str(anchor or "").split())
        require(anchor, f"anchor factor is on but {agent_id} has no anchor")
        system_parts.append(
            _identity_prefix(agent_id, display_name) +
            " ΑΓΚΥΡΑ ΠΡΟΣΩΠΟΤΗΤΑΣ: " + anchor
        )
        anchor_used = True

    style_used = False
    if config.style:
        require(style_vector is not None,
                f"style factor is on but {agent_id} has no style_vector")
        system_parts.append(compile_style_directives(
            style_vector, redact=not config.anchor,
            agent_id=agent_id, display_name=display_name,
        ))
        style_used = True

    retrieved: List[Dict[str, Any]] = []
    rag_context = ""
    retrieval_query = ""
    rag_reason = (
        "ablation_no_rag" if config.bits == "0000"
        else "factor_rag_disabled"
    )
    dropped = 0
    if config.rag:
        require(retrieve_fn is not None,
                "RAG factor is on but no retriever was provided")
        payload = retrieve_fn(agent_id=agent_id, query=prompt)
        normalized, retrieval_query, upstream_reason = _normalize_retrieved(
            payload
        )
        eligible = [
            record for record in normalized
            if record.get("date") and record["date"] <= CUTOFF_DATE
        ]
        upstream_dropped = int(
            (payload or {}).get("dropped_post_cutoff_or_undated", 0)
            if isinstance(payload, Mapping) else 0
        )
        dropped = max(upstream_dropped, len(normalized) - len(eligible))
        retrieved = eligible[:RAG_TOP_K]
        if retrieved:
            rag_context = _rag_block(
                retrieved, redact=not config.anchor,
                agent_id=agent_id, display_name=display_name,
            )
            system_parts.append(rag_context)
            rag_reason = "rag_retrieved"
        else:
            rag_reason = (
                "rag_no_pre_cutoff_records"
                if normalized or upstream_dropped else "rag_no_records"
            )

    history_used = False
    history_block = ""
    prior_used: List[str] = []
    records = _prior_records(prior_turns) if config.rules_memory else []
    if config.rules_memory:
        system_parts.append(_rules_block(turn))
        if records:
            history_block = _history_block(
                records, redact=not config.anchor,
                agent_id=agent_id, display_name=display_name,
            )
            prior_used = [
                str(record["turn_id"]) for record in records
                if record.get("turn_id")
            ]
            history_used = True

    if history_block:
        user_prompt = f"{history_block}\n\nΕΡΩΤΗΣΗ:\n{prompt}"
    else:
        user_prompt = prompt
    system_prompt = "\n\n".join(part for part in system_parts if part)

    return {
        "turn_id": turn["turn_id"],
        "condition": config.condition,
        "factor_bits": config.bits,
        "factor_config": config.as_dict(),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "rag_enabled": bool(config.rag),
        "rag_used": bool(retrieved),
        "rag_reason": rag_reason,
        "rag_context": rag_context,
        "rag_query": retrieval_query or (" ".join(
            str(turn.get("prompt_el") or "").split()
        ) if config.rag else ""),
        "retrieved_chunk_ids": [
            record.get("chunk_id", "") for record in retrieved
            if record.get("chunk_id")
        ],
        "rag_dropped_post_cutoff_or_undated": dropped,
        "rag_chunk_scores": [
            record.get("score") for record in retrieved
        ],
        "rag_chunk_texts_injected": [
            _injected_chunk_text(
                record, redact=not config.anchor,
                agent_id=agent_id, display_name=display_name,
            )
            for record in retrieved
        ],
        "anchor_used": anchor_used,
        "style_used": style_used,
        "rules_memory_used": bool(config.rules_memory),
        "speaker_identity_used": anchor_used,
        "history_used": history_used,
        "prior_round_turns_used": prior_used,
    }
