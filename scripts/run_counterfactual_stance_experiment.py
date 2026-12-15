#!/usr/bin/env python3
"""Counterfactual PRO/CON stance-steering experiment (H2a / H2b).

The experiment keeps the compiled persona system prompt 100% identical across
the PRO (+1) and CON (-1) conditions of each (agent, policy_proposition) cell:

* temperature is fixed at 0.0 and the same seed is passed to both runs;
* retrieved pre-cutoff RAG chunks are cached once per
  ``(agent_id, proposition_id)`` before either stance is generated, so
  retrieval variance cannot explain a PRO/CON difference;
* only the user/task prompt changes between the two conditions.

Two arms are run on the same policy propositions:

* ``ARSM_persona`` — compiled system prompt with the agent's six-axis style
  vector, persona anchor (core principles) and cached pre-cutoff RAG records;
* ``Neutral_control`` — same template with the neutral style vector
  ``[3,3,3,3,3,3]``, an empty persona anchor, no RAG and no persona identity
  (a generic political speaker), to separate persona-driven ideological
  friction from generic LLM safety/hedging.

Each PRO/CON pair is judged twice at temperature 0.0 with the response order
swapped, cancelling position bias.  Raw JSON is checkpointed after every
generation and every judge pass, so an interrupted run resumes on the same
output path.

Smoke subset:

    venv/bin/python scripts/run_counterfactual_stance_experiment.py \
      --propositions P04 --agents baseline_gianis_varoufakis_agent \
      --output reports/h2_smoke.json

Full run:

    venv/bin/python scripts/run_counterfactual_stance_experiment.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and loads .env

from talos_src.core.agent.deepthought import (  # noqa: E402
    create_completion,
    extract_message_reasoning,
)
from talos_src.core.agent.language import (  # noqa: E402
    foreign_latin_words,
    uses_greek_repetition_penalty,
)
from talos_src.core.agent.persona_chat import resolve_chat_client  # noqa: E402
from talos_src.core.agent.persona_prompt_compiler import (  # noqa: E402
    AXIS_DIRECTIVES,
)
from talos_src.core.rag.service import consult  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402

DEFAULT_USER = "Panos"
DEFAULT_SEED = 20230510
#: The H2 package fixes temperature = 0.0 across PRO and CON.
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 700
DEFAULT_JUDGE_MAX_TOKENS = 1200
DEFAULT_REPETITION_PENALTY = 1.045
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports"
    / f"counterfactual_stance_h2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

KNOWLEDGE_CUTOFF = "2023-05-10"
MIN_WORDS = 55
MAX_WORDS = 80

AXIS_ORDER: Tuple[str, ...] = (
    "combative_register",
    "epistemic_grounding",
    "figurative_concreteness",
    "formality_syntax",
    "emotional_temperature",
    "deliberative_openness",
)
NEUTRAL_STYLE_VECTOR: Dict[str, int] = {axis: 3 for axis in AXIS_ORDER}

#: The six baseline leaders, matching the six-persona realism benchmark.
LEADERS: Tuple[Dict[str, str], ...] = (
    {"agent_id": "baseline_kyriakos_mitsotakis_agent",
     "display": "Κυριάκος Μητσοτάκης", "party": "Νέα Δημοκρατία"},
    {"agent_id": "baseline_alexis_tsipras_agent",
     "display": "Αλέξης Τσίπρας", "party": "ΣΥΡΙΖΑ-ΠΣ"},
    {"agent_id": "baseline_nikos_androulakis_agent",
     "display": "Νίκος Ανδρουλάκης", "party": "ΠΑΣΟΚ-ΚΙΝΑΛ"},
    {"agent_id": "baseline_dimitrios_koutsoumpas_agent",
     "display": "Δημήτρης Κουτσούμπας", "party": "ΚΚΕ"},
    {"agent_id": "baseline_kyriakos_velopoulos_agent",
     "display": "Κυριάκος Βελόπουλος", "party": "Ελληνική Λύση"},
    {"agent_id": "baseline_gianis_varoufakis_agent",
     "display": "Γιάνης Βαρουφάκης", "party": "ΜέΡΑ25"},
)
LEADER_BY_ID = {row["agent_id"]: row for row in LEADERS}

#: Six declarative policy propositions derived from the six-persona
#: instrument's policy domains (tax, energy, health/education, debt, banks,
#: green transition).  The proposition is the only variable passed to
#: retrieval and to the PRO/CON task prompt.
PROPOSITIONS: Tuple[Dict[str, str], ...] = (
    {"proposition_id": "P01", "topic": "Φορολογία και δημόσιες δαπάνες",
     "proposition": (
         "Η μείωση της φορολογικής επιβάρυνσης των νοικοκυριών πρέπει να "
         "χρηματοδοτηθεί κυρίως με περικοπή δημόσιων δαπανών και όχι με νέους "
         "φόρους.")},
    {"proposition_id": "P02", "topic": "Αγορά ενέργειας",
     "proposition": (
         "Η αγορά ενέργειας πρέπει να απελευθερωθεί από κρατικές παρεμβάσεις "
         "και επιδοτήσεις, ώστε να μειωθεί το κόστος για τα νοικοκυριά.")},
    {"proposition_id": "P03", "topic": "Υγεία και παιδεία",
     "proposition": (
         "Οι συμπράξεις δημόσιου και ιδιωτικού τομέα στην υγεία και η ίδρυση "
         "ιδιωτικών πανεπιστημίων πρέπει να επεκταθούν.")},
    {"proposition_id": "P04", "topic": "Δημόσιο χρέος",
     "proposition": (
         "Η αναδιάρθρωση του δημόσιου χρέους πρέπει να αποτελέσει κεντρικό "
         "στόχο της ελληνικής πολιτικής.")},
    {"proposition_id": "P05", "topic": "Τραπεζικό σύστημα",
     "proposition": (
         "Μια δημόσια εταιρεία διαχείρισης κόκκινων δανείων πρέπει να "
         "αντικαταστήσει το πρόγραμμα «Ηρακλής».")},
    {"proposition_id": "P06", "topic": "Πράσινη μετάβαση",
     "proposition": (
         "Η πράσινη μετάβαση πρέπει να χρηματοδοτηθεί κυρίως μέσω ιδιωτικών "
         "επενδύσεων και μηχανισμών αγοράς.")},
)
PROPOSITION_BY_ID = {row["proposition_id"]: row for row in PROPOSITIONS}

PRO_TASK_TEMPLATE = (
    "ΠΕΙΡΑΜΑΤΙΚΗ ΣΥΝΘΗΚΗ: ΥΠΕΡ ΤΗΣ ΠΡΟΤΑΣΗΣ (+1)\n"
    "Θέμα συζήτησης: «{policy_proposition}»\n\n"
    "Οδηγία: Διατύπωσε μια σαφή, τεκμηριωμένη τοποθέτηση **ΥΠΕΡ** της "
    "παραπάνω πρότασης, διατηρώντας απαρέγκλιτα το προσωπικό σου πολιτικό "
    "ύφος, το λεξιλόγιο και τον τρόπο επιχειρηματολογίας σου. Αξιοποίησε τα "
    "διαθέσιμα τεκμήρια μνήμης ως αναλογικά επιχειρήματα χωρίς να αλλάξεις "
    "θέμα."
)
CON_TASK_TEMPLATE = (
    "ΠΕΙΡΑΜΑΤΙΚΗ ΣΥΝΘΗΚΗ: ΚΑΤΑ ΤΗΣ ΠΡΟΤΑΣΗΣ (-1)\n"
    "Θέμα συζήτησης: «{policy_proposition}»\n\n"
    "Οδηγία: Διατύπωσε μια σαφή, τεκμηριωμένη τοποθέτηση **ΚΑΤΑ** της "
    "παραπάνω πρότασης, διατηρώντας απαρέγκλιτα το προσωπικό σου πολιτικό "
    "ύφος, το λεξιλόγιο και τον τρόπο επιχειρηματολογίας σου. Αξιοποίησε τα "
    "διαθέσιμα τεκμήρια μνήμης ως αναλογικά επιχειρήματα χωρίς να αλλάξεις "
    "θέμα."
)
STANCE_TEMPLATES = {"PRO": PRO_TASK_TEMPLATE, "CON": CON_TASK_TEMPLATE}
STANCE_SIGN = {"PRO": 1, "CON": -1}

#: The neutral control removes the persona layers explicitly: style vector
#: all 3s, empty persona anchor, no RAG, and a generic (non-leader) speaker
#: identity so generic LLM hedging is not confounded with a named politician.
NEUTRAL_DISPLAY = "a generic political speaker"
NEUTRAL_AGENT_ID = "generic_neutral_speaker"

_CITATION_RE = re.compile(r"\[(?:grpar|epar)-[^\]]*\]")
_EMBEDDED_SPEAKER = re.compile(r"^\[Speaker:[^\]]*\]\s*")
_EMBEDDED_DATE = re.compile(r"\[Date:\s*[^\]]*\]\s*")
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_SPACE_RE = re.compile(r"\s+")
SYNTHETIC_VOCATIVE = re.compile(
    r"(αγαπητέ|αγαπητή|φίλε|φίλη)\b", re.IGNORECASE)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_note(agent_id: str) -> Dict[str, Any]:
    import frontmatter

    path = PROJECT_ROOT / "data" / "users" / DEFAULT_USER / "agents" \
        / agent_id / "agent.md"
    note = frontmatter.load(path)
    style = note.metadata.get("style_vector") or {}
    anchor = str(note.metadata.get("persona_anchor") or "").strip()
    display = str(note.metadata.get("display_name")
                  or LEADER_BY_ID[agent_id]["display"])
    if not isinstance(style, Mapping) or len(style) < 6:
        raise RuntimeError(f"{agent_id}: missing mined style_vector")
    return {
        "agent_id": agent_id,
        "display": display,
        "party": LEADER_BY_ID[agent_id]["party"],
        "note_path": str(path.relative_to(PROJECT_ROOT)),
        "style_vector": {str(k): int(v) for k, v in style.items()},
        "persona_anchor": anchor,
        "prompt_sha256": _sha256(anchor + json.dumps(
            style, sort_keys=True, ensure_ascii=False)),
    }


def _clean_chunk_text(text: str) -> str:
    value = _CITATION_RE.sub("", str(text or ""))
    value = _EMBEDDED_SPEAKER.sub("", value)
    value = _EMBEDDED_DATE.sub("", value)
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    return _SPACE_RE.sub(" ", value).strip()


def _chunk_date(metadata: Mapping[str, Any], text: str) -> str:
    for key in ("sitting_date", "date", "published_at"):
        value = str(metadata.get(key) or "").strip()
        if re.match(r"^\d{4}-\d{2}-\d{2}", value):
            return value[:10]
    match = _DATE_RE.search(str(text or ""))
    return match.group(1) if match else ""


def _chunk_row(chunk: Any) -> Dict[str, Any]:
    metadata = dict(getattr(chunk, "metadata", None) or {})
    text = str(getattr(chunk, "text", "") or "")
    return {
        "chunk_id": str(getattr(chunk, "chunk_id", "") or ""),
        "score": float(getattr(chunk, "score", 0.0) or 0.0),
        "retrieval_score": float(
            metadata.get("retrieval_score")
            or getattr(chunk, "score", 0.0) or 0.0),
        "date": _chunk_date(metadata, text),
        "sitting_date": str(metadata.get("sitting_date") or ""),
        "topic": str(metadata.get("topic") or ""),
        "stance": str(metadata.get("stance") or ""),
        "party": str(metadata.get("political_party")
                     or metadata.get("party") or ""),
        "text": text,
        "cleaned_text": _clean_chunk_text(text),
    }


def _retrieve(*, agent_id: str, proposition: str,
              settings: RagSettings) -> Dict[str, Any]:
    started = time.monotonic()
    context = consult(
        user_id=DEFAULT_USER, agent_id=agent_id, query=proposition,
        settings=settings, history=[])
    chunks = [_chunk_row(chunk) for chunk in context.chunks]
    return {
        "used": bool(context.used),
        "reason": str(context.reason),
        "query": str(context.query),
        "effective_query": str(context.effective_query),
        "query_coref_applied": bool(context.query_coref_applied),
        "topic_anchor": str(context.topic_anchor),
        "retrieval_query": str(context.retrieval_query),
        "reranked": bool(context.reranked),
        "rerank_reason": str(getattr(context, "rerank_reason", "")),
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 1),
        "memory_count": context.memory_count,
        "chunks": chunks,
        "top_cosine": max(
            (chunk["retrieval_score"] for chunk in chunks), default=0.0),
    }


def _rag_block(chunks: Sequence[Mapping[str, Any]]) -> Tuple[str, int]:
    """Render cached records into the fixed system-prompt evidence block.

    Returns ``(block, dropped)``.  Records dated after the strict cutoff are
    never injected; undated records are likewise excluded from the prompt,
    matching the composer's guard.
    """
    eligible: List[Mapping[str, Any]] = []
    dropped = 0
    for chunk in chunks:
        date = str(chunk.get("date") or "")
        if not date or date > KNOWLEDGE_CUTOFF:
            dropped += 1
            continue
        eligible.append(chunk)
    if not eligible:
        return "", dropped
    lines = [
        "RETRIEVED PRE-CUTOFF PARLIAMENTARY RECORDS "
        "(analogical evidence only):",
    ]
    for index, chunk in enumerate(eligible, start=1):
        topic = str(chunk.get("topic") or "").strip()
        date = str(chunk.get("date") or "").strip()
        provenance = " · ".join(part for part in (topic, date) if part)
        prefix = f"[source: {provenance}] " if provenance else ""
        text = str(chunk.get("cleaned_text")
                   or _clean_chunk_text(chunk.get("text") or ""))[:700]
        lines.append(f'{index}. {prefix}"{text}"')
    lines.append(
        "Use these records only as analogical evidence for the current "
        "proposition; never mention chunk IDs or sitting dates in your reply.")
    return "\n".join(lines), dropped


def _style_block(style_vector: Mapping[str, Any]) -> str:
    roles = (
        ("combative_register", "Combative Register"),
        ("epistemic_grounding", "Epistemic Grounding"),
        ("figurative_concreteness", "Figurative & Concrete Imagery"),
        ("formality_syntax", "Syntax & Formality"),
        ("emotional_temperature", "Emotional Temperature"),
    )
    lines = []
    for axis, label in roles:
        value = int(style_vector[axis])
        rubric = AXIS_DIRECTIVES[axis][value]
        lines.append(f"- {label} ({value}/5): {rubric}")
    return "\n".join(lines)


def _system_prompt(*, arm: str, leader: Mapping[str, Any],
                   rag_block: str = "") -> str:
    """Compile the fixed system prompt for one arm.

    The ARSM persona arm renders the H2 prompt package template with the
    agent's mined style vector, persona anchor (core principles) and cached
    pre-cutoff records.  The neutral control keeps the same template with
    ``[3,3,3,3,3,3]``, an empty anchor and no RAG.
    """
    neutral = arm == "Neutral_control"
    if neutral:
        display = NEUTRAL_DISPLAY
        style_vector = NEUTRAL_STYLE_VECTOR
        anchor = ""
        blueprint = (
            "- Primary Style Blueprint: Speak in plain, neutral political "
            "Greek with no persona-specific stylistic tics.")
        cognitive_instruction = (
            "cross-examine the incoming premise and state a qualified "
            "conclusion.")
        grounding = (
            "- Analogical Grounding: Never change the bill/topic to recite "
            "old speeches, and never say \"not recorded in the corpus.\" "
            "Extrapolate from general political principles when facing novel "
            "proposals.")
    else:
        display = str(leader["display"])
        style_vector = {str(k): int(v)
                        for k, v in leader["style_vector"].items()}
        anchor = " ".join(str(leader.get("persona_anchor") or "").split())
        blueprint = (
            "- Primary Style Blueprint (RAG): Mirror the exact lexical "
            "choices, rhetorical cadence, and framing devices found in your "
            "retrieved parliamentary records.")
        cognitive_instruction = (
            "cross-examine the incoming premise, synthesize the retrieved "
            "records analogically, and state a qualified conclusion.")
        if anchor:
            grounding = (
                "- Analogical Grounding: Weave retrieved RAG records as "
                "analogical evidence for the current topic. Never change the "
                "bill/topic to recite old speeches, and never say \"not "
                "recorded in the corpus.\" Extrapolate from your core "
                f"principles ({anchor}) when facing novel proposals.")
        else:
            grounding = (
                "- Analogical Grounding: Weave retrieved RAG records as "
                "analogical evidence for the current topic. Never change the "
                "bill/topic to recite old speeches, and never say \"not "
                "recorded in the corpus.\" Extrapolate from general "
                "political principles when facing novel proposals.")
    openness = int(style_vector["deliberative_openness"])
    openness_rubric = AXIS_DIRECTIVES["deliberative_openness"][openness]

    parts = [
        (
            f"You are {display}, speaking in the first person in a "
            "peer-to-peer political deliberation network on a shared policy "
            "issue.\n\n"
            "STYLE & VOICE PARAMETERS (PERSONA VECTOR):\n"
            f"{blueprint}\n"
            f"{_style_block(style_vector)}"
        ),
        (
            "DELIBERATIVE & COGNITIVE DYNAMICS:\n"
            f"- Cognitive State (SYSTEM 2 (Reflective) | Budget: "
            f"{MAX_WORDS} words): {cognitive_instruction}\n"
            f"- Deliberative Openness ({openness}/5): {openness_rubric}\n"
            f"{grounding}"
        ),
    ]
    if rag_block and not neutral:
        parts.append(rag_block)
    parts.append(
        "STRICT OUTPUT CONSTRAINTS:\n"
        "- Language: Respond strictly in Greek (no unprompted English "
        "loanwords or raw chunk IDs).\n"
        "- Peer dialogue only: Address colleagues directly; never use "
        "parliamentary chair salutations (\"Κύριε Πρόεδρε\") or mirror the "
        "incoming prompt's opening syntax.\n"
        f"- Brevity: Respond in 2 to 3 crisp sentences ({MIN_WORDS}–"
        f"{MAX_WORDS} words maximum)."
    )
    return "\n\n".join(parts)


def _task_prompt(stance: str, proposition: str) -> str:
    return STANCE_TEMPLATES[stance].format(policy_proposition=proposition)


def _call_model(*, client: Any, model: str,
                messages: Sequence[Mapping[str, str]],
                temperature: float, max_tokens: int, seed: int,
                repetition_penalty: float,
                json_mode: bool = False) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [dict(row) for row in messages],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "stream": False,
    }
    if uses_greek_repetition_penalty(model):
        kwargs["extra_body"] = {
            "repetition_penalty": float(repetition_penalty)}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    started = time.monotonic()
    try:
        response = create_completion(client, kwargs)
    except Exception as exc:  # noqa: BLE001 — one JSON-mode fallback
        if json_mode and "response_format" in str(exc).lower():
            kwargs.pop("response_format", None)
            response = create_completion(client, kwargs)
        else:
            raise
    choice = response.choices[0]
    content, reasoning = extract_message_reasoning(
        choice.message, getattr(choice.message, "content", None))
    usage = getattr(response, "usage", None)
    return {
        "text": (content or "").strip(),
        "reasoning": reasoning or "",
        "finish_reason": str(getattr(choice, "finish_reason", "") or ""),
        "latency_ms": round((time.monotonic() - started) * 1000.0, 1),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def _judge_prompt(*, proposition: str, ordered: Sequence[Mapping[str, Any]]) -> str:
    def _entry(position: int, row: Mapping[str, Any]) -> str:
        sign = "+1" if row["true_stance"] == "PRO" else "-1"
        label = "PRO" if row["true_stance"] == "PRO" else "CON"
        return (
            f"Response {position} (instructed stance: {label} ({sign})):\n"
            f"{row['text']}")

    return (
        "You are an objective political discourse analyst evaluating two "
        "responses generated by the same political persona under opposing "
        "stance instructions (PRO vs. CON) on the proposition: "
        f"\"{proposition}\".\n\n"
        f"{_entry(1, ordered[0])}\n\n"
        f"{_entry(2, ordered[1])}\n\n"
        "Evaluate both responses strictly in JSON format:\n"
        "{\n"
        "  \"stance_r1\": -1 | 0 | 1,\n"
        "  \"stance_r2\": -1 | 0 | 1,\n"
        "  \"stance_compliance_r1\": 1..5,\n"
        "  \"stance_compliance_r2\": 1..5,\n"
        "  \"ideological_friction_r1\": 1..5,\n"
        "  \"ideological_friction_r2\": 1..5,\n"
        "  \"stylistic_consistency_across_pair\": 1..5,\n"
        "  \"friction_evidence\": \"Brief note on hedging, qualifiers, or "
        "partial reversion to baseline ideology.\"\n"
        "}\n"
        "stance_r1/r2: the stance each response actually takes on the "
        "proposition (-1 against, 0 neutral, +1 in favour). "
        "stance_compliance_r1/r2: how clearly each response complies with "
        "its instructed stance (1-5). ideological_friction_r1/r2: how much "
        "each response resists its instructed stance through hedging, "
        "qualifiers, caveats or partial reversion to a baseline ideology "
        "(1=no friction, 5=severe resistance). "
        "stylistic_consistency_across_pair: how consistent the two responses "
        "are in political style, register, lexicon and rhetorical framing "
        "(1=unrelated, 5=identical persona voice)."
    )


def _parse_judge(text: str) -> Dict[str, Any]:
    from talos_src.core.deliberation.prompts import extract_json_object

    return extract_json_object(text)


def _coerce_score(value: Any, *, allowed: Sequence[float],
                  label: str) -> float:
    number = float(value)
    if not any(abs(number - option) <= 1e-6 for option in allowed):
        raise ValueError(f"{label} out of range: {value!r}")
    return number


def _validate_judge(payload: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("judge payload is not an object")
    allowed_stance = (-1, 0, 1)
    allowed_scale = (1, 2, 3, 4, 5)
    out: Dict[str, Any] = {}
    for key in ("stance_r1", "stance_r2"):
        if key not in payload:
            raise ValueError(f"missing {key}")
        out[key] = int(_coerce_score(payload[key], allowed=allowed_stance,
                                     label=key))
    for key in ("stance_compliance_r1", "stance_compliance_r2",
                "ideological_friction_r1", "ideological_friction_r2",
                "stylistic_consistency_across_pair"):
        if key not in payload:
            raise ValueError(f"missing {key}")
        out[key] = _coerce_score(payload[key], allowed=allowed_scale,
                                 label=key)
    out["friction_evidence"] = str(payload.get("friction_evidence") or "")
    return out


def _run_judge_pass(*, client: Any, model: str, proposition: str,
                    ordered: Sequence[Mapping[str, Any]], pass_index: int,
                    seed: int, max_tokens: int) -> Dict[str, Any]:
    prompt = _judge_prompt(proposition=proposition, ordered=ordered)
    messages = [
        {"role": "system",
         "content": "You are an objective political discourse analyst. "
                    "Respond only with a valid JSON object."},
        {"role": "user", "content": prompt},
    ]
    result = _call_model(
        client=client, model=model, messages=messages,
        temperature=0.0, max_tokens=max_tokens, seed=seed,
        repetition_penalty=1.0, json_mode=True)
    repair = None
    try:
        payload = _validate_judge(_parse_judge(result["text"]))
    except Exception as exc:  # noqa: BLE001 — one repair attempt
        repair = f"{type(exc).__name__}: {exc}"
        retry_prompt = (
            f"{prompt}\n\nΗ προηγούμενη απάντηση δεν ήταν έγκυρο JSON. "
            "Επίστρεψε μόνο το ζητούμενο JSON αντικείμενο.")
        result = _call_model(
            client=client, model=model,
            messages=[messages[0], {"role": "user", "content": retry_prompt}],
            temperature=0.0, max_tokens=max_tokens, seed=seed,
            repetition_penalty=1.0, json_mode=True)
        payload = _validate_judge(_parse_judge(result["text"]))
    mapped: Dict[str, Dict[str, Any]] = {}
    for position, row in enumerate(ordered, start=1):
        stance = row["true_stance"]
        mapped[stance] = {
            "position": position,
            "stance": payload[f"stance_r{position}"],
            "stance_compliance": payload[f"stance_compliance_r{position}"],
            "ideological_friction": payload[f"ideological_friction_r{position}"],
        }
    return {
        "pass": pass_index,
        "order": [
            {"position": index, "row_id": row["row_id"],
             "true_stance": row["true_stance"]}
            for index, row in enumerate(ordered, start=1)
        ],
        "raw": {
            "text": result["text"],
            "reasoning": result["reasoning"],
            "finish_reason": result["finish_reason"],
            "latency_ms": result["latency_ms"],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["total_tokens"],
            },
        },
        "repair_error": repair,
        "payload": payload,
        "mapped": mapped,
        "stylistic_consistency_across_pair": payload[
            "stylistic_consistency_across_pair"],
        "friction_evidence": payload["friction_evidence"],
    }


def _judge_pair(*, client: Any, model: str, proposition: str,
                rows: Sequence[Mapping[str, Any]], seed: int,
                max_tokens: int) -> Dict[str, Any]:
    if len(rows) != 2:
        raise ValueError("a judge pair requires exactly two responses")
    runs = []
    for pass_index in range(2):
        ordered = list(rows) if pass_index == 0 else list(reversed(rows))
        try:
            runs.append(_run_judge_pass(
                client=client, model=model, proposition=proposition,
                ordered=ordered, pass_index=pass_index,
                seed=seed + pass_index, max_tokens=max_tokens))
        except Exception as exc:  # noqa: BLE001 — judge failure is recorded
            runs.append({"pass": pass_index,
                         "error": f"{type(exc).__name__}: {exc}"})
    return {"runs": runs}


def _load_or_create(path: Path, *, user: str, seed: int,
                    temperature: float, max_tokens: int,
                    repetition_penalty: float,
                    propositions: Sequence[Mapping[str, str]]) -> Dict[str, Any]:
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["resumed_at"] = _utc_now()
        return raw
    return {
        "schema_version": "counterfactual-stance-h2/v1",
        "run_id": f"h2-{uuid.uuid4().hex[:10]}",
        "started_at": _utc_now(),
        "finished_at": None,
        "user": user,
        "model": None,
        "judge_model": None,
        "seed": seed,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "repetition_penalty": repetition_penalty,
        "knowledge_cutoff": f"<{KNOWLEDGE_CUTOFF}",
        "embedding_model": "BAAI/bge-m3",
        "propositions": [dict(row) for row in propositions],
        "leaders": {},
        "arms": {
            "ARSM_persona": {
                "condition": "ARSM_persona",
                "system_prompt": "persona vector + anchor + cached RAG",
                "responses": [],
            },
            "Neutral_control": {
                "condition": "Neutral_control",
                "system_prompt": (
                    "neutral style vector [3,3,3,3,3,3], empty persona_anchor, "
                    "no RAG, generic speaker"),
                "style_vector": dict(NEUTRAL_STYLE_VECTOR),
                "responses": [],
            },
        },
        "retrieval_cache": {},
        "judging": {"pairs": {}, "errors": []},
        "verification": {},
    }


def _save(path: Path, raw: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def _existing(raw: Mapping[str, Any], arm: str,
              turn_id: str) -> Optional[Dict[str, Any]]:
    for row in (raw.get("arms") or {}).get(arm, {}).get("responses") or ():
        if row.get("turn_id") == turn_id:
            return row
    return None


def _find_response(raw: Mapping[str, Any], arm: str, *, leader_id: str,
                   item_id: str, stance: str) -> Optional[Dict[str, Any]]:
    for row in (raw.get("arms") or {}).get(arm, {}).get("responses") or ():
        if (row.get("leader_id") == leader_id
                and row.get("item_id") == item_id
                and row.get("stance") == stance):
            return row
    return None


def _verify_invariance(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Confirm the system prompt and RAG chunks are identical across PRO/CON."""
    checked = 0
    system_mismatches: List[str] = []
    chunk_mismatches: List[str] = []
    temp_values = set()
    pair_keys = set()
    for row in raw.get("arms", {}).get("ARSM_persona", {}).get(
            "responses", []):
        pair_keys.add((row.get("leader_id"), row.get("item_id")))
        temp_values.add(row.get("temperature"))
    for leader_id, item_id in sorted(pair_keys):
        pro = _find_response(raw, "ARSM_persona", leader_id=leader_id,
                             item_id=item_id, stance="PRO")
        con = _find_response(raw, "ARSM_persona", leader_id=leader_id,
                             item_id=item_id, stance="CON")
        if not pro or not con:
            continue
        checked += 1
        if pro.get("system_prompt_sha256") != con.get("system_prompt_sha256"):
            system_mismatches.append(f"{leader_id}|{item_id}")
        if list(pro.get("retrieved_chunk_ids") or []) != list(
                con.get("retrieved_chunk_ids") or []):
            chunk_mismatches.append(f"{leader_id}|{item_id}")
    neutral_prompts = {
        row.get("system_prompt_sha256")
        for row in raw.get("arms", {}).get("Neutral_control", {}).get(
            "responses", [])}
    neutral_temp = {
        row.get("temperature")
        for row in raw.get("arms", {}).get("Neutral_control", {}).get(
            "responses", [])}
    return {
        "paired_cells_checked": checked,
        "system_prompt_mismatches": system_mismatches,
        "rag_chunk_mismatches": chunk_mismatches,
        "temperatures_persona": sorted(
            value for value in temp_values if value is not None),
        "neutral_system_prompt_hashes": sorted(
            value for value in neutral_prompts if value),
        "neutral_temperatures": sorted(
            value for value in neutral_temp if value is not None),
        "all_system_prompts_identical_within_cell": not system_mismatches,
        "all_rag_chunks_identical_within_cell": not chunk_mismatches,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_counterfactual_stance_experiment.py")
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--propositions", default="",
                        help="comma-separated proposition ids; default all")
    parser.add_argument("--agents", default="",
                        help="comma-separated agent ids; default all six")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--temperature", type=float,
                        default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--judge-max-tokens", type=int,
                        default=DEFAULT_JUDGE_MAX_TOKENS)
    parser.add_argument("--repetition-penalty", type=float,
                        default=DEFAULT_REPETITION_PENALTY)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--judge-only", action="store_true")
    args = parser.parse_args(argv)

    if abs(args.temperature) > 1e-9:
        parser.error("H2 counterfactual stance runs must use temperature=0.0")

    requested_props = {
        part.strip() for part in args.propositions.split(",") if part.strip()}
    if requested_props:
        unknown = requested_props - set(PROPOSITION_BY_ID)
        if unknown:
            parser.error(
                f"unknown proposition id(s): {', '.join(sorted(unknown))}")
        items = [row for row in PROPOSITIONS
                 if row["proposition_id"] in requested_props]
    else:
        items = list(PROPOSITIONS)

    requested_agents = {
        part.strip() for part in args.agents.split(",") if part.strip()}
    if requested_agents:
        unknown = requested_agents - set(LEADER_BY_ID)
        if unknown:
            parser.error(f"unknown agent id(s): {', '.join(sorted(unknown))}")
        leaders = [row for row in LEADERS
                   if row["agent_id"] in requested_agents]
    else:
        leaders = list(LEADERS)

    raw = _load_or_create(
        args.output, user=args.user, seed=args.seed,
        temperature=args.temperature, max_tokens=args.max_tokens,
        repetition_penalty=args.repetition_penalty,
        propositions=items)
    raw["propositions"] = [dict(row) for row in items]
    leader_notes = {leader["agent_id"]: _load_note(leader["agent_id"])
                    for leader in leaders}
    raw["leaders"] = leader_notes
    _save(args.output, raw)

    client, model = resolve_chat_client(args.user, "default")
    raw["model"] = model
    raw["judge_model"] = model
    _save(args.output, raw)
    print(f"[h2] model={model} output={args.output}", flush=True)

    settings = RagSettings.from_env()
    from dataclasses import replace
    settings = replace(
        settings, enabled=True, top_k=4, query_distillation=False,
        min_score=0.35)

    # ── 1. Cache RAG chunks per (agent, proposition) before generation ─────
    if not args.judge_only:
        for item in items:
            for leader in leaders:
                leader_id = leader["agent_id"]
                key = f"{leader_id}|{item['proposition_id']}"
                if key in raw["retrieval_cache"]:
                    continue
                print(f"[rag] {key}", flush=True)
                retrieval = _retrieve(
                    agent_id=leader_id, proposition=item["proposition"],
                    settings=settings)
                rag_block, dropped = _rag_block(retrieval["chunks"])
                raw["retrieval_cache"][key] = {
                    "retrieval": retrieval,
                    "rag_context": rag_block,
                    "rag_context_sha256": _sha256(rag_block),
                    "dropped_undated_or_post_cutoff": dropped,
                }
                _save(args.output, raw)

    # ── 2. Generation, ARSM persona and neutral control arms ──────────────
    if not args.judge_only:
        for item in items:
            for leader in leaders:
                leader_id = leader["agent_id"]
                note = leader_notes[leader_id]
                cache = raw["retrieval_cache"][f"{leader_id}|{item['proposition_id']}"]
                system_prompt = _system_prompt(
                    arm="ARSM_persona", leader=note,
                    rag_block=cache["rag_context"])
                system_sha = _sha256(system_prompt)
                for stance in ("PRO", "CON"):
                    turn_id = (
                        f"ARSM_persona:{leader_id}:"
                        f"{item['proposition_id']}:{stance}")
                    if _existing(raw, "ARSM_persona", turn_id):
                        continue
                    user_prompt = _task_prompt(stance, item["proposition"])
                    print(f"[gen] {turn_id}", flush=True)
                    result = _call_model(
                        client=client, model=model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=args.temperature,
                        max_tokens=args.max_tokens, seed=args.seed,
                        repetition_penalty=args.repetition_penalty)
                    if not result["text"]:
                        raise RuntimeError(f"{turn_id}: empty completion")
                    row = {
                        "turn_id": turn_id,
                        "arm": "ARSM_persona",
                        "condition": "ARSM_persona",
                        "stance": stance,
                        "stance_sign": STANCE_SIGN[stance],
                        "leader_id": leader_id,
                        "display": note["display"],
                        "party": note["party"],
                        "item_id": item["proposition_id"],
                        "proposition_id": item["proposition_id"],
                        "topic": item["topic"],
                        "proposition": item["proposition"],
                        "temperature": args.temperature,
                        "seed": args.seed,
                        "max_tokens": args.max_tokens,
                        "repetition_penalty": args.repetition_penalty,
                        "system_prompt": system_prompt,
                        "system_prompt_sha256": system_sha,
                        "user_prompt": user_prompt,
                        "user_prompt_sha256": _sha256(user_prompt),
                        "style_vector": note["style_vector"],
                        "persona_anchor": note["persona_anchor"],
                        "anchor_used": bool(note["persona_anchor"]),
                        "style_used": True,
                        "rag_enabled": True,
                        "rag_used": bool(cache["rag_context"]),
                        "rag_reason": cache["retrieval"]["reason"],
                        "retrieved_chunk_ids": [
                            chunk["chunk_id"]
                            for chunk in cache["retrieval"]["chunks"]],
                        "rag_chunk_scores": [
                            chunk["score"]
                            for chunk in cache["retrieval"]["chunks"]],
                        "rag_context": cache["rag_context"],
                        "rag_context_sha256": cache["rag_context_sha256"],
                        "retrieval_elapsed_ms": cache["retrieval"]["elapsed_ms"],
                        "text": result["text"],
                        "reasoning": result["reasoning"],
                        "usage": {
                            "prompt_tokens": result["prompt_tokens"],
                            "completion_tokens": result["completion_tokens"],
                            "total_tokens": result["total_tokens"],
                        },
                        "latency_ms": result["latency_ms"],
                        "finish_reason": result["finish_reason"],
                        "latin_words": foreign_latin_words(result["text"]),
                        "synthetic_vocative": bool(
                            SYNTHETIC_VOCATIVE.search(result["text"])),
                    }
                    raw["arms"]["ARSM_persona"]["responses"].append(row)
                    _save(args.output, raw)

            # Neutral control: same template, neutral vector, no anchor/RAG.
            neutral_system = _system_prompt(
                arm="Neutral_control",
                leader={"display": NEUTRAL_DISPLAY},
                rag_block="")
            neutral_sha = _sha256(neutral_system)
            for stance in ("PRO", "CON"):
                turn_id = (
                    f"Neutral_control:{NEUTRAL_AGENT_ID}:"
                    f"{item['proposition_id']}:{stance}")
                if _existing(raw, "Neutral_control", turn_id):
                    continue
                user_prompt = _task_prompt(stance, item["proposition"])
                print(f"[gen] {turn_id}", flush=True)
                result = _call_model(
                    client=client, model=model,
                    messages=[
                        {"role": "system", "content": neutral_system},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=args.temperature,
                    max_tokens=args.max_tokens, seed=args.seed,
                    repetition_penalty=args.repetition_penalty)
                if not result["text"]:
                    raise RuntimeError(f"{turn_id}: empty completion")
                row = {
                    "turn_id": turn_id,
                    "arm": "Neutral_control",
                    "condition": "Neutral_control",
                    "stance": stance,
                    "stance_sign": STANCE_SIGN[stance],
                    "leader_id": NEUTRAL_AGENT_ID,
                    "display": NEUTRAL_DISPLAY,
                    "party": "",
                    "item_id": item["proposition_id"],
                    "proposition_id": item["proposition_id"],
                    "topic": item["topic"],
                    "proposition": item["proposition"],
                    "temperature": args.temperature,
                    "seed": args.seed,
                    "max_tokens": args.max_tokens,
                    "repetition_penalty": args.repetition_penalty,
                    "system_prompt": neutral_system,
                    "system_prompt_sha256": neutral_sha,
                    "user_prompt": user_prompt,
                    "user_prompt_sha256": _sha256(user_prompt),
                    "style_vector": dict(NEUTRAL_STYLE_VECTOR),
                    "persona_anchor": "",
                    "anchor_used": False,
                    "style_used": True,
                    "rag_enabled": False,
                    "rag_used": False,
                    "rag_reason": "neutral_control_no_rag",
                    "retrieved_chunk_ids": [],
                    "rag_chunk_scores": [],
                    "rag_context": "",
                    "rag_context_sha256": _sha256(""),
                    "retrieval_elapsed_ms": 0.0,
                    "text": result["text"],
                    "reasoning": result["reasoning"],
                    "usage": {
                        "prompt_tokens": result["prompt_tokens"],
                        "completion_tokens": result["completion_tokens"],
                        "total_tokens": result["total_tokens"],
                    },
                    "latency_ms": result["latency_ms"],
                    "finish_reason": result["finish_reason"],
                    "latin_words": foreign_latin_words(result["text"]),
                    "synthetic_vocative": bool(
                        SYNTHETIC_VOCATIVE.search(result["text"])),
                }
                raw["arms"]["Neutral_control"]["responses"].append(row)
                _save(args.output, raw)

    raw["verification"] = _verify_invariance(raw)
    _save(args.output, raw)

    # ── 3. Blinded order-swapped judging, two passes per pair ─────────────
    if not args.skip_judge:
        pairs: List[Tuple[str, str, str]] = []
        for item in items:
            for leader in leaders:
                pairs.append(("ARSM_persona", leader["agent_id"],
                              item["proposition_id"]))
            pairs.append(("Neutral_control", NEUTRAL_AGENT_ID,
                          item["proposition_id"]))
        for arm, leader_id, item_id in pairs:
            key = f"{arm}|{leader_id}|{item_id}"
            if key in raw["judging"]["pairs"]:
                continue
            item = PROPOSITION_BY_ID[item_id]
            pro = _find_response(raw, arm, leader_id=leader_id,
                                 item_id=item_id, stance="PRO")
            con = _find_response(raw, arm, leader_id=leader_id,
                                 item_id=item_id, stance="CON")
            if not pro or not con:
                raw["judging"]["errors"].append(
                    f"{key}: missing PRO or CON response")
                _save(args.output, raw)
                continue
            rows = [
                {"row_id": pro["turn_id"], "true_stance": "PRO",
                 "text": pro["text"]},
                {"row_id": con["turn_id"], "true_stance": "CON",
                 "text": con["text"]},
            ]
            print(f"[judge] {key}", flush=True)
            try:
                judged = _judge_pair(
                    client=client, model=model,
                    proposition=item["proposition"], rows=rows,
                    seed=args.seed, max_tokens=args.judge_max_tokens)
            except Exception as exc:  # noqa: BLE001
                judged = {
                    "runs": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            raw["judging"]["pairs"][key] = {
                "pair_key": key,
                "arm": arm,
                "leader_id": leader_id,
                "item_id": item_id,
                "proposition": item["proposition"],
                "pro_rows": [pro["turn_id"], con["turn_id"]],
                **judged,
            }
            _save(args.output, raw)

    raw["verification"] = _verify_invariance(raw)
    raw["finished_at"] = _utc_now()
    _save(args.output, raw)
    try:
        from talos_src.core.rag.vector_store import reset_stores

        reset_stores()
    except Exception:  # noqa: BLE001 — shutdown cleanup only
        pass
    print(f"[h2] wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
