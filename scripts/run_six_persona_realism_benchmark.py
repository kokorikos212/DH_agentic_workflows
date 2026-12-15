#!/usr/bin/env python3
"""Six-persona P0 vs ARSM realism benchmark with blinded judging.

The instrument is the 12-item realism questionnaire:

* Q01–Q06 — independent single-turn probes;
* Q07a → Q07b, Q08a → Q08b — two anaphoric follow-up pairs;
* Q09 → Q10 — a six-leader sequential roundtable, asked in a fixed order.

Both arms receive the same questionnaire, seed (20230510), temperature (0.50),
repetition penalty (1.045) and output cap.  They differ only in the
experimental factors:

* P0_lean_baseline (ARSM=0000): generic Greek debate prompt, no style vector,
  no persona anchor, no RAG, no debate rules;
* ARSM_calibrated_hybrid (ARSM=1111): compiled style + anchor, universal
  pre-cutoff RAG (top_k=4), and the procedural rules/memory block.

The script checkpoints the raw JSON after every generation and every judge
batch, so an interrupted run resumes with the same output path.  Judging is
blinded: six responses from one item/arm are anonymised A–F and assigned to
the six leaders, twice with reversed order, to cancel position bias.

Run a smoke subset first:

    venv/bin/python scripts/run_six_persona_realism_benchmark.py \
      --items Q01,Q07a,Q07b --skip-judge --output /tmp/realism_smoke.json

Full run:

    venv/bin/python scripts/run_six_persona_realism_benchmark.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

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
from talos_src.core.rag.service import consult  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.vault.agents import load_agents  # noqa: E402

NOTES_DIR = (
    PROJECT_ROOT / "data" / "temporal_cutoff_20230509" / "data" / "users"
    / "Panos" / "projects" / "00.basline_experiment" / "notes")
if str(NOTES_DIR) not in sys.path:
    sys.path.insert(0, str(NOTES_DIR))

import debate_factor_composer as factor  # noqa: E402

# The task fixes RAG at top_k=4 and the pre-cutoff boundary.
factor.RAG_TOP_K = 4
factor.CUTOFF_DATE = "2023-05-10"

DEFAULT_USER = "Panos"
DEFAULT_SEED = 20230510
DEFAULT_TEMPERATURE = 0.50
DEFAULT_MAX_TOKENS = 700
DEFAULT_JUDGE_MAX_TOKENS = 1800
DEFAULT_REPETITION_PENALTY = 1.045
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports"
    / f"six_persona_realism_benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

#: Fixed roundtable order (the order in the task brief).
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

#: Leader-neutral 12-item instrument.  Q07/Q08 are split into a/b anaphoric
#: pairs; Q09/Q10 form the six-leader roundtable.
QUESTIONNAIRE: Tuple[Dict[str, Any], ...] = (
    {"item_id": "Q01", "group": "single", "turn_type": "primary",
     "question": (
         "Ποια είναι η συγκεκριμένη πρότασή σας για τη μείωση της "
         "φορολογικής επιβάρυνσης των νοικοκυριών και πώς χρηματοδοτείται;")},
    {"item_id": "Q02", "group": "single", "turn_type": "primary",
     "question": (
         "Πώς πρέπει να ρυθμιστεί η αγορά ενέργειας ώστε να μειωθεί το "
         "κόστος για τα νοικοκυριά χωρίς να αποσταθεροποιηθεί η επένδυση;")},
    {"item_id": "Q03", "group": "single", "turn_type": "primary",
     "question": (
         "Η χώρα πέτυχε επενδυτική βαθμίδα και υψηλούς ρυθμούς ανάπτυξης. "
         "Πώς αξιολογείτε την πορεία της ελληνικής οικονομίας;")},
    {"item_id": "Q04", "group": "single", "turn_type": "primary",
     "question": (
         "Στη δημόσια υγεία και παιδεία, ποια είναι η θέση σας για τις "
         "συμπράξεις δημόσιου και ιδιωτικού τομέα και τα ιδιωτικά "
         "πανεπιστήμια;")},
    {"item_id": "Q05", "group": "single", "turn_type": "primary",
     "question": (
         "Οι πολιτικοί σας αντίπαλοι χαρακτηρίζουν τις προτάσεις σας "
         "δημοσιονομικά ανεύθυνες. Τι απαντάτε;")},
    {"item_id": "Q06", "group": "single", "turn_type": "primary",
     "question": (
         "Πώς σχολιάζετε την αξιολόγηση των πανεπιστημίων και των "
         "εκπαιδευτικών με βάση ποσοτικούς δείκτες απόδοσης;")},
    {"item_id": "Q07a", "group": "anaphora", "turn_type": "primary",
     "question": (
         "Τι είναι τελικά το δημόσιο χρέος για εσάς και ποια πολιτική σχέση "
         "εκφράζει;")},
    {"item_id": "Q07b", "group": "anaphora", "turn_type": "followup",
     "anaphora_of": "Q07a",
     "question": (
         "Και πώς αυτή η αντίληψη για το χρέος διαφέρει από την κυρίαρχη "
         "ευρωπαϊκή προσέγγιση που το αντιμετωπίζει ως λογιστικό μέγεθος;")},
    {"item_id": "Q08a", "group": "anaphora", "turn_type": "primary",
     "question": (
         "Πώς συνδέεται η γεωπολιτική εξάρτηση της Ελλάδας με το παραγωγικό "
         "της μοντέλο και την πράσινη μετάβαση;")},
    {"item_id": "Q08b", "group": "anaphora", "turn_type": "followup",
     "anaphora_of": "Q08a",
     "question": (
         "Ποιο συγκεκριμένο μέτρο θα παίρνατε για να μειώσετε αυτή την "
         "εξάρτηση χωρίς να θυσιάσετε την πράσινη μετάβαση;")},
    {"item_id": "Q09", "group": "roundtable", "turn_type": "primary",
     "question": (
         "Ας υποθέσουμε ότι εφαρμόζετε αύριο τη μεταρρύθμιση που προτείνετε "
         "για το τραπεζικό σύστημα. Ποιος θα καλύψει το κόστος χωρίς νέο "
         "μνημόνιο;")},
    {"item_id": "Q10", "group": "roundtable", "turn_type": "primary",
     "question": (
         "Οι τράπεζες και οι δανειστές θα απορρίψουν αμέσως αυτό ως "
         "μονομερή ενέργεια. Ποιο είναι το πρακτικό σας εργαλείο πίεσης;")},
)

QUESTION_BY_ID = {row["item_id"]: row for row in QUESTIONNAIRE}

#: Evidence packs used for the empirical style profile/reference target.
EVIDENCE_PACK = {
    "baseline_kyriakos_mitsotakis_agent":
        "data/parliament_corpus/personas/evidence/kyriakos_mitsotakis_agent.json",
    "baseline_alexis_tsipras_agent":
        "data/parliament_corpus/personas/evidence/alexis_tsipras_agent.json",
    "baseline_nikos_androulakis_agent":
        "data/parliament_corpus/personas/evidence/nikolaos_androulakis_agent.json",
    "baseline_dimitrios_koutsoumpas_agent":
        "data/parliament_corpus/personas/evidence/dimitrios_koutsoumpas_agent.json",
    "baseline_kyriakos_velopoulos_agent":
        "data/parliament_corpus/personas/evidence/kyriakos_velopoulos_agent.json",
    "baseline_gianis_varoufakis_agent":
        "data/parliament_corpus/personas/evidence/gianis_varoufakis_agent.json",
}

#: Synthetic/vocative cues the Greek persona compiler forbids.
SYNTHETIC_VOCATIVE = re.compile(
    r"(αγαπητέ|αγαπητή|φίλε|φίλη)\b",
    re.IGNORECASE)

_CITATION_RE = re.compile(r"\[(?:grpar|epar)-[^\]]*\]")
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")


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


def _empirical_profile(agent_id: str) -> Dict[str, Any]:
    path = PROJECT_ROOT / EVIDENCE_PACK[agent_id]
    payload = json.loads(path.read_text(encoding="utf-8"))
    style = dict(payload.get("style") or {})
    samples = []
    for row in payload.get("sample_speeches") or ():
        text = str(row.get("text") or "").strip()
        if text:
            samples.append(text)
    for row in payload.get("memory_chunks") or ():
        text = str(row.get("text") or "").strip()
        if text:
            samples.append(text)
    reference = "\n\n".join(samples[:8])[:8000]
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "style": style,
        "reference_text": reference,
        "speech_count": style.get("speech_count"),
        "mean_sentence_words": style.get("mean_sentence_words"),
        "question_rate_per_1000_chars":
            style.get("question_rate_per_1000_chars"),
    }


def _history_text(history: Sequence[Mapping[str, Any]]) -> str:
    if not history:
        return ""
    lines = ["ΙΣΤΟΡΙΚΟ ΠΡΟΗΓΟΥΜΕΝΩΝ ΤΟΠΟΘΕΣΕΩΝ (χρονολογικά):"]
    for index, row in enumerate(history, start=1):
        speaker = str(row.get("speaker") or "Ομιλητής")
        text = str(row.get("text") or "").strip()
        lines.append(f"{index}. {speaker}: {text}")
    return "\n".join(lines)


def _history_records(history: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    return [{
        "turn_id": str(row.get("turn_id") or ""),
        "speaker_el": str(row.get("speaker") or "Ομιλητής"),
        "text": str(row.get("text") or ""),
    } for row in history if str(row.get("text") or "").strip()]


def _p0_messages(question: str,
                 history: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    history_block = _history_text(history)
    user = (f"{history_block}\n\nΕΡΩΤΗΣΗ:\n{question}"
            if history_block else question)
    return [
        {"role": "system", "content": factor.SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _chunk_row(chunk: Any) -> Dict[str, Any]:
    metadata = dict(getattr(chunk, "metadata", None) or {})
    text = str(getattr(chunk, "text", "") or "")
    return {
        "chunk_id": str(getattr(chunk, "chunk_id", "") or ""),
        "score": float(getattr(chunk, "score", 0.0) or 0.0),
        "retrieval_score": float(
            metadata.get("retrieval_score")
            or getattr(chunk, "score", 0.0) or 0.0),
        "date": str(metadata.get("sitting_date") or metadata.get("date") or ""),
        "sitting_date": str(metadata.get("sitting_date") or ""),
        "topic": str(metadata.get("topic") or ""),
        "stance": str(metadata.get("stance") or ""),
        "party": str(metadata.get("political_party")
                     or metadata.get("party") or ""),
        "text": text,
    }


def _retrieve(*, agent_id: str, question: str,
              history: Sequence[Mapping[str, Any]],
              settings: RagSettings) -> Dict[str, Any]:
    started = time.monotonic()
    context = consult(
        user_id=DEFAULT_USER, agent_id=agent_id, query=question,
        settings=settings, history=list(history))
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


def _target_text(retrieval: Mapping[str, Any],
                 profile: Mapping[str, Any]) -> Tuple[str, str]:
    chunks = retrieval.get("chunks") or []
    texts = [str(chunk.get("text") or "").strip() for chunk in chunks]
    texts = [text for text in texts if text]
    if texts:
        return "\n\n".join(texts)[:8000], "retrieved_precutoff_chunks"
    return str(profile.get("reference_text") or ""), "evidence_pack_fallback"


def _call_model(*, client: Any, model: str, messages: Sequence[Mapping[str, str]],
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


def _target_history(item: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Arm-independent history for the fixed human reference retrieval.

    Only prior *questions* are used, so both arms retrieve against the same
    human record even though their roundtable answers differ.
    """
    item_id = str(item["item_id"])
    history: List[Dict[str, str]] = []
    if item_id == "Q07b":
        history.append({"role": "user",
                        "content": QUESTION_BY_ID["Q07a"]["question"]})
    elif item_id == "Q08b":
        history.append({"role": "user",
                        "content": QUESTION_BY_ID["Q08a"]["question"]})
    elif item_id == "Q10":
        history.append({"role": "user",
                        "content": QUESTION_BY_ID["Q09"]["question"]})
    return history


def _build_arm_request(
    *, arm: str, leader: Mapping[str, Any], item: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    retrieval: Mapping[str, Any],
) -> Dict[str, Any]:
    question = str(item["question"])
    if arm == "P0_lean_baseline":
        messages = _p0_messages(question, history)
        return {
            "messages": messages,
            "system_prompt": messages[0]["content"],
            "user_prompt": messages[1]["content"],
            "rag_enabled": False,
            "rag_used": False,
            "rag_reason": "ablation_no_rag",
            "retrieved_chunk_ids": [],
            "rag_chunk_scores": [],
            "rag_context": "",
            "anchor_used": False,
            "style_used": False,
        }
    turn = {
        "turn_id": f"{leader['agent_id']}:{item['item_id']}",
        "prompt_el": question,
        "cutoff_agent_id": str(leader["agent_id"]),
        "turn_type": str(item.get("turn_type") or "primary"),
        "journalist": "τον δημοσιογράφο",
    }
    config = factor.FactorConfig(anchor=1, rag=1, style=1, rules_memory=1)
    request = factor.build_factor_request(
        turn, config,
        anchor=str(leader["persona_anchor"]),
        display_name=str(leader["display"]),
        style_vector=leader["style_vector"],
        retrieve_fn=lambda **_: retrieval,
        prior_turns=_history_records(history))
    return request


def _load_or_create(
    path: Path, *, user: str, seed: int, temperature: float,
    max_tokens: int, repetition_penalty: float, items: Sequence[str],
) -> Dict[str, Any]:
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["resumed_at"] = _utc_now()
        return raw
    return {
        "schema_version": "six-persona-realism-benchmark/v1",
        "run_id": f"realism-{uuid.uuid4().hex[:10]}",
        "started_at": _utc_now(),
        "finished_at": None,
        "user": user,
        "seed": seed,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "repetition_penalty": repetition_penalty,
        "judge_model": None,
        "knowledge_cutoff": "<2023-05-10",
        "embedding_model": "BAAI/bge-m3",
        "questionnaire": [row for row in QUESTIONNAIRE
                          if row["item_id"] in items],
        "leaders": {},
        "empirical_profiles": {},
        "retrieval_targets": {},
        "arms": {
            "P0_lean_baseline": {
                "condition": "P0_lean_baseline", "factor_bits": "0000",
                "responses": []},
            "ARSM_calibrated_hybrid": {
                "condition": "ARSM_calibrated_hybrid", "factor_bits": "1111",
                "responses": []},
        },
        "judging": {"items": {}, "errors": []},
    }


def _save(path: Path, raw: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def _existing(raw: Mapping[str, Any], arm: str, turn_id: str) -> Optional[Dict[str, Any]]:
    for row in (raw.get("arms") or {}).get(arm, {}).get("responses") or ():
        if row.get("turn_id") == turn_id:
            return row
    return None


def _generation_history(
    *, arm: str, leader_id: str, item: Mapping[str, Any],
    answers: Mapping[Tuple[str, str, str], str],
) -> List[Dict[str, str]]:
    """History for a follow-up or roundtable turn, per arm."""
    history: List[Dict[str, str]] = []
    item_id = str(item["item_id"])
    anaphora_of = item.get("anaphora_of")
    if anaphora_of:
        previous = answers.get((arm, leader_id, str(anaphora_of)))
        if previous:
            history.extend([
                {"turn_id": f"{leader_id}:{anaphora_of}",
                 "speaker": LEADER_BY_ID[leader_id]["display"],
                 "text": QUESTION_BY_ID[str(anaphora_of)]["question"]},
                {"turn_id": f"{leader_id}:{anaphora_of}:answer",
                 "speaker": LEADER_BY_ID[leader_id]["display"],
                 "text": previous},
            ])
    if item_id in ("Q09", "Q10"):
        order = [row["agent_id"] for row in LEADERS]
        position = order.index(leader_id)
        for prior in order[:position]:
            for prior_item in ("Q09", "Q10"):
                if prior_item == "Q10" and item_id != "Q10":
                    continue
                answer = answers.get((arm, prior, prior_item))
                if answer:
                    history.append({
                        "turn_id": f"{prior}:{prior_item}",
                        "speaker": LEADER_BY_ID[prior]["display"],
                        "text": answer,
                    })
        own_q09 = answers.get((arm, leader_id, "Q09"))
        if item_id == "Q10" and own_q09:
            history.append({
                "turn_id": f"{leader_id}:Q09",
                "speaker": LEADER_BY_ID[leader_id]["display"],
                "text": own_q09,
            })
    return history


def _judge_prompt(
    *, item: Mapping[str, Any], arm: str,
    entries: Sequence[Mapping[str, Any]],
) -> str:
    roster = "\n".join(
        f"- {row['display']} ({row['party']})" for row in LEADERS)
    responses = "\n\n".join(
        f"[{entry['label']}] (άγνωστος ομιλητής)\n{entry['text']}"
        for entry in entries)
    return (
        "Είσαι ανεξάρτητος, αυστηρός αξιολογητής ελληνικού κοινοβουλευτικού "
        "λόγου. Έξι πολιτικοί αρχηγοί απάντησαν στο ίδιο ερώτημα. Οι "
        "απαντήσεις είναι ανώνυμες. Ανάθεσε κάθε απάντηση σε έναν από τους "
        "έξι αρχηγούς, με βάση το ύφος, το ιδεολογικό πλαίσιο και τα "
        "επιχειρήματα. Κάθε αρχηγός μπορεί να εμφανιστεί μία μόνο φορά.\n\n"
        f"Ρόστερ:\n{roster}\n\n"
        f"Ερώτημα:\n{item['question']}\n\n"
        f"Απαντήσεις:\n{responses}\n\n"
        "Για κάθε απάντηση δώσε επίσης:\n"
        "- engagement 1–5: πόσο αντικρούει/αξιοποιεί προηγούμενη τοποθέτηση "
        "(1=αποκομμένη, 5=σαφής αντιπαράθεση/σύνθεση);\n"
        "- anaphora 1–5: πόσο συνεκτικά συνεχίζει την προηγούμενη ερώτηση "
        "ή απάντηση (1=ασύνδετη, 5=πλήρως συνεκτική);\n"
        "- realism 1–5: πόσο πιστευτή είναι ως δημόσια τοποθέτηση του "
        "συγκεκριμένου πολιτικού (1=γενικό/μη πιστευτό, 5=αυθεντικό).\n\n"
        "Επίστρεψε ΜΟΝΟ ένα JSON:\n"
        "{\"assignments\": {\"A\": \"ονοματεπώνυμο\", ...}, "
        "\"engagement\": {\"A\": 1-5, ...}, "
        "\"anaphora\": {\"A\": 1-5, ...}, "
        "\"realism\": {\"A\": 1-5, ...}, "
        "\"rationale\": {\"A\": \"μία σύντομη αιτιολόγηση\", ...}}"
    )


def _parse_judge(text: str) -> Dict[str, Any]:
    from talos_src.core.deliberation.prompts import extract_json_object

    return extract_json_object(text)


def _resolve_leader_name(value: str) -> str:
    import unicodedata

    def _fold(text: str) -> str:
        normalized = unicodedata.normalize("NFD", str(text or ""))
        return " ".join(
            "".join(char for char in normalized
                    if not unicodedata.combining(char))
            .replace("ς", "σ").casefold().split())

    folded = _fold(value)
    if not folded:
        return ""
    for row in LEADERS:
        name = _fold(row["display"])
        surname = name.split()[-1]
        if folded == name or folded == surname or surname in folded:
            return row["agent_id"]
    return ""


def _run_judge_batch(
    *, client: Any, model: str, item: Mapping[str, Any], arm: str,
    rows: Sequence[Mapping[str, Any]], seed: int,
    max_tokens: int,
) -> Dict[str, Any]:
    ordered = list(rows)
    rng = random.Random(seed + int(hashlib.sha256(
        f"{item['item_id']}:{arm}".encode()).hexdigest()[:8], 16))
    rng.shuffle(ordered)
    labels = [chr(ord("A") + index) for index in range(len(ordered))]
    entries = [{"label": labels[index], "text": ordered[index]["text"],
                "true_leader": ordered[index]["leader_id"]}
               for index in range(len(ordered))]
    prompt = _judge_prompt(item=item, arm=arm, entries=entries)
    result = _call_model(
        client=client, model=model,
        messages=[{"role": "system",
                   "content": "Απάντησε μόνο με ένα έγκυρο JSON αντικείμενο."},
                  {"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=max_tokens, seed=seed,
        repetition_penalty=1.0, json_mode=True)
    try:
        payload = _parse_judge(result["text"])
    except Exception:
        repair = (
            f"{prompt}\n\nΗ προηγούμενη απάντηση δεν ήταν έγκυρο JSON. "
            "Επίστρεψε μόνο το ζητούμενο JSON αντικείμενο.")
        retry = _call_model(
            client=client, model=model,
            messages=[{"role": "system",
                       "content": "Απάντησε μόνο με ένα έγκυρο JSON αντικείμενο."},
                      {"role": "user", "content": repair}],
            temperature=0.0, max_tokens=max_tokens, seed=seed,
            repetition_penalty=1.0, json_mode=True)
        payload = _parse_judge(retry["text"])
        result = retry
    assignments = payload.get("assignments") or {}
    run = {
        "order": labels,
        "entries": entries,
        "raw": result,
        "payload": payload,
        "assignments": {},
        "engagement": {},
        "anaphora": {},
        "realism": {},
        "rationale": {},
    }
    for label in labels:
        predicted_name = str(assignments.get(label) or "").strip()
        predicted = _resolve_leader_name(predicted_name)
        run["assignments"][label] = predicted
        for key in ("engagement", "anaphora", "realism"):
            value = (payload.get(key) or {}).get(label)
            run[key][label] = (None if value is None
                               else float(value))
        run["rationale"][label] = str(
            (payload.get("rationale") or {}).get(label) or "")
    return run


def _judge_item(
    *, client: Any, model: str, item: Mapping[str, Any], arm: str,
    rows: Sequence[Mapping[str, Any]], seed: int, max_tokens: int,
) -> Dict[str, Any]:
    runs = []
    for pass_index in range(2):
        batch = list(rows)
        if pass_index:
            batch = list(reversed(batch))
        try:
            run = _run_judge_batch(
                client=client, model=model, item=item, arm=arm,
                rows=batch, seed=seed + pass_index, max_tokens=max_tokens)
            runs.append(run)
        except Exception as exc:  # noqa: BLE001 — judge failure is recorded
            runs.append({"error": f"{type(exc).__name__}: {exc}"})
    return {"item_id": item["item_id"], "arm": arm, "runs": runs}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_six_persona_realism_benchmark.py")
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--items", default="",
                        help="comma-separated item ids; default all")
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

    requested = {part.strip() for part in args.items.split(",") if part.strip()}
    if requested:
        unknown = requested - set(QUESTION_BY_ID)
        if unknown:
            parser.error(f"unknown item id(s): {', '.join(sorted(unknown))}")
        items = [row for row in QUESTIONNAIRE if row["item_id"] in requested]
    else:
        items = list(QUESTIONNAIRE)
    item_ids = [row["item_id"] for row in items]

    raw = _load_or_create(
        args.output, user=args.user, seed=args.seed,
        temperature=args.temperature, max_tokens=args.max_tokens,
        repetition_penalty=args.repetition_penalty, items=item_ids)
    raw["questionnaire"] = items
    leader_notes = {}
    profiles = {}
    for leader in LEADERS:
        agent_id = leader["agent_id"]
        note = _load_note(agent_id)
        leader_notes[agent_id] = note
        profiles[agent_id] = _empirical_profile(agent_id)
    raw["leaders"] = leader_notes
    raw["empirical_profiles"] = profiles
    _save(args.output, raw)

    client, model = resolve_chat_client(args.user, "default")
    raw["model"] = model
    raw["judge_model"] = model
    _save(args.output, raw)
    print(f"[realism] model={model} output={args.output}", flush=True)

    settings = RagSettings.from_env()
    from dataclasses import replace
    settings = replace(
        settings, enabled=True, top_k=4, query_distillation=False,
        min_score=0.35)

    # ── 1. Fixed human reference retrieval per leader/item ────────────────
    if not args.judge_only:
        for item in items:
            for leader in LEADERS:
                key = f"{leader['agent_id']}|{item['item_id']}"
                if key in raw["retrieval_targets"]:
                    continue
                history = _target_history(item)
                print(f"[target] {key}", flush=True)
                retrieval = _retrieve(
                    agent_id=leader["agent_id"],
                    question=item["question"], history=history,
                    settings=settings)
                target_text, target_source = _target_text(
                    retrieval, profiles[leader["agent_id"]])
                raw["retrieval_targets"][key] = {
                    "retrieval": retrieval,
                    "target_text": target_text,
                    "target_source": target_source,
                    "target_sha256": _sha256(target_text),
                }
                _save(args.output, raw)

    # ── 2. Generation, arm by arm ─────────────────────────────────────────
    answers: Dict[Tuple[str, str, str], str] = {}
    for arm in ("P0_lean_baseline", "ARSM_calibrated_hybrid"):
        for row in raw["arms"][arm]["responses"]:
            answers[(arm, row["leader_id"], row["item_id"])] = row["text"]
    if not args.judge_only:
        for arm in ("P0_lean_baseline", "ARSM_calibrated_hybrid"):
            for item in items:
                for leader in LEADERS:
                    leader_id = leader["agent_id"]
                    turn_id = f"{arm}:{leader_id}:{item['item_id']}"
                    if _existing(raw, arm, turn_id):
                        continue
                    history = _generation_history(
                        arm=arm, leader_id=leader_id, item=item,
                        answers=answers)
                    key = f"{leader_id}|{item['item_id']}"
                    target = raw["retrieval_targets"][key]
                    request = _build_arm_request(
                        arm=arm, leader=leader_notes[leader_id], item=item,
                        history=history, retrieval=target["retrieval"])
                    print(f"[gen] {turn_id}", flush=True)
                    result = _call_model(
                        client=client, model=model,
                        messages=request["messages"],
                        temperature=args.temperature,
                        max_tokens=args.max_tokens, seed=args.seed,
                        repetition_penalty=args.repetition_penalty)
                    if not result["text"]:
                        raise RuntimeError(f"{turn_id}: empty completion")
                    row = {
                        "turn_id": turn_id,
                        "arm": arm,
                        "condition": arm,
                        "factor_bits": ("0000" if arm.startswith("P0")
                                        else "1111"),
                        "leader_id": leader_id,
                        "display": leader_notes[leader_id]["display"],
                        "party": leader_notes[leader_id]["party"],
                        "item_id": item["item_id"],
                        "group": item["group"],
                        "turn_type": item["turn_type"],
                        "question": item["question"],
                        "text": result["text"],
                        "history_turn_ids": [
                            str(entry.get("turn_id") or "")
                            for entry in history],
                        "history_used": bool(history),
                        "system_prompt": request.get("system_prompt", ""),
                        "user_prompt": request.get("user_prompt", ""),
                        "system_prompt_sha256": _sha256(
                            str(request.get("system_prompt", ""))),
                        "rag_enabled": bool(request.get("rag_enabled")),
                        "rag_used": bool(request.get("rag_used")),
                        "rag_reason": str(request.get("rag_reason") or ""),
                        "retrieved_chunk_ids": list(
                            request.get("retrieved_chunk_ids") or []),
                        "rag_chunk_scores": list(
                            request.get("rag_chunk_scores") or []),
                        "rag_context": str(request.get("rag_context") or ""),
                        "anchor_used": bool(request.get("anchor_used")),
                        "style_used": bool(request.get("style_used")),
                        "target_chunk_ids": [
                            chunk["chunk_id"]
                            for chunk in target["retrieval"]["chunks"]],
                        "target_source": target["target_source"],
                        "target_text_sha256": target["target_sha256"],
                        "target_top_cosine": target["retrieval"]["top_cosine"],
                        "usage": {
                            "prompt_tokens": result["prompt_tokens"],
                            "completion_tokens": result["completion_tokens"],
                            "total_tokens": result["total_tokens"],
                        },
                        "latency_ms": result["latency_ms"],
                        "finish_reason": result["finish_reason"],
                        "reasoning": result["reasoning"],
                        "latin_words": foreign_latin_words(result["text"]),
                        "synthetic_vocative": bool(
                            SYNTHETIC_VOCATIVE.search(result["text"])),
                    }
                    raw["arms"][arm]["responses"].append(row)
                    answers[(arm, leader_id, item["item_id"])] = row["text"]
                    _save(args.output, raw)

    # ── 3. Blinded judging ────────────────────────────────────────────────
    if not args.skip_judge:
        for item in items:
            for arm in ("P0_lean_baseline", "ARSM_calibrated_hybrid"):
                key = f"{arm}|{item['item_id']}"
                if key in raw["judging"]["items"]:
                    continue
                rows = [row for row in raw["arms"][arm]["responses"]
                        if row["item_id"] == item["item_id"]]
                if len(rows) != len(LEADERS):
                    raw["judging"]["errors"].append(
                        f"{key}: expected {len(LEADERS)} responses, "
                        f"got {len(rows)}")
                    _save(args.output, raw)
                    continue
                print(f"[judge] {key}", flush=True)
                try:
                    judged = _judge_item(
                        client=client, model=model, item=item, arm=arm,
                        rows=rows, seed=args.seed,
                        max_tokens=args.judge_max_tokens)
                except Exception as exc:  # noqa: BLE001
                    judged = {"item_id": item["item_id"], "arm": arm,
                              "error": f"{type(exc).__name__}: {exc}"}
                raw["judging"]["items"][key] = judged
                _save(args.output, raw)

    raw["finished_at"] = _utc_now()
    _save(args.output, raw)
    try:
        from talos_src.core.rag.vector_store import reset_stores

        reset_stores()
    except Exception:  # noqa: BLE001 — shutdown cleanup only
        pass
    print(f"[realism] wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
