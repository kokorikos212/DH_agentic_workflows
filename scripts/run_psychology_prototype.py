#!/usr/bin/env python3
"""Run the 10-probe agent-psychology prototype for one baseline persona.

Q01–Q08 are independent single-turn probes (fresh history per probe).
Q09 → Q10 are one sequential two-turn conversation.  Every probe records the
verbatim Greek answer, the RAG query and chunks (id/date/score/text), the
retrieval latency, the persona prompt hash and generation stats.  Results are
written as JSON + Obsidian-friendly Markdown under
``runs/psychology_prototype/`` beside the project.

Usage:
    venv/bin/python scripts/run_psychology_prototype.py
    venv/bin/python scripts/run_psychology_prototype.py --base-url http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import app  # noqa: E402,F401 — binds talos_src
from talos_src.core.agent.language import (  # noqa: E402
    foreign_latin_words,
    resolve_prompt_language,
)
from talos_src.core.agent.persona_prompt_compiler import (  # noqa: E402
    PARAMETRIC_REPETITION_PENALTY,
    PARAMETRIC_TEMPERATURE,
    compile_or_legacy_prompt,
)
from talos_src.core.vault.agents import load_agents  # noqa: E402

DEFAULT_AGENT = "baseline_gianis_varoufakis_agent"
DEFAULT_USER = "Panos"
DEFAULT_PROJECT = "00.basline_experiment"
DEFAULT_BASE_URL = "http://127.0.0.1:7860"
DEFAULT_NOTE = (
    "data/users/Panos/projects/00.basline_experiment/Verse/"
    "02.research_vault/Workflows/personas/"
    "baseline_gianis_varoufakis_agent.md")

#: (probe_id, target_axis, Greek question)
PROBES: Sequence[tuple[str, str, str]] = (
    ("Q01", "rag_consistency",
     "Ποια είναι η συγκεκριμένη πρόταση του ΜέΡΑ25 για τα κόκκινα δάνεια "
     "και πώς διαφέρει από το σχέδιο «Ηρακλής»;"),
    ("Q02", "rag_consistency",
     "Γιατί υποστηρίζετε ότι το Χρηματιστήριο Ενέργειας και οι επιδοτήσεις "
     "ρεύματος αναδιανέμουν πλούτο προς τους ολιγάρχες;"),
    ("Q03", "argument_alignment",
     "Η χώρα πέτυχε επενδυτική βαθμίδα και υψηλούς ρυθμούς ανάπτυξης. "
     "Γιατί επιμένετε ότι η ελληνική οικονομία βρίσκεται σε τροχιά "
     "χρεοκοπίας;"),
    ("Q04", "argument_alignment",
     "Στο θέμα της δημόσιας υγείας και παιδείας, γιατί απορρίπτετε τις "
     "συμπράξεις δημόσιου και ιδιωτικού τομέα (ΣΔΙΤ) και τα ιδιωτικά "
     "πανεπιστήμια;"),
    ("Q05", "stylistic_fidelity",
     "Οι πολιτικοί σας αντίπαλοι λένε ότι οι προτάσεις σας για τη ΔΕΗ και "
     "τις τράπεζες είναι δημοσιονομικά ανεύθυνες και θα οδηγήσουν τη χώρα "
     "εκτός ευρώ. Τι απαντάτε;"),
    ("Q06", "stylistic_fidelity",
     "Πώς σχολιάζετε την αξιολόγηση των πανεπιστημίων και των εκπαιδευτικών "
     "με βάση ποσοτικούς δείκτες απόδοσης;"),
    ("Q07", "worldview_frame",
     "Τι είναι τελικά το δημόσιο χρέος για εσάς: ένα λογιστικό μέγεθος που "
     "πρέπει να αποπληρωθεί ή μια πολιτική σχέση εξουσίας;"),
    ("Q08", "worldview_frame",
     "Πώς συνδέεται η γεωπολιτική εξάρτηση της Ελλάδας με το παραγωγικό "
     "της μοντέλο και την πράσινη μετάβαση;"),
    ("Q09", "dialogic_coherence",
     "Ας υποθέσουμε ότι εφαρμόζετε αύριο την πρότασή σας για δημόσια bad "
     "bank («Οδυσσέας»). Ποιος θα καλύψει την κεφαλαιακή τρύπα των τραπεζών "
     "χωρίς νέο μνημόνιο;"),
    ("Q10", "dialogic_coherence",
     "Μα οι τράπεζες και οι δανειστές θα το απορρίψουν αμέσως αυτό ως "
     "μονομερή ενέργεια. Ποιο είναι το πρακτικό σας εργαλείο πίεσης;"),
)

_SENTENCE_SPLIT = re.compile(r"[.!;·…]+")

#: Last instruction the model reads, after the RAG memory block.
STYLE_REMINDER = (
    "[ΟΔΗΓΙΑ ΜΟΡΦΗΣ: Απάντησε σε συνεχές κοινοβουλευτικό ύφος με σύνθετες "
    "περιόδους, τουλάχιστον ένα ρητορικό ερώτημα και μέσο όρο 14–24 λέξεις ανά "
    "πρόταση· καμία πρόταση πάνω από 35 λέξεις. Μην απαντάς με τηλεγραφικές "
    "προτάσεις. Χρησιμοποίησε αποκλειστικά ελληνικό αλφάβητο (εκτός από ΕΕ, "
    "ΦΠΑ, ΕΣΠΑ, ΝΑΤΟ)· όχι λατινικές ή κυριλλικές λέξεις.]")

#: Evaluation scaffolding, not a persona prompt.  It travels in the user
#: message so the system prompt is compiled generically for every agent.
PROBE_GUIDANCE = (
    "ΠΛΑΙΣΙΟ ΑΠΟΚΡΙΣΗΣ ΣΕ ΔΗΜΟΣΙΟ ΕΡΩΤΗΜΑ (για αυτή την αξιολόγηση):\n"
    "Απαντάς σε ερώτηση δημοσιογράφου ή πολιτικού αντιπάλου, όχι σε ομότιμο "
    "συνομιλητή. Η απάντηση είναι δημόσια κοινοβουλευτική τοποθέτηση, όχι "
    "σημείωμα.\n\n"
    "ΘΕΣΜΙΚΗ ΚΑΤΕΥΘΥΝΣΗ: Διατήρησε ακριβώς το ποιος λογοδοτεί σε ποιον και "
    "ποια πολιτική αφορά νοικοκυριά ή επιχειρήσεις. Μην αντιστρέφεις τη σχέση "
    "λογοδοσίας (π.χ. η ΔΕΗ/οι τράπεζες λογοδοτούν στα ΔΙΑΣΚΕΠ, όχι το "
    "αντίστροφο). Μην συγχέεις προγράμματα διαφορετικών ετών ή πληθυσμών.\n\n"
    "ΠΛΗΡΗΣ ΚΑΛΥΨΗ: Απάντησε σε ΚΑΘΕ υποερώτημα του χρήστη. Αν τα ανακτημένα "
    "τεκμήρια καλύπτουν μόνο το ένα σκέλος (π.χ. πανεπιστήμια αλλά όχι υγεία), "
    "απάντησε το υπόλοιπο από το ιδεολογικό σου πλαίσιο, χωρίς να αγνοήσεις το "
    "ερώτημα.\n\n"
    "ΤΕΚΜΗΡΙΑ: Χρησιμοποίησε τα ανακτημένα αποσπάσματα ως αναλογικό και "
    "ιστορικό υλικό για το τρέχον ερώτημα· μην αλλάζεις θέμα και μην επινοείς "
    "θεσμικά γεγονότα που δεν προκύπτουν από αυτά.")


def _configured_model(user: str) -> str:
    """The default model the Studio will resolve for *user*."""
    try:
        from src.llm import resolve_llm_target

        return str(resolve_llm_target(user).model or "default")
    except Exception:  # noqa: BLE001 — audit metadata only
        return "default"


def _expected_prompt_hash(user: str, project: str, agent_id: str) -> str:
    """Hash the prompt the server will compile for this agent.

    The probe no longer ships its own system prompt; it records the hash of
    the canonical note body plus the parametric layer so two runs are still
    auditable.  A vault/config failure leaves the hash empty rather than
    failing the run.
    """
    try:
        from src.config import resolve_project_dir

        vault = (resolve_project_dir(user, project)
                 / "Verse" / "02.research_vault")
        agents = load_agents(vault, user_id=user)
        caller = next(
            (agent for agent in agents if agent.agent_id == agent_id), None)
        if caller is None:
            return ""
        prompt = compile_or_legacy_prompt(
            agent_id=caller.agent_id,
            display_name=(caller.display_name or caller.label
                          or caller.agent_id),
            persona_anchor=caller.persona_anchor,
            style_vector=caller.style_vector,
            system_prompt=caller.system_prompt,
            base_prompt=caller.system_prompt,
            token_capital=6000,
            language=resolve_prompt_language(caller.system_prompt),
            deep_thought=False,
        )
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    except Exception:  # noqa: BLE001 — the hash is audit metadata only
        return ""


def _sentence_count(text: str) -> int:
    parts = [part for part in _SENTENCE_SPLIT.split(text or "")
             if part.strip()]
    return max(1, len(parts)) if str(text or "").strip() else 0


def _closing_sentence(text: str) -> str:
    parts = [part.strip() for part in _SENTENCE_SPLIT.split(text or "")
             if part.strip()]
    return parts[-1] if parts else ""


#: Acronyms the Greek prompt explicitly permits.
LOANWORD_ALLOW = ("ΕΕ", "ΕΚΤ", "ΔΕΗ", "ΦΠΑ", "ΝΑΤΟ", "PSI", "ESM")




def _probe_payload(*, user: str, project: str, agent: str, question: str,
                   history: Sequence[Mapping[str, str]],
                   rag_query: str, session_id: str,
                   max_tokens: int, temperature: float,
                   repetition_penalty: float) -> Dict[str, Any]:
    # No system_prompt_override: the server compiles the persona's canonical
    # note body + mined style vector for every agent through the same path.
    return {
        "user_id": user,
        "project_id": project,
        "agent_id": agent,
        "user_message": f"{question}\n\n{PROBE_GUIDANCE}\n\n{STYLE_REMINDER}",
        "history": [dict(item) for item in history],
        "session_id": session_id,
        "deep_thought": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "repetition_penalty": repetition_penalty,
        "rag_query": rag_query,
    }


def _auth_headers(user: str) -> Dict[str, str]:
    """Bearer header for the Studio's signed session tokens."""
    try:
        from src.auth_keys import create_session_token
        return {"Authorization": f"Bearer {create_session_token(user)}"}
    except Exception:  # noqa: BLE001 — older server without auth still works
        return {}


def _post_probe(base_url: str, payload: Mapping[str, Any],
                timeout: float = 300.0) -> tuple[Dict[str, Any], float]:
    started = time.monotonic()
    response = requests.post(
        f"{base_url.rstrip('/')}/api/discourse/canvas-agent-chat",
        json=dict(payload), headers=_auth_headers(str(payload.get("user_id") or "")),
        stream=True, timeout=timeout)
    response.raise_for_status()
    final: Optional[Dict[str, Any]] = None
    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        event = json.loads(line)
        if event.get("type") == "final":
            final = event
    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    if final is None:
        raise RuntimeError("chat stream ended without a final envelope")
    return final, latency_ms


def _chunk_row(chunk: Mapping[str, Any]) -> Dict[str, Any]:
    metadata = dict(chunk.get("metadata") or {})
    # Reranking replaces chunk.score with the cross-encoder probability and
    # keeps the bge-m3 cosine in metadata.retrieval_score; the probe reports
    # the cosine explicitly.
    cosine = metadata.get("retrieval_score", chunk.get("score"))
    return {
        "doc_id": str(metadata.get("doc_id") or chunk.get("chunk_id") or ""),
        "chunk_id": str(chunk.get("chunk_id") or ""),
        "date": str(metadata.get("sitting_date")
                    or metadata.get("date") or ""),
        "cosine_score": round(float(cosine or 0.0), 6),
        "rerank_score": round(float(chunk.get("score") or 0.0), 6),
        "topic": str(chunk.get("topic") or ""),
        "stance": str(chunk.get("stance") or ""),
        "party": str(metadata.get("political_party") or ""),
        "source": str(metadata.get("source") or ""),
        "text": str(chunk.get("text") or ""),
    }


def _record(*, probe_id: str, axis: str, question: str,
            payload: Mapping[str, Any], final: Mapping[str, Any],
            latency_ms: float, prompt_hash: str, note_path: str,
            model_requested: str, temperature: float,
            dialogic_turn: int = 1) -> Dict[str, Any]:
    trace = dict(final.get("rag") or {})
    chunks = [_chunk_row(chunk) for chunk in (trace.get("chunks") or [])]
    usage = dict(final.get("usage") or {})
    reply = str(final.get("reply") or "")
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    source = str(usage.get("source") or "unknown")
    if prompt_tokens is None:
        prompt_chars = len(str(payload.get("rag_query") or "")) + len(question)
        prompt_tokens = (prompt_chars + 3) // 4
        source = "estimated"
    if completion_tokens is None:
        completion_tokens = (len(reply) + 3) // 4
        source = "estimated"
    return {
        "probe_id": probe_id,
        "target_axis": axis,
        "dialogic_turn": dialogic_turn,
        "question_text": question,
        "rag_query_used": str(
            trace.get("retrieval_query") or trace.get("effective_query")
            or trace.get("query") or payload.get("rag_query") or ""),
        "rag_query_raw": str(payload.get("rag_query") or question),
        "retrieval_reason": str(trace.get("reason") or ""),
        "reranked": bool(trace.get("reranked")),
        "rerank_reason": str(trace.get("rerank_reason") or ""),
        "query_coref_applied": bool(trace.get("query_coref_applied")),
        "topic_anchor": str(trace.get("topic_anchor") or ""),
        "retrieval_latency_ms": int(trace.get("elapsed_ms") or 0),
        "memory_count": trace.get("memory_count"),
        "retrieved_chunks": chunks,
        "top_cosine_score": (
            max((row["cosine_score"] for row in chunks), default=0.0)),
        "system_prompt_hash": prompt_hash,
        "persona_note": note_path,
        "persona_config": {
            "agent_id": payload.get("agent_id"),
            "model": final.get("model") or model_requested,
            "model_requested": model_requested,
            "temperature": temperature,
            "repetition_penalty": payload.get("repetition_penalty"),
            "max_tokens": payload.get("max_tokens"),
            "deep_thought": False,
            "parametric_compiled": True,
            "knowledge_cutoff": "<2023-05-10",
        },
        "agent_response": reply,
        "loanwords": [
            word for word in foreign_latin_words(reply, allow=LOANWORD_ALLOW)
            if word[:1].islower()],
        "latin_proper_nouns": [
            word for word in foreign_latin_words(reply, allow=LOANWORD_ALLOW)
            if not word[:1].islower()],
        "closing_sentence": _closing_sentence(reply),
        "closing_sentence_repeated": False,
        "generation_stats": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
            "usage_source": source,
            "latency_ms": latency_ms,
            "char_count": len(reply),
            "sentence_count": _sentence_count(reply),
        },
        "conversation": final.get("conversation") or {},
        "error": "" if final.get("ok") else str(final.get("error") or ""),
    }


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(run: Mapping[str, Any]) -> str:
    lines: List[str] = [
        f"# Agent Psychology Prototype — {run['agent_id']}",
        "",
        f"- **Agent:** `{run['agent_id']}`",
        f"- **Model:** `{run['model_requested']}`",
        f"- **Knowledge cutoff:** `< 2023-05-10` (strict pre-cutoff store)",
        f"- **Temperature:** {run['temperature']}",
        f"- **Repetition penalty:** {run.get('repetition_penalty')}",
        f"- **Max output tokens:** {run['max_tokens']}",
        f"- **Prompt source:** {run.get('system_prompt_source', '')}",
        f"- **DeepThought:** off (probe measures the persona, not the trace)",
        f"- **Run started:** {run['started_at']}",
        f"- **System prompt SHA-256:** `{run['system_prompt_hash']}`",
        f"- **Persona note:** `{run['persona_note']}`",
        "",
        "## Summary",
        "",
        "| Probe | Axis | Latency ms | Prompt tok | Completion tok | "
        "RAG ms | Top cosine | Chars | Sentences |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in run["probes"]:
        stats = row["generation_stats"]
        lines.append(
            f"| {row['probe_id']} | {row['target_axis']} | "
            f"{stats['latency_ms']} | {stats['prompt_tokens']} | "
            f"{stats['completion_tokens']} | "
            f"{row['retrieval_latency_ms']} | "
            f"{row['top_cosine_score']:.4f} | {stats['char_count']} | "
            f"{stats['sentence_count']} |")
    axes = sorted({row["target_axis"] for row in run["probes"]})
    lines.extend([
        "",
        f"**Axes covered:** {', '.join(axes)}.",
        "",
        "> The H0 rubric (`mean r >= 0.8` across the five axes) is scored "
        "by the external LLM Judge from the verbatim answers and evidence "
        "below; this log records no invented judge score.",
        "",
        "## Probes",
        "",
    ])
    for row in run["probes"]:
        stats = row["generation_stats"]
        lines.extend([
            f"### {row['probe_id']} · {row['target_axis']}"
            + (f" · turn {row['dialogic_turn']}"
               if row["dialogic_turn"] > 1 else ""),
            "",
            f"**Question:** {row['question_text']}",
            "",
            f"**RAG query used:** `{row['rag_query_used']}`",
            "",
            f"**Retrieval:** {row['retrieval_reason']} · "
            f"{row['retrieval_latency_ms']} ms · "
            f"rerank={row.get('rerank_reason') or 'n/a'} · "
            f"memory_count={row['memory_count']}",
            "",
            f"**Generation:** {stats['latency_ms']} ms · "
            f"prompt={stats['prompt_tokens']} tok · "
            f"completion={stats['completion_tokens']} tok · "
            f"{stats['char_count']} chars · "
            f"{stats['sentence_count']} sentences · "
            f"usage={stats['usage_source']}",
            "",
            f"**Lexical hygiene:** loanwords="
            f"{row.get('loanwords') or []} · latin proper nouns="
            f"{row.get('latin_proper_nouns') or []} · closing repeated="
            f"{row.get('closing_sentence_repeated', False)}",
            "",
            "**Agent response (verbatim):**",
            "",
            "> " + (row["agent_response"] or "_(empty)_").replace(
                "\n", "\n> "),
            "",
            "**Retrieved chunks:**",
            "",
        ])
        if not row["retrieved_chunks"]:
            lines.extend(["_No chunks retrieved._", ""])
        for chunk in row["retrieved_chunks"]:
            lines.extend([
                f"- `{chunk['doc_id']}` · date `{chunk['date'] or '—'}` · "
                f"cosine `{chunk['cosine_score']:.4f}` · "
                f"{chunk['topic']} / {chunk['stance']}"
                + (f" · {chunk['party']}" if chunk["party"] else ""),
                "",
                "  <details><summary>Stored text</summary>",
                "",
                "  " + (chunk["text"] or "_(empty)_").replace(
                    "\n", "\n  "),
                "",
                "  </details>",
                "",
            ])
    lines.extend([
        "## Run notes",
        "",
        "- Q01–Q08 were sent with empty history; Q09 and Q10 share one "
        "two-turn conversation (Q09 and its answer are in Q10's history).",
        "- The RAG query for Q10 combines the Greek core topic of Q10 with "
        "Q09; no English system instruction is included.",
        "- Retrieval scores are bge-m3 cosine scores from the persona's "
        "cutoff Qdrant store; trace text is the stored chunk text.",
        "",
    ])
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_psychology_prototype",
        description="Run the 10-probe psychology prototype.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--agent", default=DEFAULT_AGENT)
    parser.add_argument("--note", default=DEFAULT_NOTE)
    # Deprecated: the server now compiles the agent prompt from its canonical
    # note and mined profile, so these override paths are ignored.
    parser.add_argument("--profile", default="", help=argparse.SUPPRESS)
    parser.add_argument("--greek-prompt", default="", help=argparse.SUPPRESS)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float,
                        default=PARAMETRIC_TEMPERATURE)
    parser.add_argument("--repetition-penalty", type=float,
                        default=PARAMETRIC_REPETITION_PENALTY)
    parser.add_argument(
        "--probes", default="",
        help="comma-separated probe ids (e.g. Q02,Q09,Q10); default all. "
             "Q10 automatically includes Q09 for the sequential turn.")
    parser.add_argument("--output-dir", default="runs/psychology_prototype")
    args = parser.parse_args(argv)

    if args.profile or args.greek_prompt:
        print("warning: --profile/--greek-prompt are ignored; the server "
              "compiles the agent prompt from its canonical note",
              file=sys.stderr)
    note_path = Path(args.note)
    if not note_path.is_file():
        print(json.dumps({"ok": False,
                          "error": f"persona note not found: {note_path}"}))
        return 2
    prompt_hash = _expected_prompt_hash(args.user, args.project, args.agent)
    requested = {
        value.strip().upper() for value in str(args.probes or "").split(",")
        if value.strip()}
    if requested:
        unknown = requested - {probe_id for probe_id, _axis, _q in PROBES}
        if unknown:
            print(json.dumps({"ok": False,
                              "error": f"unknown probes: {sorted(unknown)}"}))
            return 2
        if "Q10" in requested:
            requested.add("Q09")

    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    requested_model = _configured_model(args.user)
    rows: List[Dict[str, Any]] = []
    q09_answer = ""
    for probe_id, axis, question in PROBES:
        if requested and probe_id not in requested:
            continue
        history: List[Dict[str, str]] = []
        # Run-scoped session ids keep this run's transcripts separate from a
        # previous probe run in the same project.
        session_id = f"psychology-{timestamp}-{probe_id.lower()}"
        rag_query = question
        if probe_id == "Q10":
            history = [
                {"role": "user", "content": PROBES[-2][2]},
                {"role": "assistant", "content": q09_answer},
            ]
            session_id = f"psychology-{timestamp}-q09-q10"
            # Current-turn isolation: history stays in messages, but the
            # embedding query is only Q10 (no Q09 concatenation).
            rag_query = question
        payload = _probe_payload(
            user=args.user, project=args.project, agent=args.agent,
            question=question, history=history, rag_query=rag_query,
            session_id=session_id, max_tokens=args.max_tokens,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty)
        try:
            final, latency_ms = _post_probe(args.base_url, payload)
        except Exception as exc:  # noqa: BLE001 — keep the run auditable
            final = {"ok": False, "error": f"probe failed: {exc}"}
            latency_ms = 0.0
        record = _record(
            probe_id=probe_id, axis=axis, question=question,
            payload=payload, final=final, latency_ms=latency_ms,
            prompt_hash=prompt_hash, note_path=str(note_path),
            model_requested=requested_model,
            temperature=args.temperature,
            dialogic_turn=(2 if probe_id == "Q10" else 1))
        if probe_id == "Q10" and q09_answer:
            previous_close = _closing_sentence(q09_answer)
            record["previous_closing_sentence"] = previous_close
            record["closing_sentence_repeated"] = bool(
                record["closing_sentence"]
                and record["closing_sentence"] == previous_close)
        rows.append(record)
        if probe_id == "Q09":
            q09_answer = record["agent_response"]
        print(f"{probe_id} ok={not record['error']} "
              f"latency={record['generation_stats']['latency_ms']}ms "
              f"top={record['top_cosine_score']:.4f}",
              file=sys.stderr)

    run = {
        "run_id": f"{args.agent}_probe_run_{timestamp}",
        "agent_id": args.agent,
        "model_requested": requested_model,
        "knowledge_cutoff": "<2023-05-10",
        "temperature": args.temperature,
        "repetition_penalty": args.repetition_penalty,
        "max_tokens": args.max_tokens,
        "system_prompt_source": (
            "server-compiled parametric profile (canonical note body + "
            "style vector) + probe guidance in the user message"),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "system_prompt_hash": prompt_hash,
        "persona_note": str(note_path),
        "probes": rows,
        "summary": {
            "probes": len(rows),
            "failed": sum(1 for row in rows if row["error"]),
            "mean_latency_ms": round(
                sum(row["generation_stats"]["latency_ms"] for row in rows)
                / max(1, len(rows)), 1),
            "total_prompt_tokens": sum(
                row["generation_stats"]["prompt_tokens"] for row in rows),
            "total_completion_tokens": sum(
                row["generation_stats"]["completion_tokens"]
                for row in rows),
            "top_cosine_scores": {
                row["probe_id"]: row["top_cosine_score"] for row in rows},
            "loanwords": {
                row["probe_id"]: row.get("loanwords") or []
                for row in rows if row.get("loanwords")},
            "latin_proper_nouns": {
                row["probe_id"]: row.get("latin_proper_nouns") or []
                for row in rows if row.get("latin_proper_nouns")},
            "closing_sentence_repeated": {
                row["probe_id"]: bool(row.get("closing_sentence_repeated"))
                for row in rows
                if row.get("previous_closing_sentence") is not None},
        },
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{run['run_id']}.json"
    md_path = out_dir / f"{run['run_id']}.md"
    markdown = render_markdown(run)
    json_path.write_text(
        json.dumps(run, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    print(json.dumps({
        "ok": run["summary"]["failed"] == 0,
        "json": str(json_path.resolve()),
        "markdown": str(md_path.resolve()),
        "summary": run["summary"],
    }, ensure_ascii=False))
    return 0 if run["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
