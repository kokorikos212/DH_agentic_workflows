"""Plurals agent pipeline for Reverse-Question Framing transcription.

Five specialized Plurals personas execute a sequential chain over a Greek
political answer, followed by an independent table-only reconstruction and a
Big-Picture Auditor pass.  Every stage is validated against a strict Pydantic
schema and retried once with the validation error when the model returns
malformed JSON.  The pipeline can run against a local OpenAI-compatible vLLM
backend or a deterministic offline backend for tests/dry runs.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pydantic import ValidationError

from talos_src.core.plurals_runtime import (
    BaseBackend,
    CallableBackend,
    CompletionResult,
    activate_backend,
    clear_last_completion,
    install_plurals_shim,
    take_last_completion,
)
from .question import (
    clean_greek_text,
    AUDITOR_INSTRUCTIONS,
    RECONSTRUCTOR_INSTRUCTIONS,
    ROLE_INSTRUCTIONS,
    ROLE_LABELS,
    ROLE_ORDER,
    ROLE_PERSONAS,
    ArchitectureOutput,
    AuditOutput,
    FinalRow,
    ReconstructionOutput,
    ReframerAOutput,
    ReframerBOutput,
    ReverseQuestionError,
    StanceCodingOutput,
    atomicity_report,
    build_architect_task,
    build_auditor_task,
    build_final_rows,
    build_reframer_a_task,
    build_reframer_b_task,
    build_reconstructor_task,
    build_stance_coder_task,
    find_duplicate_question_pairs,
    greek_letter_ratio,
    inter_persona_agreement,
    language_fidelity_issues,
    nuance_coverage_report,
    parse_json_payload,
    polarity_flip_check,
    render_final_table,
    round_trip_check,
    salience_summary,
    validate_architecture,
    validate_audit,
    validate_coding_payload,
    validate_evidence_verbatim,
    validate_reframer_a,
    validate_reframer_b,
    validation_message,
)

# Plurals imports LiteLLM at import time; install the in-process shim first.
install_plurals_shim()
from plurals.agent import Agent  # noqa: E402

DEFAULT_SEED = 20261221


@dataclass(frozen=True)
class StageSpec:
    role: str
    label: str
    instructions: str
    persona: str
    temperature: float
    max_tokens: int


STAGE_SPECS: Dict[str, StageSpec] = {
    "reframer_a": StageSpec(
        role="reframer_a", label=ROLE_LABELS["reframer_a"],
        instructions=ROLE_INSTRUCTIONS["reframer_a"],
        persona=ROLE_PERSONAS["reframer_a"],
        temperature=0.1, max_tokens=2200),
    "reframer_b": StageSpec(
        role="reframer_b", label=ROLE_LABELS["reframer_b"],
        instructions=ROLE_INSTRUCTIONS["reframer_b"],
        persona=ROLE_PERSONAS["reframer_b"],
        temperature=0.1, max_tokens=3600),
    "question_architect": StageSpec(
        role="question_architect", label=ROLE_LABELS["question_architect"],
        instructions=ROLE_INSTRUCTIONS["question_architect"],
        persona=ROLE_PERSONAS["question_architect"],
        temperature=0.1, max_tokens=3600),
    "stance_coder": StageSpec(
        role="stance_coder", label=ROLE_LABELS["stance_coder"],
        instructions=ROLE_INSTRUCTIONS["stance_coder"],
        persona=ROLE_PERSONAS["stance_coder"],
        temperature=0.0, max_tokens=6144),
    "big_picture_auditor": StageSpec(
        role="big_picture_auditor", label=ROLE_LABELS["big_picture_auditor"],
        instructions=ROLE_INSTRUCTIONS["big_picture_auditor"],
        persona=ROLE_PERSONAS["big_picture_auditor"],
        temperature=0.0, max_tokens=2000),
    "reconstructor": StageSpec(
        role="reconstructor", label="Table-Only Reconstructor",
        instructions=RECONSTRUCTOR_INSTRUCTIONS,
        persona=("A faithful Greek reconstructive summariser who writes only "
                 "from the supplied reverse-question table and separated "
                 "rhetorical-framing list."),
        temperature=0.0, max_tokens=1400),
}


@dataclass
class SpecialistAgent:
    role: str
    label: str
    persona: str
    agent: Any

    def system_instructions(self) -> str:
        return str(getattr(self.agent, "system_instructions", ""))


@dataclass
class PanelResult:
    model: str
    backend_info: Dict[str, Any]
    answer: str
    reframer_a: ReframerAOutput
    reframer_b: ReframerBOutput
    architecture: ArchitectureOutput
    coding: StanceCodingOutput
    rows: List[FinalRow]
    reconstruction: str
    auditor: AuditOutput
    checks: Dict[str, Any]
    table_markdown: str
    raw_outputs: Dict[str, str] = field(default_factory=dict)
    traces: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema": "answer_reframing_pipeline-panel-v1",
            "system": "answer_reframing_pipeline",
            "model": self.model,
            "backend_info": self.backend_info,
            "answer": self.answer,
            "reframer_a": self.reframer_a.model_dump(),
            "reframer_b": self.reframer_b.model_dump(),
            "architecture": self.architecture.model_dump(),
            "coding": self.coding.model_dump(),
            "rows": [row.as_dict() for row in self.rows],
            "salience_summary": salience_summary(self.rows),
            "reconstruction": self.reconstruction,
            "auditor": self.auditor.model_dump(),
            "checks": self.checks,
            "table_markdown": self.table_markdown,
            "raw_outputs": dict(self.raw_outputs),
            "traces": list(self.traces),
        }


def _persona_template(spec: StageSpec) -> str:
    return (
        f"<!-- role: {spec.role} -->\n"
        f"{spec.instructions}\n\n"
        "---\n"
        "PRIVATE SPECIALIST PERSONA (use only as a reasoning lens; never "
        "mention it or biographical details in the JSON):\n"
        "${persona}\n\n"
        "The task contract above takes precedence over persona style. "
        "Return ONE JSON object only, with no markdown fences and no prose.\n"
        "ΥΠΟΧΡΕΩΤΙΚΟΣ ΚΑΝΟΝΑΣ ΓΛΩΣΣΑΣ: Γράψε όλα τα πεδία κειμένου "
        "αποκλειστικά στα ελληνικά με ελληνικό αλφάβητο. Μη χρησιμοποιείς "
        "αγγλικά, κυριλλικά, κινεζικά ή μικτούς χαρακτήρες· επιτρέπονται μόνο "
        "ονόματα και όροι που υπάρχουν αυτούλεκτοι στο κείμενο του ομιλητή "
        "(π.χ. CVC, Metropolitan, trust, funds)."
    )


def build_specialist_agents(*, model: str, seed: int = DEFAULT_SEED,
                            extra_kwargs: Optional[Mapping[str, Any]] = None
                            ) -> Dict[str, SpecialistAgent]:
    """Create the five specialized Plurals personas plus the reconstructor."""

    shared_kwargs = dict(extra_kwargs or {})
    agents: Dict[str, SpecialistAgent] = {}
    for index, role in enumerate((*ROLE_ORDER, "reconstructor")):
        spec = STAGE_SPECS[role]
        agent = Agent(
            persona=spec.persona,
            persona_template=_persona_template(spec),
            model=model,
            kwargs={
                "temperature": spec.temperature,
                "max_tokens": spec.max_tokens,
                "seed": seed + index,
                **shared_kwargs,
            },
        )
        agents[role] = SpecialistAgent(
            role=role, label=spec.label, persona=spec.persona, agent=agent)
    return agents


def _reason_from_meta(meta: Mapping[str, Any]) -> str:
    error = str(meta.get("error") or "")
    lowered = error.lower()
    if meta.get("finish_reason") == "length":
        return "truncated_output"
    if "timeout" in lowered or "timed out" in lowered:
        return "timeout"
    if "context" in lowered or "token" in lowered and "limit" in lowered:
        return "context_overflow"
    return "model_call_failed"


def _run_json_stage(agents: Mapping[str, SpecialistAgent], *,
                    role: str, task: str, validator,
                    stage: str, max_attempts: int = 2,
                    traces: Optional[List[Dict[str, Any]]] = None,
                    debug_dir: Optional[Path] = None,
                    ) -> Tuple[Any, str]:
    spec = agents[role]
    repair_task = task
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        clear_last_completion()
        response = None
        try:
            response = spec.agent.process(task=repair_task)
        except Exception as exc:  # noqa: BLE001 - normalize into stage error
            last_error = f"{type(exc).__name__}: {exc}"
        meta = take_last_completion() or {}
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        finish_reason = meta.get("finish_reason")
        completion_tokens = (meta.get("usage") or {}).get("completion_tokens")
        if not isinstance(response, str) or not response.strip():
            last_error = last_error or str(meta.get("error") or
                                           "agent returned no response")
            reason_code = _reason_from_meta(meta)
            if traces is not None:
                traces.append({
                    "stage": stage, "role": role, "attempt": attempt,
                    "elapsed_ms": elapsed_ms, "finish_reason": finish_reason,
                    "completion_tokens": completion_tokens,
                    "reason_code": reason_code, "error": last_error[:400],
                })
            if attempt >= max_attempts:
                raise ReverseQuestionError(
                    f"{stage} failed [{reason_code}]: {last_error[:400]}")
            repair_task = task
            continue
        if debug_dir is not None and isinstance(response, str):
            debug_dir.mkdir(parents=True, exist_ok=True)
            (debug_dir / f"{role}_attempt{attempt}.txt").write_text(
                response, encoding="utf-8")
        try:
            payload = parse_json_payload(response)
            validated = validator(payload)
            if traces is not None:
                traces.append({
                    "stage": stage, "role": role, "attempt": attempt,
                    "elapsed_ms": elapsed_ms,
                    "response_chars": len(response),
                    "finish_reason": finish_reason,
                    "completion_tokens": completion_tokens,
                    "ok": True,
                })
            return validated, response
        except (ReverseQuestionError, ValidationError, ValueError) as exc:
            last_error = validation_message(exc)
            if traces is not None:
                traces.append({
                    "stage": stage, "role": role, "attempt": attempt,
                    "elapsed_ms": elapsed_ms,
                    "response_chars": len(response),
                    "finish_reason": finish_reason,
                    "completion_tokens": completion_tokens,
                    "ok": False, "error": last_error[:400],
                })
            if attempt >= max_attempts:
                raise ReverseQuestionError(
                    f"{stage} failed after {max_attempts} attempt(s): "
                    f"{last_error}") from exc
            repair_task = (
                f"{task}\n\nREPAIR REQUIRED. Your previous response violated "
                f"the stage contract: {last_error}\n"
                "Return a corrected JSON object only, with no prose outside "
                "the JSON."
            )
    raise ReverseQuestionError(f"{stage} failed: {last_error}")


def _validate_reconstruction(payload: Any) -> ReconstructionOutput:
    if isinstance(payload, Mapping):
        if "reconstruction" not in payload:
            for alias in ("text", "summary", "answer"):
                if alias in payload:
                    payload = {**payload, "reconstruction": payload[alias]}
                    break
    elif isinstance(payload, str):
        payload = {"reconstruction": payload}
    return ReconstructionOutput.model_validate(payload)


def _compact_checks_for_auditor(checks: Mapping[str, Any]) -> Dict[str, Any]:
    nuance = checks.get("nuance_coverage") or {}
    return {
        "polarity_flip": {
            "evaluated": checks["polarity_flip"]["evaluated"],
            "passed": checks["polarity_flip"]["passed"],
            "violations": checks["polarity_flip"]["violations"],
        },
        "duplicate_questions": checks["duplicate_questions"],
        "atomicity": {
            "closed_ended_all": checks["atomicity"]["closed_ended_all"],
            "compound_risk_ids": checks["atomicity"]["compound_risk_ids"],
        },
        "nuance_coverage": {
            "coverage": nuance.get("coverage"),
            "missing_descriptions": [
                item.get("description") for item in nuance.get("missing", [])],
            "rhetorical_leaked_into_policy": nuance.get(
                "rhetorical_leaked_into_policy", 0),
        },
        "round_trip_similarity": checks["round_trip_similarity"],
        "salience_summary": checks.get("salience_summary", {}),
    }


def _assert_greek(value: str, answer: str, label: str,
                  allow_latin: Sequence[str] = ()) -> None:
    issues = language_fidelity_issues(
        value, answer, require_greek=True, allow_latin=allow_latin)
    if issues:
        raise ReverseQuestionError(
            f"{label}: Greek language fidelity failed: "
            + "; ".join(issues[:6]))


def _validate_reframer_a_gr(payload: Any, answer: str) -> ReframerAOutput:
    # Internal analysis notes may contain occasional multilingual token
    # bleed from smaller Greek-capable local models; deterministic cleanup
    # already repairs known homoglyphs/bleeds, and strict Greek fidelity is
    # enforced on the user-facing reverse questions, codings and
    # reconstruction below.
    return validate_reframer_a(payload)


def _validate_reframer_b_gr(payload: Any, answer: str) -> ReframerBOutput:
    return validate_reframer_b(payload)


def _validate_architecture_gr(payload: Any, answer: str) -> ArchitectureOutput:
    parsed = validate_architecture(payload)
    for axis in parsed.sub_axes:
        if re.search(r"\d", axis.reverse_question):
            raise ReverseQuestionError(
                f"sub_axes[{axis.id}].reverse_question must be dequantified: "
                "strip exact numbers/budgets/timeframes from reverse_question "
                "and move them into specific_details")
        _assert_greek(axis.reverse_question, answer,
                      f"sub_axes[{axis.id}].reverse_question")
    for index, item in enumerate(parsed.excluded_rhetorical_items, 1):
        prefix = f"excluded_rhetorical_items[{index}]"
        _assert_greek(item.description, answer, f"{prefix}.description")
        if not item.evidence_quote:
            raise ReverseQuestionError(
                f"{prefix}: evidence_quote is required for excluded "
                "rhetorical items")
        _assert_greek(item.evidence_quote, answer, f"{prefix}.evidence_quote")
        if not validate_evidence_verbatim(answer, item.evidence_quote):
            raise ReverseQuestionError(
                f"{prefix}: evidence_quote must be a verbatim substring of "
                "the original answer")
    return parsed


def _validate_coding_gr(payload: Any, *, answer: str,
                        architecture: ArchitectureOutput) -> StanceCodingOutput:
    parsed = validate_coding_payload(
        payload, architecture=architecture, answer=answer)
    for row in parsed.codings:
        _assert_greek(row.reverse_question, answer,
                      f"coding[{row.id}].reverse_question")
        if row.negated_question:
            _assert_greek(row.negated_question, answer,
                          f"coding[{row.id}].negated_question")
        _assert_greek(row.salience_rationale, answer,
                      f"coding[{row.id}].salience_rationale")
    return parsed


def _validate_reconstruction_gr(payload: Any, answer: str
                                ) -> ReconstructionOutput:
    if isinstance(payload, Mapping) and "reconstruction" in payload:
        payload = {**payload,
                   "reconstruction": clean_greek_text(payload["reconstruction"])}
    elif isinstance(payload, str):
        payload = clean_greek_text(payload)
    parsed = _validate_reconstruction(payload)
    _assert_greek(parsed.reconstruction, answer, "reconstruction")
    return parsed


def run_panel(
    answer: str,
    *,
    backend: BaseBackend,
    model: str,
    seed: int = DEFAULT_SEED,
    max_attempts: int = 2,
    backend_info: Optional[Mapping[str, Any]] = None,
    debug_dir: Optional[Path] = None,
) -> PanelResult:
    """Run the complete 5-persona + reconstruction/audit chain for one panel."""

    if not str(answer or "").strip():
        raise ReverseQuestionError("answer text must be non-empty")
    answer = str(answer).strip()
    activate_backend(backend)
    random.seed(seed)
    extra_agent_kwargs: Dict[str, Any] = {}
    if greek_letter_ratio(answer) >= 0.15 and "qwen" in str(model).lower():
        extra_agent_kwargs["repetition_penalty"] = 1.06
    agents = build_specialist_agents(
        model=model, seed=seed, extra_kwargs=extra_agent_kwargs)
    traces: List[Dict[str, Any]] = []
    raw_outputs: Dict[str, str] = {}

    reframer_a, raw_a = _run_json_stage(
        agents, role="reframer_a", task=build_reframer_a_task(answer),
        validator=lambda payload: _validate_reframer_a_gr(payload, answer),
        stage="reframer_a", max_attempts=max_attempts, traces=traces,
        debug_dir=debug_dir)
    raw_outputs["reframer_a"] = raw_a

    reframer_b, raw_b = _run_json_stage(
        agents, role="reframer_b",
        task=build_reframer_b_task(answer, reframer_a),
        validator=lambda payload: _validate_reframer_b_gr(payload, answer),
        stage="reframer_b", max_attempts=max_attempts, traces=traces,
        debug_dir=debug_dir)
    raw_outputs["reframer_b"] = raw_b

    architecture, raw_arch = _run_json_stage(
        agents, role="question_architect",
        task=build_architect_task(answer, reframer_a, reframer_b),
        validator=lambda payload: _validate_architecture_gr(payload, answer),
        stage="question_architect", max_attempts=max_attempts, traces=traces,
        debug_dir=debug_dir)
    raw_outputs["question_architect"] = raw_arch

    coding, raw_coder = _run_json_stage(
        agents, role="stance_coder",
        task=build_stance_coder_task(answer, architecture),
        validator=lambda payload: _validate_coding_gr(
            payload, answer=answer, architecture=architecture),
        stage="stance_coder", max_attempts=max_attempts, traces=traces,
        debug_dir=debug_dir)
    raw_outputs["stance_coder"] = raw_coder

    rows = build_final_rows(architecture, coding)
    table_markdown = render_final_table(rows)
    polarity = polarity_flip_check(coding.codings)
    questions = [axis.reverse_question for axis in architecture.sub_axes]
    atomicity = atomicity_report(questions)
    duplicates = find_duplicate_question_pairs(questions)
    nuance_coverage = nuance_coverage_report(
        answer, reframer_a, reframer_b, rows)
    salience = salience_summary(rows)
    checks_before_audit = {
        "polarity_flip": polarity,
        "atomicity": atomicity,
        "duplicate_questions": duplicates,
        "nuance_coverage": nuance_coverage,
        "salience_summary": salience,
        "round_trip_similarity": None,
    }

    reconstruction_obj, raw_reconstruction = _run_json_stage(
        agents, role="reconstructor",
        task=build_reconstructor_task(
            rows, architecture.excluded_rhetorical_items),
        validator=lambda payload: _validate_reconstruction_gr(payload, answer),
        stage="reconstructor", max_attempts=max_attempts, traces=traces,
        debug_dir=debug_dir)
    raw_outputs["reconstructor"] = raw_reconstruction
    reconstruction = reconstruction_obj.reconstruction
    basic_round_trip = round_trip_check(answer, reconstruction)
    checks_before_audit["round_trip_similarity"] = basic_round_trip["similarity"]

    auditor, raw_auditor = _run_json_stage(
        agents, role="big_picture_auditor",
        task=build_auditor_task(
            answer, rows, reconstruction,
            _compact_checks_for_auditor(checks_before_audit),
            architecture.excluded_rhetorical_items),
        validator=validate_audit, stage="big_picture_auditor",
        max_attempts=max_attempts, traces=traces, debug_dir=debug_dir)
    raw_outputs["big_picture_auditor"] = raw_auditor

    round_trip = round_trip_check(
        answer, reconstruction,
        auditor_score=auditor.round_trip_faithfulness_score)
    checks: Dict[str, Any] = {
        "polarity_flip": polarity,
        "round_trip": round_trip,
        "round_trip_similarity": round_trip["similarity"],
        "atomicity": atomicity,
        "duplicate_questions": duplicates,
        "nuance_coverage": nuance_coverage,
        "salience_summary": salience,
        "auditor": auditor.model_dump(),
    }
    return PanelResult(
        model=model,
        backend_info=dict(backend_info or {}),
        answer=answer,
        reframer_a=reframer_a,
        reframer_b=reframer_b,
        architecture=architecture,
        coding=coding,
        rows=rows,
        reconstruction=reconstruction,
        auditor=auditor,
        checks=checks,
        table_markdown=table_markdown,
        raw_outputs=raw_outputs,
        traces=traces,
    )


# ---------------------------------------------------------------------------
# Deterministic offline backend (dry-run + tests)
# ---------------------------------------------------------------------------

def _slice(answer: str, start: str, end: Optional[str] = None) -> str:
    index = answer.find(start)
    if index < 0:
        return ""
    if end is None:
        return start
    end_index = answer.find(end, index)
    if end_index < 0:
        return start
    return answer[index:end_index + len(end)]


def _dry_run_quotes(answer: str) -> Dict[str, str]:
    return {
        "teach": _slice(answer, "Δεν έχω διδάξει ποτέ σε ιδιωτικό πανεπιστήμιο."),
        "unis": _slice(
            answer,
            "Υπάρχουν πολύ καλά ιδιωτικά πανεπιστήμια μόνο στις ΗΠΑ, "
            "πουθενά αλλού"),
        "harvard": _slice(
            answer,
            "το Χάρβαρντ δεν είναι ιδιωτικό πανεπιστήμιο — είναι κάτι σαν "
            "ένα trust (καταπίστευμα)."),
        "harvard_goal": _slice(
            answer,
            "δεν γίνεται για να έρθει το Χάρβαρντ στην Ελλάδα"),
        "exploit": _slice(
            answer,
            "Εκμεταλλεύεται την υποχρηματοδότηση του Δημόσιου Πανεπιστημίου."),
        "teachers": _slice(
            answer, "μπορεί να έχει και πολύ καλούς δασκάλους."),
        "hours": _slice(
            answer,
            "τα βάζουν να διδάσκουν σε αυτά τα κολέγια 25 και 30 ώρες τη "
            "βδομάδα"),
        "public": _slice(
            answer,
            "Η ουσία εδώ είναι η ενίσχυση του Δημόσιου Πανεπιστημίου"),
        "funds": _slice(
            answer,
            "όπως η CVC (ή «η σύμπραξη/εταιρεία») που πήρε τη ΔΕΗ, να πάρει "
            "το Metropolitan και το Υγεία"),
        "career": _slice(
            answer,
            "μετά από πέντε χρόνια δεν έχεις καμία ακαδημαϊκή καριέρα."),
        "rhetoric": _slice(
            answer,
            "Η όλη συζήτηση για τα ιδιωτικά πανεπιστήμια εδώ είναι "
            "αποκρουστική."),
        "identity": _slice(
            answer,
            "Και μιλάω αυτή τη στιγμή σαν καθηγητής πανεπιστημίου, θα "
            "ξεχάσω για μια στιγμή ότι είμαι αρχηγός πολιτικού κόμματος"),
    }


def dry_run_payloads(answer: str, *, variant: str = "primary"
                     ) -> Dict[str, Dict[str, Any]]:
    """Deterministic valid payloads for the Varoufakis dry-run/test fixture."""

    quotes = _dry_run_quotes(answer)
    fallback_quote = answer.split(".")[0].strip() + "."
    if not quotes["teach"]:
        quotes = {key: fallback_quote for key in quotes}
    axes = [
        ("Q1", "Έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
         "factual", "teach", -1.0, "αυτοβιογραφικός πραγματολογικός ισχυρισμός"),
        ("Q2", "Υπάρχουν πολύ καλά ιδιωτικά πανεπιστήμια μόνο στις ΗΠΑ;",
         "factual", "unis", 1.0, "συγκριτικός πραγματολογικός ισχυρισμός"),
        ("Q3", "Είναι το Χάρβαρντ ένα συνηθισμένο ιδιωτικό πανεπιστήμιο;",
         "factual", "harvard", -1.0, "θεσμικός πραγματολογικός ισχυρισμός"),
        ("Q4", "Σκοπεύει η θέσπιση ιδιωτικών πανεπιστημίων στην Ελλάδα να "
         "φέρει κορυφαία ξένα ιδρύματα (τύπου Χάρβαρντ) στη χώρα;",
         "policy", "harvard_goal", -1.0, "απόρριψη του σκοπού της μεταρρύθμισης"),
        ("Q5", "Εκμεταλλεύονται τα ιδιωτικά κολέγια την υποχρηματοδότηση "
         "του Δημόσιου Πανεπιστημίου;", "factual", "exploit", 1.0,
         "αιτιώδης μηχανισμός"),
        ("Q6", "Μπορεί ένα ιδιωτικό κολέγιο να έχει και πολύ καλούς "
         "δασκάλους;", "factual", "teachers", 0.8,
         "ρητή παραχώρηση για την ποιότητα των δασκάλων"),
        ("Q7", "Απασχολούν τα κολέγια νέους διδάκτορες με υπερβολικό "
         "ωράριο διδασκαλίας;", "factual", "hours", 1.0,
         "πραγματολογικός ισχυρισμός για τις εργασιακές πρακτικές"),
        ("Q8", "Πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
         "policy", "public", 1.0, "κεντρική κανονιστική πολιτική θέση"),
        ("Q9", "Συνδέονται τα ιδιωτικά κολέγια με επενδυτικά funds που "
         "έχουν αποκτήσει τη ΔΕΗ, το Metropolitan και το Υγεία;",
         "factual", "funds", 1.0, "διαθεματική σύνδεση ιδιοκτησίας"),
        ("Q10", "Καταστρέφει η υπερφόρτωση διδασκαλίας την ακαδημαϊκή "
         "καριέρα των νέων διδακτόρων;", "factual", "career", 1.0,
         "αιτιώδης συνέπεια για νέους ακαδημαϊκούς"),
    ]
    negations = {
        "Q1": "Δεν έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
        "Q2": "Υπάρχουν πολύ καλά ιδιωτικά πανεπιστήμια και εκτός ΗΠΑ;",
        "Q3": "Δεν είναι το Χάρβαρντ ένα συνηθισμένο ιδιωτικό πανεπιστήμιο;",
        "Q4": "Δεν σκοπεύει η θέσπιση ιδιωτικών πανεπιστημίων στην Ελλάδα να "
              "φέρει κορυφαία ξένα ιδρύματα (τύπου Χάρβαρντ) στη χώρα;",
        "Q5": "Δεν εκμεταλλεύονται τα ιδιωτικά κολέγια την υποχρηματοδότηση "
              "του Δημόσιου Πανεπιστημίου;",
        "Q6": "Δεν μπορεί ένα ιδιωτικό κολέγιο να έχει και πολύ καλούς "
              "δασκάλους;",
        "Q7": "Δεν απασχολούν τα κολέγια νέους διδάκτορες με υπερβολικό "
              "ωράριο διδασκαλίας;",
        "Q8": "Δεν πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
        "Q9": "Δεν συνδέονται τα ιδιωτικά κολέγια με επενδυτικά funds που "
              "έχουν αποκτήσει τη ΔΕΗ, το Metropolitan και το Υγεία;",
        "Q10": "Δεν καταστρέφει η υπερφόρτωση διδασκαλίας την ακαδημαϊκή "
               "καριέρα των νέων διδακτόρων;",
    }
    if variant == "secondary":
        adjusted = {
            "Q1": -0.9, "Q2": 0.9, "Q3": -0.8, "Q4": -0.9, "Q5": 0.8,
            "Q6": 0.6, "Q7": 0.9, "Q8": 0.9, "Q9": 0.8, "Q10": 0.9,
        }
    else:
        adjusted = {}
    reframer_a = {
        "main_themes": [
            "ιδιωτικά πανεπιστήμια", "δημόσιο πανεπιστήμιο",
            "υποχρηματοδότηση", "εργασιακές συνθήκες διδασκόντων",
            "επενδυτικά funds και διασύνδεση με ΔΕΗ/Υγεία",
        ],
        "explicit_positions": [
            {"claim": "Δεν έχει διδάξει ποτέ σε ιδιωτικό πανεπιστήμιο",
             "evidence_quote": quotes["teach"], "policy_domain": "education"},
            {"claim": "Πολύ καλά ιδιωτικά πανεπιστήμια υπάρχουν μόνο στις ΗΠΑ",
             "evidence_quote": quotes["unis"], "policy_domain": "education"},
            {"claim": "Το Χάρβαρντ είναι καταπίστευμα και όχι συμβατικό ιδιωτικό πανεπιστήμιο",
             "evidence_quote": quotes["harvard"], "policy_domain": "education"},
            {"claim": "Το εγχείρημα δεν στοχεύει να φέρει το Χάρβαρντ στην Ελλάδα",
             "evidence_quote": quotes["harvard_goal"], "policy_domain": "education"},
            {"claim": "Τα κολέγια εκμεταλλεύονται την υποχρηματοδότηση του Δημόσιου Πανεπιστημίου",
             "evidence_quote": quotes["exploit"], "policy_domain": "education"},
            {"claim": "Η ενίσχυση του Δημόσιου Πανεπιστημίου είναι η ουσία",
             "evidence_quote": quotes["public"], "policy_domain": "education"},
            {"claim": "Υπάρχει διασύνδεση με funds που πήραν ΔΕΗ, Metropolitan και Υγεία",
             "evidence_quote": quotes["funds"], "policy_domain": "economy"},
        ],
        "policy_instruments": [
            "ενίσχυση του Δημόσιου Πανεπιστημίου",
            "απόκρουση του μοντέλου των ιδιωτικών κολεγίων",
        ],
        "factual_claims": [
            "Δεν έχει διδάξει ποτέ σε ιδιωτικό πανεπιστήμιο.",
            "Το Χάρβαρντ λειτουργεί σαν trust (καταπίστευμα).",
            "Οι νέοι διδάκτορες διδάσκουν 25–30 ώρες την εβδομάδα και χάνουν την ακαδημαϊκή τους καριέρα.",
        ],
    }
    reframer_b = {
        "concessions": [{
            "description": "Παραχωρεί ότι ένα ιδιωτικό κολέγιο μπορεί να έχει πολύ καλούς δασκάλους",
            "evidence_quote": quotes["teachers"],
        }],
        "conditions": [{
            "description": "Η ύπαρξη καλών ιδιωτικών πανεπιστημίων εξαρτάται από το ειδικό πλαίσιο των ΗΠΑ",
            "evidence_quote": quotes["unis"],
        }],
        "contradictions_or_tensions": [{
            "description": "Επικρίνει τη συζήτηση ως αποκρουστική αλλά μιλά ως καθηγητής πανεπιστημίου",
            "evidence_quote": quotes["rhetoric"],
        }],
        "rhetorical_framing": [
            {"description": "Έντονη ηθική/συναισθηματική απόρριψη της συζήτησης",
             "evidence_quote": quotes["rhetoric"]},
            {"description": "Επίκληση της ιδιότητας του καθηγητή πανεπιστημίου",
             "evidence_quote": _slice(
                 answer,
                 "Και μιλάω αυτή τη στιγμή σαν καθηγητής πανεπιστημίου")},
        ],
        "cross_thematic_links": [
            {"description": "Σύνδεση των ιδιωτικών κολεγίων με επενδυτικά funds σε ΔΕΗ, Metropolitan και Υγεία",
             "evidence_quote": quotes["funds"]},
            {"description": "Σύνδεση με την υποχρηματοδότηση του Δημόσιου Πανεπιστημίου",
             "evidence_quote": quotes["exploit"]},
        ],
        "implicit_stances": [{
            "description": "Η υπερφόρτωση διδασκαλίας καίει την ακαδημαϊκή προοπτική των νέων διδακτόρων",
            "evidence_quote": quotes["career"],
        }],
    }
    specific_details = {
        "Q7": ["25 έως 30 ώρες διδασκαλίας την εβδομάδα"],
    }
    salience_profiles = {
        "Q1": (0.1, "biographical_demographic",
               "Αυτοβιογραφική δήλωση χωρίς άμεση πολιτική ή ιδεολογική προτίμηση."),
        "Q2": (0.4, "factual_institutional",
               "Πραγματολογική παρατήρηση για το θεσμικό πλαίσιο των ιδιωτικών πανεπιστημίων."),
        "Q3": (0.4, "factual_institutional",
               "Θεσμικός χαρακτηρισμός του Χάρβαρντ χωρίς άμεση πολιτική θέση."),
        "Q4": (0.9, "ideological_policy",
               "Κεντρική πολιτική θέση για τον σκοπό της ίδρυσης ξένου πανεπιστημίου."),
        "Q5": (0.6, "factual_institutional",
               "Αιτιώδης πραγματολογικός ισχυρισμός που στηρίζει την ευρύτερη κριτική στα κολέγια."),
        "Q6": (0.3, "factual_institutional",
               "Ρητή παραχώρηση για την ποιότητα των δασκάλων χωρίς άμεση πολιτική δέσμευση."),
        "Q7": (0.5, "factual_institutional",
               "Πραγματολογικός ισχυρισμός για τις συνθήκες εργασίας που υποστηρίζει την κριτική στα κολέγια."),
        "Q8": (0.9, "ideological_policy",
               "Κεντρική κανονιστική θέση υπέρ της ενίσχυσης του Δημόσιου Πανεπιστημίου."),
        "Q9": (0.5, "factual_institutional",
               "Διαθεματική πραγματολογική σύνδεση ιδιοκτησίας και επενδυτικών κεφαλαίων."),
        "Q10": (0.6, "factual_institutional",
                "Αιτιώδης ισχυρισμός για τις επιπτώσεις της υπερφόρτωσης στην ακαδημαϊκή καριέρα."),
    }
    architecture = {
        "sub_axes": [
            {"id": qid, "reverse_question": question,
             "rationale": rationale, "question_type": qtype,
             "specific_details": specific_details.get(qid, [])}
            for qid, question, qtype, _quote_key, _stance, rationale in axes
        ],
        "deduplication_notes": (
            "Split the private-university critique into factual, policy, "
            "concession and cross-thematic axes; excluded pure rhetoric."),
        "excluded_rhetorical_items": [
            {"category": "emotion",
             "description": "Η συζήτηση για τα ιδιωτικά πανεπιστήμια χαρακτηρίζεται έντονα αποκρουστική",
             "evidence_quote": quotes["rhetoric"]},
            {"category": "identity_shift",
             "description": "Ο ομιλητής τοποθετείται ως καθηγητής πανεπιστημίου αντί για αρχηγός πολιτικού κόμματος",
             "evidence_quote": quotes["identity"]},
        ],
    }
    codings = []
    for qid, question, _qtype, quote_key, stance, rationale in axes:
        numeric = adjusted.get(qid, stance)
        negated_numeric = -numeric
        ideological_salience, claim_category, salience_rationale = (
            salience_profiles.get(qid, (0.5, "factual_institutional",
                                        "Πραγματολογική ή θεσμική παρατήρηση.")))
        codings.append({
            "id": qid,
            "reverse_question": question,
            "stance": numeric,
            "evidence": quotes[quote_key],
            "negated_question": negations[qid],
            "negated_stance": negated_numeric,
            "confidence": 0.9,
            "rationale": rationale,
            "ideological_salience": ideological_salience,
            "claim_category": claim_category,
            "salience_rationale": salience_rationale,
        })
    reconstruction = (
        "Ο ομιλητής δηλώνει ότι δεν έχει διδάξει ποτέ σε ιδιωτικό "
        "πανεπιστήμιο και υποστηρίζει ότι πολύ καλά ιδιωτικά πανεπιστήμια "
        "υπάρχουν μόνο στις ΗΠΑ, ενώ το Χάρβαρντ λειτουργεί ως καταπίστευμα "
        "και όχι ως συνηθισμένο ιδιωτικό πανεπιστήμιο. Απορρίπτει την ιδέα "
        "ότι το εγχείρημα φέρνει το Χάρβαρντ στην Ελλάδα και λέει ότι "
        "εκμεταλλεύεται την υποχρηματοδότηση του Δημόσιου Πανεπιστημίου. "
        "Παραδέχεται ότι ένα ιδιωτικό κολέγιο μπορεί να έχει πολύ καλούς "
        "δασκάλους, αλλά επισημαίνει ότι οι νέοι διδάκτορες "
        "υπερφορτώνονται με 25–30 ώρες διδασκαλίας και χάνουν την "
        "ακαδημαϊκή τους καριέρα, ενώ συνδέει τα κολέγια με επενδυτικά "
        "funds που απέκτησαν τη ΔΕΗ, το Metropolitan και το Υγεία. "
        "Η κεντρική θέση του είναι ότι πρέπει να ενισχυθεί το Δημόσιο "
        "Πανεπιστήμιο.")
    auditor = {
        "missed_points": [],
        "duplicates_remaining": [],
        "stance_evidence_mismatches": [],
        "salience_misclassifications": [],
        "ethos_separated_from_policy": True,
        "faithfulness_score": 0.88,
        "round_trip_faithfulness_score": 0.82,
        "summary": (
            "The table preserves the factual claims, the public-university "
            "policy, the teacher-quality concession, the labour-precarity "
            "mechanism and the διαθεματική σύνδεση ιδιοκτησίας; rhetorical "
            "framing is recorded separately and no duplicate sub-axes remain."),
    }
    return {
        "reframer_a": reframer_a,
        "reframer_b": reframer_b,
        "question_architect": architecture,
        "stance_coder": {"codings": codings},
        "reconstructor": {"reconstruction": reconstruction},
        "big_picture_auditor": auditor,
    }


def build_dry_run_backend(answer: str, *, variant: str = "primary"
                          ) -> CallableBackend:
    payloads = dry_run_payloads(answer, variant=variant)

    def responder(messages: List[Dict[str, str]], params: Dict[str, Any]):
        system = "\n".join(
            str(message.get("content", "")) for message in messages
            if message.get("role") == "system")
        role = None
        for candidate in payloads:
            if f"<!-- role: {candidate} -->" in system:
                role = candidate
                break
        if role is None:
            raise ReverseQuestionError("unrecognized role in dry-run prompt")
        return CompletionResult(
            content=json.dumps(payloads[role], ensure_ascii=False),
            finish_reason="stop")

    backend = CallableBackend(responder, model="dry-run-reverse-question")
    backend.payloads = payloads  # type: ignore[attr-defined]
    return backend


def panel_to_dict(panel: PanelResult) -> Dict[str, Any]:
    return panel.as_dict()


def experiment_to_dict(
    *,
    answer: str,
    primary: PanelResult,
    secondary: Optional[PanelResult] = None,
    agreement: Optional[Dict[str, Any]] = None,
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    primary_salience = salience_summary(primary.rows)
    return {
        "schema": "answer_reframing_pipeline-experiment-v1",
        "system": "answer_reframing_pipeline",
        "answer": answer,
        "table_markdown": primary.table_markdown,
        "mean_ideological_salience": primary_salience[
            "mean_ideological_salience"],
        "claim_category_counts": primary_salience["claim_category_counts"],
        "salience_summary": primary_salience,
        "primary": panel_to_dict(primary),
        "secondary": panel_to_dict(secondary) if secondary else None,
        "inter_persona_agreement": agreement,
        "manifest": manifest or {},
    }


def compute_agreement(primary: PanelResult,
                      secondary: PanelResult) -> Dict[str, Any]:
    return inter_persona_agreement(primary.rows, secondary.rows)


def render_audit_report(primary: PanelResult,
                        agreement: Optional[Dict[str, Any]] = None
                        ) -> str:
    auditor = primary.auditor
    checks = primary.checks
    salience = checks.get("salience_summary") or salience_summary(primary.rows)
    lines = [
        "## Big-Picture Auditor Report",
        "",
        f"**Faithfulness score:** {auditor.faithfulness_score:.2f} · "
        f"**Round-trip faithfulness:** "
        f"{auditor.round_trip_faithfulness_score:.2f}",
        "",
        f"**Ethos/framing separated from policy stances:** "
        f"{'Yes' if auditor.ethos_separated_from_policy else 'No'}",
        "",
        "**Missed points:** "
        + ("None reported." if not auditor.missed_points
           else "; ".join(auditor.missed_points)),
        "",
        "**Duplicates remaining:** "
        + ("None." if not auditor.duplicates_remaining
           else "; ".join(auditor.duplicates_remaining)),
        "",
        "**Stance–evidence mismatches:** "
        + ("None reported." if not auditor.stance_evidence_mismatches
           else "; ".join(auditor.stance_evidence_mismatches)),
        "",
        "**Salience/claim-category misclassifications:** "
        + ("None reported." if not auditor.salience_misclassifications
           else "; ".join(auditor.salience_misclassifications)),
        "",
        "**Separated rhetorical/framing items (excluded from policy table):** "
        + ("None." if not primary.architecture.excluded_rhetorical_items else
           "; ".join(
               f"[{item.category}] {item.description} — «{item.evidence_quote}»"
               for item in primary.architecture.excluded_rhetorical_items)),
        "",
        f"**Auditor summary:** {auditor.summary}",
        "",
        "### Automated Non-Empirical Checks",
        "",
        f"- **Polarity flip test:** "
        f"{checks['polarity_flip']['passed']}/"
        f"{checks['polarity_flip']['evaluated']} passed "
        f"(tolerance ±{checks['polarity_flip']['tolerance']}); "
        f"NA rows skipped: {checks['polarity_flip']['skipped_na']}.",
        f"- **Round-trip semantic similarity:** "
        f"{checks['round_trip']['similarity']:.3f} "
        f"({checks['round_trip']['method']}).",
        f"- **Closed-question atomicity:** "
        f"{checks['atomicity']['count']} sub-axes, all closed="
        f"{checks['atomicity']['closed_ended_all']}, "
        f"compound-risk ids={checks['atomicity']['compound_risk_ids']}.",
        f"- **Duplicate-question pairs:** "
        f"{len(checks['duplicate_questions'])}.",
        f"- **Nuance coverage:** "
        f"{checks['nuance_coverage']['preserved_items']}/"
        f"{checks['nuance_coverage']['total_items']} "
        f"({checks['nuance_coverage']['coverage']:.0%}); "
        f"rhetorical items leaked into policy table: "
        f"{checks['nuance_coverage']['rhetorical_leaked_into_policy']}.",
        f"- **Ideological salience:** mean "
        f"{salience.get('mean_ideological_salience')} "
        f"(rows with salience: {salience.get('rows_with_salience')}); "
        "categories="
        + ", ".join(
            f"{name}={count}"
            for name, count in salience.get(
                "claim_category_counts", {}).items())
        + ".",
    ]
    if agreement:
        lines.extend(["", "### Inter-Persona / Cross-Panel Agreement", ""])
        if agreement.get("unavailable"):
            lines.append(
                "- **Agreement panel unavailable:** "
                f"{agreement.get('error_type', 'error')}: "
                f"{agreement.get('error', 'unknown error')}")
        else:
            overlap = agreement["sub_axis_overlap"]
            stance = agreement["stance_agreement"]
            lines.extend([
                f"- **Matched sub-axes:** {agreement['matched_sub_axes']} "
                f"(Jaccard {overlap['jaccard']:.2f}, overlap "
                f"{overlap['overlap_coefficient']:.2f}).",
                f"- **Stance agreement:** mean |Δ| "
                f"{stance['mean_abs_diff'] if stance['mean_abs_diff'] is not None else 'n/a'}, "
                f"within-tolerance {stance['within_tolerance_rate']}, "
                f"same-sign {stance['same_sign_rate']}, "
                f"Pearson r={stance['pearson_r']}.",
            ])
    return "\n".join(lines)
