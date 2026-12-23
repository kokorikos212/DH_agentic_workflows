"""Run the existing Plurals 6-role Reverse-Question Framing chain.

The orchestration reuses ``answer_reframing_pipeline``'s Plurals agents,
stage runners, validators, deterministic checks and task builders, while
loading the six role instructions from this sub-project's ``prompts/*.md``
templates:

``reframer_a -> reframer_b -> question_architect -> stance_coder ->
reconstructor -> big_picture_auditor``

``question_architect`` produces the canonical positive question q_pos; the
paired q_neg is the Stance Coder's ``negated_question`` (Polarity Flip Test).
The final panel is converted into the public :class:`Questionnaire` schema.
"""

from __future__ import annotations

import random
import re
import unicodedata
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ..config.settings import PACKAGE_DIR, Settings
from ..schemas.questionnaire import (
    ExcludedRhetoricalItem,
    Questionnaire,
    ReverseQuestion,
)
from ..schemas.rag_chunk import SpeechChunk

STAGE_ORDER: Tuple[str, ...] = (
    "reframer_a",
    "reframer_b",
    "question_architect",
    "stance_coder",
    "reconstructor",
    "big_picture_auditor",
)

PROMPT_FILES: Dict[str, str] = {
    "reframer_a": "reframer_a_policy.md",
    "reframer_b": "reframer_b_pragmatics.md",
    "question_architect": "architect_pair.md",
    "stance_coder": "stance_coder.md",
    "reconstructor": "reconstructor.md",
    "big_picture_auditor": "auditor.md",
}

StageCallback = Callable[[str], None]
StageOutputCallback = Callable[[str, Any], None]


class QuestionnaireGenerationError(RuntimeError):
    """The 6-role pipeline failed or produced an invalid questionnaire."""


def _strip_markdown_title(text: str) -> str:
    lines = text.replace("\r\n", "\n").splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines.pop(0)
    return "\n".join(lines).strip() + "\n"


def load_prompt_templates(
    prompts_dir: Optional[Union[Path, str]] = None,
) -> Dict[str, str]:
    """Load the six markdown prompt templates keyed by stage role."""

    directory = Path(prompts_dir) if prompts_dir else PACKAGE_DIR / "prompts"
    prompts: Dict[str, str] = {}
    for role, filename in PROMPT_FILES.items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing prompt template: {path}")
        text = _strip_markdown_title(path.read_text(encoding="utf-8"))
        if not text.strip():
            raise ValueError(f"prompt template is empty: {path}")
        prompts[role] = text
    return prompts


def _load_reframing():
    from .. import ensure_talos_src

    ensure_talos_src()
    from answer_reframing_pipeline import pipeline as reframing_pipeline
    from answer_reframing_pipeline import question as reframing_question

    return reframing_question, reframing_pipeline


# ── Evidence-quote repair ────────────────────────────────────────────────
# The shared Plurals validators reject evidence that is not a verbatim
# substring of the speech chunk.  Models sometimes wrap a quote in
# guillemets, normalise accents/case/punctuation, or join two source passages
# with an ellipsis.  We snap such quotes back to the exact source characters
# before validation; genuinely paraphrased quotes are still rejected.

_ELLIPSIS_RE = re.compile(r"\s*(?:\.\.\.|…)\s*")
_WRAPPER_PAIRS = (
    ("«", "»"),
    ('"', '"'),
    ("“", "”"),
    ("‘", "’"),
    ("'", "'"),
    ("`", "`"),
)


def _collapse_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _strip_quote_wrappers(value: str) -> str:
    text = _collapse_text(value)
    for left, right in _WRAPPER_PAIRS:
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
            break
    return re.sub(r"^(?:\.\.\.|…)\s*|\s*(?:\.\.\.|…)$", "", text).strip()


def _fold_letters_with_map(text: str) -> Tuple[str, List[int]]:
    chars: List[str] = []
    index_map: List[int] = []
    for index, char in enumerate(text):
        decomposed = unicodedata.normalize("NFD", char)
        for part in decomposed:
            if unicodedata.combining(part):
                continue
            for folded in part.replace("ς", "σ").casefold():
                if folded.isalnum():
                    chars.append(folded)
                    index_map.append(index)
    return "".join(chars), index_map


def _match_fragment(
    folded_answer: str,
    folded_fragment: str,
    start: int,
) -> Optional[Tuple[int, int]]:
    if not folded_fragment:
        return None
    position = folded_answer.find(folded_fragment, start)
    if position < 0:
        return None
    return position, position + len(folded_fragment)


def _folded_tokens(text: str) -> List[Tuple[str, int, int]]:
    tokens: List[Tuple[str, int, int]] = []
    buffer: List[str] = []
    start = 0
    for index, char in enumerate(text):
        folded, _ = _fold_letters_with_map(char)
        if folded:
            if not buffer:
                start = index
            buffer.append(folded)
        elif buffer:
            tokens.append(("".join(buffer), start, index))
            buffer = []
    if buffer:
        tokens.append(("".join(buffer), start, len(text)))
    return tokens


def _snap_token_subsequence(answer: str, quote: str) -> Optional[str]:
    answer_tokens = _folded_tokens(answer)
    quote_tokens = _folded_tokens(quote)
    if len(quote_tokens) < 3:
        return None
    max_span = len(quote_tokens) + max(2, len(quote_tokens) // 4)
    for start_index, token in enumerate(answer_tokens):
        if token[0] != quote_tokens[0][0]:
            continue
        matched = 1
        end_index = start_index
        upper = min(len(answer_tokens), start_index + max_span)
        for candidate_index in range(start_index + 1, upper):
            if answer_tokens[candidate_index][0] == quote_tokens[matched][0]:
                matched += 1
                end_index = candidate_index
                if matched == len(quote_tokens):
                    start_char = answer_tokens[start_index][1]
                    end_char = answer_tokens[end_index][2]
                    return answer[start_char:end_char].strip()
    return None


def snap_evidence_quote(answer: str, quote: str) -> Optional[str]:
    """Return a verbatim substring of ``answer`` matching ``quote``.

    Exact whitespace-collapsed matches are returned unchanged.  Otherwise the
    quote is matched accent/case/punctuation-insensitively and mapped back to
    the original source characters.  Internal ``…``/``...`` joins map to the
    contiguous source span covering each fragment, and a near-verbatim quote
    with a dropped/missing word is snapped to the minimal source token span.
    A genuine paraphrase (different wording) returns ``None`` and still fails
    validation.
    """

    collapsed_answer = _collapse_text(answer)
    candidate = _strip_quote_wrappers(quote)
    candidate = _collapse_text(re.sub(r"\[[^\]]*\]", " ", candidate))
    if not collapsed_answer or not candidate:
        return None
    if candidate in collapsed_answer:
        return candidate
    folded_answer, index_map = _fold_letters_with_map(collapsed_answer)
    if not folded_answer:
        return None
    parts = [
        part for part in _ELLIPSIS_RE.split(candidate)
        if _collapse_text(part)
    ]
    spans: List[Tuple[int, int]] = []
    cursor = 0
    matched = bool(parts)
    for part in parts:
        folded_part, _ = _fold_letters_with_map(part)
        span = _match_fragment(folded_answer, folded_part, cursor)
        if span is None:
            matched = False
            break
        spans.append(span)
        cursor = span[1]
    if matched and spans:
        start = index_map[spans[0][0]]
        end = index_map[spans[-1][1] - 1] + 1
        return collapsed_answer[start:end].strip()
    return _snap_token_subsequence(collapsed_answer, candidate)


def _repair_quote_fields(
    value: Any,
    answer: str,
    fields: Tuple[str, ...],
) -> Any:
    if isinstance(value, Mapping):
        repaired: Dict[str, Any] = {}
        for key, item in value.items():
            if key in fields and isinstance(item, str):
                snapped = snap_evidence_quote(answer, item)
                repaired[key] = snapped if snapped else item
            else:
                repaired[key] = _repair_quote_fields(item, answer, fields)
        return repaired
    if isinstance(value, list):
        return [
            _repair_quote_fields(item, answer, fields) for item in value
        ]
    return value


def _repair_architecture_payload(
    reframing_question: Any,
    payload: Any,
    answer: str,
) -> Any:
    try:
        normalized = reframing_question.normalize_architecture_payload(payload)
    except Exception:  # noqa: BLE001 — leave malformed payloads to validator
        return payload
    if not isinstance(normalized, Mapping):
        return payload
    return _repair_quote_fields(
        dict(normalized), answer, ("evidence_quote",))


def _repair_reframer_a_payload(
    reframing_question: Any,
    payload: Any,
    answer: str,
) -> Any:
    try:
        normalized = reframing_question.normalize_reframer_a_payload(payload)
    except Exception:  # noqa: BLE001
        return payload
    if not isinstance(normalized, Mapping):
        return payload
    return _repair_quote_fields(
        dict(normalized), answer, ("evidence_quote",))


def _repair_reframer_b_payload(
    reframing_question: Any,
    payload: Any,
    answer: str,
) -> Any:
    try:
        normalized = reframing_question.normalize_reframer_b_payload(payload)
    except Exception:  # noqa: BLE001
        return payload
    if not isinstance(normalized, Mapping):
        return payload
    return _repair_quote_fields(
        dict(normalized), answer, ("evidence_quote",))


def _repair_coding_payload(
    reframing_question: Any,
    payload: Any,
    answer: str,
    architecture: Any,
) -> Any:
    try:
        normalized = reframing_question.normalize_coding_payload(
            payload, architecture)
    except Exception:  # noqa: BLE001
        return payload
    if not isinstance(normalized, Mapping):
        return payload
    return _repair_quote_fields(
        dict(normalized), answer, ("evidence",))


def _build_prompt_agents(
    reframing_question: Any,
    reframing_pipeline: Any,
    *,
    model: str,
    seed: int,
    prompts: Mapping[str, str],
    extra_kwargs: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Instantiate the six Plurals agents with sub-project prompt templates."""

    shared_kwargs = dict(extra_kwargs or {})
    agents: Dict[str, Any] = {}
    # Match the existing pipeline's seed offsets: five specialists then the
    # reconstructor, even though the reconstructor runs before the auditor.
    role_order = (*reframing_question.ROLE_ORDER, "reconstructor")
    for index, role in enumerate(role_order):
        base = reframing_pipeline.STAGE_SPECS[role]
        spec = replace(base, instructions=prompts[role])
        agent = reframing_pipeline.Agent(
            persona=spec.persona,
            persona_template=reframing_pipeline._persona_template(spec),
            model=model,
            kwargs={
                "temperature": spec.temperature,
                "max_tokens": spec.max_tokens,
                "seed": seed + index,
                **shared_kwargs,
            },
        )
        agents[role] = reframing_pipeline.SpecialistAgent(
            role=role,
            label=spec.label,
            persona=spec.persona,
            agent=agent,
        )
    return agents


def _normalize_chunks(
    chunks: Union[SpeechChunk, Sequence[SpeechChunk]],
) -> List[SpeechChunk]:
    if isinstance(chunks, SpeechChunk):
        chunk_list = [chunks]
    elif isinstance(chunks, Mapping):
        chunk_list = [SpeechChunk.model_validate(chunks)]
    else:
        chunk_list = [
            item if isinstance(item, SpeechChunk)
            else SpeechChunk.model_validate(item)
            for item in chunks
        ]
    if not chunk_list:
        raise ValueError("at least one SpeechChunk is required")
    speaker_ids = {chunk.speaker_id for chunk in chunk_list}
    if len(speaker_ids) != 1:
        raise ValueError(
            "all chunks in one questionnaire must share the same speaker_id")
    return chunk_list


def _build_questionnaire(
    *,
    job_id: str,
    chunks: Sequence[SpeechChunk],
    architecture: Any,
    coding: Any,
    rows: Sequence[Any],
    auditor: Any,
    reframing_question: Any,
) -> Questionnaire:
    codings_by_id = {item.id: item for item in coding.codings}
    questions: List[ReverseQuestion] = []
    for row in rows:
        if row.stance is None:
            # NA rows are excluded from alignment, never defaulted to 0.0.
            continue
        coding_row = codings_by_id.get(row.id)
        if coding_row is None:
            continue
        salience = (
            row.ideological_salience
            if row.ideological_salience is not None
            else coding_row.ideological_salience
        )
        if salience is None:
            raise QuestionnaireGenerationError(
                f"{row.id}: numeric stance is missing ideological_salience")
        q_pos = str(coding_row.reverse_question or row.question).strip()
        q_neg = str(coding_row.negated_question or "").strip()
        if not q_neg or q_neg == q_pos:
            q_neg = str(
                reframing_question.negate_greek_question(q_pos) or "").strip()
        if not q_neg or q_neg == q_pos:
            raise QuestionnaireGenerationError(
                f"{row.id}: could not derive a paired q_neg negation")
        questions.append(ReverseQuestion(
            id=row.id,
            q_pos=q_pos,
            q_neg=q_neg,
            politician_stance=row.stance,
            ideological_salience=salience,
            claim_category=row.claim_category,
            textual_evidence=row.evidence,
        ))
    if not questions:
        raise QuestionnaireGenerationError(
            "the Plurals pipeline produced no scorable questions "
            "(all stances were NA)")
    excluded = [
        ExcludedRhetoricalItem(
            category=item.category,
            description=item.description,
            evidence_quote=item.evidence_quote,
        )
        for item in architecture.excluded_rhetorical_items
    ]
    return Questionnaire(
        job_id=job_id,
        source_chunk_ids=[chunk.chunk_id for chunk in chunks],
        speaker_id=chunks[0].speaker_id,
        questions=questions,
        excluded_rhetorical_items=excluded,
        auditor_faithfulness=float(auditor.faithfulness_score),
    )


def run_questionnaire(
    chunks: Union[SpeechChunk, Sequence[SpeechChunk]],
    *,
    job_id: Optional[str] = None,
    backend: Any = None,
    model: Optional[str] = None,
    profile: Optional[str] = None,
    seed: Optional[int] = None,
    max_attempts: Optional[int] = None,
    prompts_dir: Optional[Union[Path, str]] = None,
    on_stage: Optional[StageCallback] = None,
    on_stage_output: Optional[StageOutputCallback] = None,
    debug_dir: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Questionnaire:
    """Run all six Plurals roles over speech chunk(s) and return a questionnaire.

    ``backend`` accepts any ``talos_src.core.plurals_runtime.BaseBackend``
    (tests pass a ``CallableBackend``).  When omitted, the existing local-lab
    endpoint resolver from ``answer_reframing_pipeline.endpoints`` is used.
    ``on_stage`` is called with each stage role just before it starts;
    ``on_stage_output`` is called with ``(stage, validated_payload_dict)``
    once each stage completes, for live progress display.
    """

    chunk_list = _normalize_chunks(chunks)
    answer = "\n\n".join(chunk.text.strip() for chunk in chunk_list)
    if not answer.strip():
        raise ValueError("speech chunk text must not be blank")
    resolved_settings = settings or Settings.from_env()
    prompts = load_prompt_templates(prompts_dir)
    reframing_question, reframing_pipeline = _load_reframing()

    job = job_id or f"local-{uuid.uuid4().hex[:12]}"
    seed_value = int(resolved_settings.seed if seed is None else seed)
    attempts = int(
        resolved_settings.max_attempts if max_attempts is None else max_attempts)
    if attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    if backend is None:
        from answer_reframing_pipeline.endpoints import resolve_lab_backend

        backend, _backend_info = resolve_lab_backend(
            profile or resolved_settings.llm_profile,
            requested_model=model or resolved_settings.llm_model,
        )
        model_name = str(backend.model)
    else:
        model_name = str(
            model or getattr(backend, "model", "") or "injected-model")

    reframing_pipeline.activate_backend(backend)
    random.seed(seed_value)
    extra_kwargs: Dict[str, Any] = {}
    if (reframing_question.greek_letter_ratio(answer) >= 0.15
            and "qwen" in model_name.lower()):
        extra_kwargs["repetition_penalty"] = 1.06
    agents = _build_prompt_agents(
        reframing_question,
        reframing_pipeline,
        model=model_name,
        seed=seed_value,
        prompts=prompts,
        extra_kwargs=extra_kwargs,
    )
    traces: List[Dict[str, Any]] = []

    def notify(stage: str) -> None:
        if on_stage is not None:
            on_stage(stage)

    def emit_stage_output(stage: str, value: Any) -> None:
        if on_stage_output is None:
            return
        payload = (
            value.model_dump(mode="json")
            if hasattr(value, "model_dump")
            else value
        )
        on_stage_output(stage, payload)

    try:
        notify("reframer_a")
        reframer_a, _raw_a = reframing_pipeline._run_json_stage(
            agents,
            role="reframer_a",
            task=reframing_question.build_reframer_a_task(answer),
            validator=lambda payload: reframing_pipeline._validate_reframer_a_gr(
                _repair_reframer_a_payload(
                    reframing_question, payload, answer),
                answer),
            stage="reframer_a",
            max_attempts=attempts,
            traces=traces,
            debug_dir=debug_dir,
        )
        emit_stage_output("reframer_a", reframer_a)

        notify("reframer_b")
        reframer_b, _raw_b = reframing_pipeline._run_json_stage(
            agents,
            role="reframer_b",
            task=reframing_question.build_reframer_b_task(answer, reframer_a),
            validator=lambda payload: reframing_pipeline._validate_reframer_b_gr(
                _repair_reframer_b_payload(
                    reframing_question, payload, answer),
                answer),
            stage="reframer_b",
            max_attempts=attempts,
            traces=traces,
            debug_dir=debug_dir,
        )
        emit_stage_output("reframer_b", reframer_b)

        notify("question_architect")
        architecture, _raw_arch = reframing_pipeline._run_json_stage(
            agents,
            role="question_architect",
            task=reframing_question.build_architect_task(
                answer, reframer_a, reframer_b),
            validator=lambda payload: reframing_pipeline._validate_architecture_gr(
                _repair_architecture_payload(
                    reframing_question, payload, answer),
                answer),
            stage="question_architect",
            max_attempts=attempts,
            traces=traces,
            debug_dir=debug_dir,
        )
        emit_stage_output("question_architect", architecture)

        notify("stance_coder")
        coding, _raw_coding = reframing_pipeline._run_json_stage(
            agents,
            role="stance_coder",
            task=reframing_question.build_stance_coder_task(
                answer, architecture),
            validator=lambda payload: reframing_pipeline._validate_coding_gr(
                _repair_coding_payload(
                    reframing_question, payload, answer, architecture),
                answer=answer,
                architecture=architecture),
            stage="stance_coder",
            max_attempts=attempts,
            traces=traces,
            debug_dir=debug_dir,
        )
        emit_stage_output("stance_coder", coding)

        rows = reframing_question.build_final_rows(architecture, coding)
        polarity = reframing_question.polarity_flip_check(coding.codings)
        questions = [
            axis.reverse_question for axis in architecture.sub_axes]
        atomicity = reframing_question.atomicity_report(questions)
        duplicates = reframing_question.find_duplicate_question_pairs(questions)
        nuance_coverage = reframing_question.nuance_coverage_report(
            answer, reframer_a, reframer_b, rows)
        salience = reframing_question.salience_summary(rows)
        checks_before_audit: Dict[str, Any] = {
            "polarity_flip": polarity,
            "atomicity": atomicity,
            "duplicate_questions": duplicates,
            "nuance_coverage": nuance_coverage,
            "salience_summary": salience,
            "round_trip_similarity": None,
        }

        notify("reconstructor")
        reconstruction_obj, _raw_reconstruction = (
            reframing_pipeline._run_json_stage(
                agents,
                role="reconstructor",
                task=reframing_question.build_reconstructor_task(
                    rows, architecture.excluded_rhetorical_items),
                validator=lambda payload: reframing_pipeline._validate_reconstruction_gr(
                    payload, answer),
                stage="reconstructor",
                max_attempts=attempts,
                traces=traces,
                debug_dir=debug_dir,
            )
        )
        emit_stage_output("reconstructor", reconstruction_obj)
        reconstruction = reconstruction_obj.reconstruction
        basic_round_trip = reframing_question.round_trip_check(
            answer, reconstruction)
        checks_before_audit["round_trip_similarity"] = (
            basic_round_trip["similarity"])

        notify("big_picture_auditor")
        auditor, _raw_auditor = reframing_pipeline._run_json_stage(
            agents,
            role="big_picture_auditor",
            task=reframing_question.build_auditor_task(
                answer,
                rows,
                reconstruction,
                reframing_pipeline._compact_checks_for_auditor(
                    checks_before_audit),
                architecture.excluded_rhetorical_items,
            ),
            validator=reframing_question.validate_audit,
            stage="big_picture_auditor",
            max_attempts=attempts,
            traces=traces,
            debug_dir=debug_dir,
        )
        emit_stage_output("big_picture_auditor", auditor)
    except reframing_question.ReverseQuestionError as exc:
        raise QuestionnaireGenerationError(str(exc)) from exc

    return _build_questionnaire(
        job_id=job,
        chunks=chunk_list,
        architecture=architecture,
        coding=coding,
        rows=rows,
        auditor=auditor,
        reframing_question=reframing_question,
    )


__all__ = [
    "PROMPT_FILES",
    "QuestionnaireGenerationError",
    "STAGE_ORDER",
    "StageCallback",
    "StageOutputCallback",
    "load_prompt_templates",
    "run_questionnaire",
    "snap_evidence_quote",
]
