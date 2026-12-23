"""FastAPI router for the Plurals Voter Alignment sub-project.

Routes (mounted under ``/api/v1/voter-alignment``):

* ``GET  /leaders``  — speaker directory read from ``config/leaders.yaml``.
* ``GET  /template`` — preloaded template questionnaire for the UI.
* ``POST /template/evaluate`` — alignment metrics for the template answers.
* ``POST /search``   — speaker-scoped RAG search returning ``SpeechChunk``s.
* ``POST /generate`` — enqueue async questionnaire generation; HTTP 202 with
  ``job_id`` immediately, deduplicating identical active requests by
  chunk-ID hash.
* ``GET  /jobs/{job_id}`` — status (``pending|running|completed|failed``),
  current Plurals stage and the final ``Questionnaire`` once complete.
* ``POST /evaluate`` — compute masked alignment metrics for a completed job.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, List, Literal, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config.settings import Settings, load_leaders
from ..metrics.alignment_engine import (
    DEFAULT_POLARITY_TOLERANCE,
    compute_alignment,
)
from ..pipeline.job_manager import (
    JobNotFoundError,
    JobSnapshot,
    QuestionnaireJobManager,
)
from ..pipeline.rag_search import RagSearchClient
from ..schemas.evaluation import AlignmentMetrics, UserAnswer
from ..schemas.questionnaire import Questionnaire
from ..schemas.rag_chunk import SpeechChunk

JobStatus = Literal["pending", "running", "completed", "failed"]
_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[1] / "config"
    / "template_questionnaire.json"
)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker_id: str = Field(min_length=1)
    query: str = ""
    topic: str = ""
    keyword: str = ""
    top_k: Optional[int] = Field(default=None, ge=1, le=50)


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunks: List[SpeechChunk]
    count: int


class LeaderOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    display_name: str
    display_name_en: str = ""
    party: str = ""
    agent_id: str
    speaker_ids: List[str] = Field(default_factory=list)


class LeadersResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    leaders: List[LeaderOption]


class TemplateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questionnaire: Questionnaire
    source_chunks: List[SpeechChunk]


class TemplateEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: List[UserAnswer] = Field(default_factory=list)
    polarity_tolerance: float = Field(
        default=DEFAULT_POLARITY_TOLERANCE, ge=0.0, le=1.0)
    include_rationale_similarity: bool = True


def _load_template() -> TemplateResponse:
    raw = json.loads(_TEMPLATE_PATH.read_text(encoding="utf-8"))
    return TemplateResponse.model_validate(raw)


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk: Optional[SpeechChunk] = None
    chunks: Optional[List[SpeechChunk]] = None

    def resolved_chunks(self) -> List[SpeechChunk]:
        if self.chunk is not None:
            return [self.chunk]
        return list(self.chunks or [])

    @model_validator(mode="after")
    def _one_source(self) -> "GenerateRequest":
        if self.chunk is None and not self.chunks:
            raise ValueError("provide 'chunk' or a non-empty 'chunks' list")
        if self.chunk is not None and self.chunks:
            raise ValueError("provide either 'chunk' or 'chunks', not both")
        selected = self.resolved_chunks()
        speaker_ids = {item.speaker_id for item in selected}
        if len(speaker_ids) != 1:
            raise ValueError(
                "all chunks in one questionnaire must share one speaker_id")
        return self


class GenerateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: JobStatus
    current_stage: Optional[str] = None
    chunk_hash: str
    deduplicated: bool = False


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)
    answers: List[UserAnswer] = Field(default_factory=list)
    polarity_tolerance: float = Field(
        default=DEFAULT_POLARITY_TOLERANCE, ge=0.0, le=1.0)
    include_rationale_similarity: bool = True


def create_router(
    *,
    job_manager: Optional[QuestionnaireJobManager] = None,
    search_client: Optional[RagSearchClient] = None,
    settings: Optional[Settings] = None,
    aligner: Any = None,
) -> APIRouter:
    """Build a router with injectable manager/search/aligner dependencies."""

    resolved_settings = settings or Settings.from_env()
    router = APIRouter(
        prefix=resolved_settings.api_prefix,
        tags=["plurals-voter-alignment"],
    )
    lazy_lock = threading.Lock()
    cache: dict[str, Any] = {
        "manager": job_manager,
        "search": search_client,
    }
    compute_metrics = aligner or compute_alignment

    def get_manager() -> QuestionnaireJobManager:
        if cache["manager"] is None:
            with lazy_lock:
                if cache["manager"] is None:
                    cache["manager"] = QuestionnaireJobManager(
                        settings=resolved_settings)
        return cache["manager"]

    def get_search() -> RagSearchClient:
        if cache["search"] is None:
            with lazy_lock:
                if cache["search"] is None:
                    cache["search"] = RagSearchClient(
                        settings=resolved_settings)
        return cache["search"]

    @router.get("/leaders", response_model=LeadersResponse)
    def list_leaders() -> LeadersResponse:
        try:
            directory = load_leaders(resolved_settings.leaders_path)
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc)) from exc
        return LeadersResponse(leaders=[
            LeaderOption(
                key=profile.key,
                display_name=profile.display_name,
                display_name_en=profile.display_name_en,
                party=profile.party,
                agent_id=profile.agent_id,
                speaker_ids=list(profile.speaker_ids),
            )
            for profile in directory.values()
        ])

    @router.get("/template", response_model=TemplateResponse)
    def get_template() -> TemplateResponse:
        try:
            return _load_template()
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc)) from exc

    @router.post("/template/evaluate", response_model=AlignmentMetrics)
    def evaluate_template(
        request: TemplateEvaluationRequest,
    ) -> AlignmentMetrics:
        try:
            template = _load_template()
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc)) from exc
        try:
            return compute_metrics(
                template.questionnaire,
                request.answers,
                polarity_tolerance=request.polarity_tolerance,
                compute_rationale_similarity=(
                    request.include_rationale_similarity),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc)) from exc

    @router.post("/search", response_model=SearchResponse)
    def search_chunks(request: SearchRequest) -> SearchResponse:
        try:
            chunks = get_search().search_speaker(
                request.speaker_id,
                query=request.query,
                topic=request.topic,
                keyword=request.keyword,
                top_k=request.top_k,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc)) from exc
        return SearchResponse(chunks=chunks, count=len(chunks))

    @router.post(
        "/generate",
        response_model=GenerateResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def generate_questionnaire(request: GenerateRequest) -> GenerateResponse:
        try:
            submitted = get_manager().submit(request.resolved_chunks())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc)) from exc
        snapshot = submitted.job
        return GenerateResponse(
            job_id=snapshot.job_id,
            status=snapshot.status,
            current_stage=snapshot.current_stage,
            chunk_hash=snapshot.chunk_hash,
            deduplicated=submitted.deduplicated,
        )

    @router.get("/jobs/{job_id}", response_model=JobSnapshot)
    def get_job(job_id: str) -> JobSnapshot:
        try:
            return get_manager().get_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"unknown job_id: {job_id}") from exc

    @router.post("/evaluate", response_model=AlignmentMetrics)
    def evaluate_alignment(request: EvaluationRequest) -> AlignmentMetrics:
        try:
            snapshot = get_manager().get_job(request.job_id)
        except JobNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"unknown job_id: {request.job_id}") from exc
        if snapshot.status != "completed" or snapshot.questionnaire is None:
            detail = (
                f"job {request.job_id} is not completed "
                f"(status={snapshot.status})")
            if snapshot.error:
                detail += f": {snapshot.error}"
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=detail)
        try:
            return compute_metrics(
                snapshot.questionnaire,
                request.answers,
                polarity_tolerance=request.polarity_tolerance,
                compute_rationale_similarity=(
                    request.include_rationale_similarity),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc)) from exc

    return router


router = create_router()

__all__ = [
    "EvaluationRequest",
    "GenerateRequest",
    "GenerateResponse",
    "JobStatus",
    "LeaderOption",
    "LeadersResponse",
    "SearchRequest",
    "SearchResponse",
    "TemplateEvaluationRequest",
    "TemplateResponse",
    "create_router",
    "router",
]
