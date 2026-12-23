"""Alignment metrics between a citizen and a coded politician stance.

Masking contract (non-negotiable)
---------------------------------
``SKIP`` and ``UNSUPPORTED`` answers are excluded from every metric
denominator and are **never** imputed as ``NEUTRAL`` / ``0.0``.  A missing
answer is likewise counted separately and excluded.  The total question count
still anchors coverage and skip/unsupported/missing rates.

Optional rationale similarity
-----------------------------
When ``PANGAIA_EMBED_TOKEN`` is set in the environment (or an embedding
provider is injected), the engine computes the mean cosine similarity between
the citizen's rationale and the politician's verbatim textual evidence over
non-masked answered pairs.  Without the token no network request is made.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from ..config.settings import (
    FORTH_EMBEDDING_MODELS,
    FORTH_EMBEDDINGS_ENDPOINT,
    PANGAIA_EMBED_AUTH_HEADER_ENV,
    PANGAIA_EMBED_TOKEN_ENV,
    Settings,
)
from ..schemas.evaluation import AlignmentMetrics, UserAnswer
from ..schemas.questionnaire import Questionnaire, ReverseQuestion

NEUTRAL_TOLERANCE = 1e-9
DEFAULT_POLARITY_TOLERANCE = 0.25
_ROUND_DIGITS = 4
_EMBEDDING_BATCH_SIZE = 32
_EMBEDDING_MAX_RETRIES = 2
_EMBEDDING_RETRY_BASE_S = 0.25


class EmbeddingError(RuntimeError):
    """An embedding backend failed or returned an unusable response."""


class EmbeddingConfigError(EmbeddingError):
    """An embedding backend is not configured (for example no token)."""


class EmbeddingProvider(Protocol):
    """Minimal provider protocol used by the rationale-similarity hook."""

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        ...


def _round_or_none(value: Optional[float], digits: int = _ROUND_DIGITS
                   ) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _round(value: float, digits: int = _ROUND_DIGITS) -> float:
    return round(float(value), digits)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def cosine_similarity(a: Any, b: Any) -> Optional[float]:
    """Cosine similarity in ``[-1, 1]``; ``None`` for invalid/zero vectors."""

    if a is None or b is None:
        return None
    try:
        left = [float(item) for item in a]
        right = [float(item) for item in b]
    except (TypeError, ValueError):
        return None
    if not left or len(left) != len(right):
        return None
    if not all(math.isfinite(item) for item in left):
        return None
    if not all(math.isfinite(item) for item in right):
        return None
    left_norm = math.sqrt(sum(item * item for item in left))
    right_norm = math.sqrt(sum(item * item for item in right))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return None
    value = sum(x * y for x, y in zip(left, right)) / (
        left_norm * right_norm)
    if not math.isfinite(value):
        return None
    return _clamp(value, -1.0, 1.0)


def _parse_embedding_vectors(data: Any, expected_n: int) -> List[List[float]]:
    """Extract vectors from the several response shapes the endpoint uses."""

    candidates: Any = None
    if isinstance(data, Mapping):
        for key in ("data", "embeddings", "vectors", "result", "results"):
            value = data.get(key)
            if isinstance(value, (list, tuple)):
                candidates = value
                break
            if isinstance(value, Mapping):
                for nested_key in ("embeddings", "vectors", "data", "result"):
                    nested = value.get(nested_key)
                    if isinstance(nested, (list, tuple)):
                        candidates = nested
                        break
                if candidates is not None:
                    break
        if candidates is None and ("embedding" in data or "vector" in data):
            candidates = [data]
    elif isinstance(data, (list, tuple)):
        candidates = data
    if not isinstance(candidates, (list, tuple)):
        raise EmbeddingError(
            "embedding response did not contain a recognised vector list")
    vectors: List[List[float]] = []
    for item in candidates:
        raw: Any = item
        if isinstance(item, Mapping):
            raw = None
            for key in ("embedding", "vector", "values", "embeddings"):
                if key in item:
                    raw = item.get(key)
                    break
            if raw is None:
                raise EmbeddingError("embedding response item has no vector")
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if not isinstance(raw, (list, tuple)):
            raise EmbeddingError("embedding vector is not a list of numbers")
        try:
            numbers = [float(value) for value in raw]
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(
                "embedding vector contains non-numeric values") from exc
        if not numbers or not all(math.isfinite(item) for item in numbers):
            raise EmbeddingError("embedding vector is empty or non-finite")
        vectors.append(numbers)
    if len(vectors) != expected_n:
        raise EmbeddingError(
            f"embedding response returned {len(vectors)} vectors for "
            f"{expected_n} texts")
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1:
        raise EmbeddingError("embedding vectors have inconsistent dimensions")
    return vectors


class ForthEmbeddingClient:
    """Small FORTH/Pangia embeddings client using only the standard library.

    The reading of the token is confined to this class; it is never logged,
    returned, or included in an error message.
    """

    def __init__(
        self,
        *,
        endpoint: Optional[str] = None,
        models: Optional[Sequence[str]] = None,
        token: Optional[str] = None,
        timeout: float = 30.0,
        max_retries: int = _EMBEDDING_MAX_RETRIES,
        batch_size: int = _EMBEDDING_BATCH_SIZE,
        auth_header_spec: Optional[str] = None,
    ) -> None:
        self.endpoint = str(endpoint or FORTH_EMBEDDINGS_ENDPOINT).strip()
        self.models = tuple(
            str(model).strip() for model in (models or FORTH_EMBEDDING_MODELS)
            if str(model).strip()) or tuple(FORTH_EMBEDDING_MODELS)
        if token is None:
            token = os.environ.get(PANGAIA_EMBED_TOKEN_ENV, "")
        self._token = str(token or "").strip()
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.batch_size = max(1, int(batch_size))
        if auth_header_spec is None:
            auth_header_spec = os.environ.get(
                PANGAIA_EMBED_AUTH_HEADER_ENV, "")
        self._auth_header_spec = str(auth_header_spec or "").strip()

    @property
    def available(self) -> bool:
        return bool(self._token)

    def _auth_headers(self) -> List[Tuple[str, str]]:
        if not self._token:
            raise EmbeddingConfigError(
                f"{PANGAIA_EMBED_TOKEN_ENV} is not set")
        candidates: List[Tuple[str, str]] = []
        spec = self._auth_header_spec
        if spec:
            if ":" in spec:
                name, _, value = spec.partition(":")
                name = name.strip()
                value = value.strip()
                if "{token}" in value:
                    value = value.replace("{token}", self._token)
                elif name.lower() == "authorization":
                    if not value or value.lower() in {"bearer", "token"}:
                        value = f"Bearer {self._token}"
                elif not value:
                    value = self._token
                if name:
                    candidates.append((name, value))
            else:
                name = spec
                value = (f"Bearer {self._token}"
                         if name.lower() == "authorization"
                         else self._token)
                candidates.append((name, value))
        for pair in (
            ("Authorization", f"Bearer {self._token}"),
            ("X-API-Key", self._token),
            ("api-key", self._token),
        ):
            if pair not in candidates:
                candidates.append(pair)
        return candidates

    def _post_json(self, payload: Mapping[str, Any],
                   headers: Mapping[str, str]) -> Tuple[int, str, Dict[str, str]]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "talos-plurals-voter-alignment/1.0",
        }
        request_headers.update(headers)
        request = urllib.request.Request(
            self.endpoint, data=body, headers=request_headers, method="POST")
        try:
            with urllib.request.urlopen(
                    request, timeout=self.timeout) as response:
                text = response.read().decode("utf-8", errors="replace")
                return int(getattr(response, "status", 200)), text, dict(
                    getattr(response, "headers", {}) or {})
        except urllib.error.HTTPError as exc:
            try:
                text = exc.read().decode("utf-8", errors="replace")
            except Exception:
                text = ""
            return int(exc.code), text, dict(exc.headers or {})

    def _request_model_batch(self, model: str,
                             texts: Sequence[str]) -> List[List[float]]:
        payload = {"model": model, "texts": list(texts)}
        last_auth_error = "no auth header tried"
        for header_name, header_value in self._auth_headers():
            for attempt in range(self.max_retries):
                try:
                    status, body, headers = self._post_json(
                        payload, {header_name: header_value})
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    if attempt + 1 < self.max_retries:
                        time.sleep(
                            _EMBEDDING_RETRY_BASE_S * (2 ** attempt))
                        continue
                    raise EmbeddingError(
                        f"embedding endpoint network error: "
                        f"{type(exc).__name__}") from exc
                if status == 200:
                    try:
                        data = json.loads(body)
                    except ValueError as exc:
                        raise EmbeddingError(
                            "embedding endpoint returned invalid JSON") from exc
                    return _parse_embedding_vectors(data, len(texts))
                if status in (401, 403):
                    last_auth_error = f"HTTP {status}"
                    break
                if status == 429 or 500 <= status < 600:
                    if attempt + 1 < self.max_retries:
                        retry_after = None
                        for key, value in headers.items():
                            if key.lower() == "retry-after":
                                try:
                                    retry_after = max(
                                        0.0, min(float(value), 5.0))
                                except (TypeError, ValueError):
                                    retry_after = None
                                break
                        time.sleep(
                            retry_after if retry_after is not None
                            else _EMBEDDING_RETRY_BASE_S * (2 ** attempt))
                        continue
                    raise EmbeddingError(
                        f"embedding endpoint HTTP {status} after "
                        f"{self.max_retries} attempts")
                raise EmbeddingError(
                    f"embedding endpoint HTTP {status}: {body[:200]}")
        raise EmbeddingError(
            f"embedding endpoint authentication failed ({last_auth_error})")

    def _request_batch(self, texts: Sequence[str]) -> List[List[float]]:
        errors: List[str] = []
        for model in self.models:
            try:
                return self._request_model_batch(model, texts)
            except EmbeddingError as exc:
                errors.append(f"{model}: {type(exc).__name__}: {exc}")
        raise EmbeddingError("; ".join(errors) or "no embedding model tried")

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        values = [str(text) for text in texts]
        if not values:
            return []
        if not self._token:
            raise EmbeddingConfigError(
                f"{PANGAIA_EMBED_TOKEN_ENV} is not set")
        vectors: List[List[float]] = []
        for start in range(0, len(values), self.batch_size):
            batch = values[start:start + self.batch_size]
            vectors.extend(self._request_batch(batch))
        return vectors

    def embed_text(self, text: str) -> List[float]:
        vectors = self.embed_texts([text])
        return vectors[0]


@dataclass(frozen=True)
class RationaleSimilarityResult:
    mean: Optional[float]
    n: int
    backend: str = ""
    error: Optional[str] = None


def _index_answers(
    questionnaire: Questionnaire,
    answers: Sequence[UserAnswer],
) -> Dict[Tuple[str, str], UserAnswer]:
    known = {question.id for question in questionnaire.questions}
    indexed: Dict[Tuple[str, str], UserAnswer] = {}
    for raw in answers:
        answer = raw if isinstance(raw, UserAnswer) else UserAnswer.model_validate(raw)
        if answer.question_id not in known:
            raise ValueError(
                f"answer references unknown question id "
                f"{answer.question_id!r}")
        key = (answer.question_id, answer.polarity)
        if key in indexed:
            raise ValueError(
                f"duplicate answer for question {answer.question_id!r} "
                f"polarity {answer.polarity!r}")
        indexed[key] = answer
    return indexed


def _primary_answer(
    question_id: str,
    answers_by_key: Mapping[Tuple[str, str], UserAnswer],
) -> Tuple[Optional[UserAnswer], str, str, Optional[float]]:
    """Return ``(answer, polarity_used, status, stance_on_q_pos)``.

    ``q_pos`` is the primary wording.  If only a ``q_neg`` answer exists,
    its stance is mapped to the ``q_pos`` proposition by negating it.  An
    explicit masked ``q_pos`` answer stays masked even if ``q_neg`` exists.
    """

    positive = answers_by_key.get((question_id, "q_pos"))
    negative = answers_by_key.get((question_id, "q_neg"))
    if positive is not None:
        if positive.status == "answered":
            return positive, "q_pos", "answered", positive.resolved_stance
        return positive, "q_pos", positive.status, None
    if negative is not None:
        if negative.status == "answered":
            stance = negative.resolved_stance
            return (negative, "q_neg", "answered",
                    -stance if stance is not None else None)
        return negative, "q_neg", negative.status, None
    return None, "", "missing", None


def _rationale_similarity(
    questionnaire: Questionnaire,
    answers_by_key: Mapping[Tuple[str, str], UserAnswer],
    *,
    embeddings: Optional[EmbeddingProvider] = None,
    settings: Optional[Settings] = None,
) -> RationaleSimilarityResult:
    pairs: List[Tuple[str, str]] = []
    for question in questionnaire.questions:
        answer, _polarity, status, _stance = _primary_answer(
            question.id, answers_by_key)
        if status != "answered" or answer is None:
            continue
        rationale = str(answer.rationale or "").strip()
        evidence = str(question.textual_evidence or "").strip()
        if rationale and evidence:
            pairs.append((rationale, evidence))
    if not pairs:
        return RationaleSimilarityResult(None, 0, backend="",
                                         error=None)

    provider: EmbeddingProvider
    backend = ""
    if embeddings is not None:
        provider = embeddings
        backend = str(getattr(embeddings, "name", "")
                      or type(embeddings).__name__)
    else:
        token_env = (settings.embedding_token_env if settings
                     else PANGAIA_EMBED_TOKEN_ENV)
        token = os.environ.get(token_env, "").strip()
        if not token:
            return RationaleSimilarityResult(None, 0, backend="disabled",
                                             error=None)
        provider = ForthEmbeddingClient(
            endpoint=(settings.embedding_endpoint if settings
                      else FORTH_EMBEDDINGS_ENDPOINT),
            models=(settings.embedding_models if settings
                    else FORTH_EMBEDDING_MODELS),
            token=token,
            timeout=(settings.embedding_timeout_s if settings else 30.0),
        )
        backend = "forth_embeddings_endpoint"

    flat_texts: List[str] = []
    for rationale, evidence in pairs:
        flat_texts.extend([rationale, evidence])
    try:
        vectors = provider.embed_texts(flat_texts)
    except Exception as exc:  # noqa: BLE001 — metric must not crash on provider errors
        return RationaleSimilarityResult(
            None, 0, backend=backend,
            error=f"{type(exc).__name__}: {str(exc)[:300]}")
    if not isinstance(vectors, (list, tuple)) or len(vectors) != len(flat_texts):
        return RationaleSimilarityResult(
            None, 0, backend=backend,
            error="embedding provider returned an unexpected vector count")
    similarities: List[float] = []
    for index in range(len(pairs)):
        left = vectors[2 * index]
        right = vectors[2 * index + 1]
        value = cosine_similarity(left, right)
        if value is not None:
            similarities.append(value)
    if not similarities:
        return RationaleSimilarityResult(
            None, 0, backend=backend,
            error="embedding provider returned no usable vectors")
    return RationaleSimilarityResult(
        mean=_round(sum(similarities) / len(similarities)),
        n=len(similarities),
        backend=backend,
        error=None,
    )


def compute_rationale_similarity(
    questionnaire: Questionnaire,
    answers: Sequence[UserAnswer],
    *,
    embeddings: Optional[EmbeddingProvider] = None,
    settings: Optional[Settings] = None,
) -> RationaleSimilarityResult:
    """Public rationale-vs-evidence cosine hook."""

    by_key = _index_answers(questionnaire, answers)
    return _rationale_similarity(
        questionnaire, by_key, embeddings=embeddings, settings=settings)


def compute_alignment(
    questionnaire: Questionnaire,
    answers: Sequence[UserAnswer],
    *,
    embeddings: Optional[EmbeddingProvider] = None,
    polarity_tolerance: float = DEFAULT_POLARITY_TOLERANCE,
    compute_rationale_similarity: bool = True,
    settings: Optional[Settings] = None,
) -> AlignmentMetrics:
    """Compute all masked alignment metrics for one questionnaire."""

    if not isinstance(questionnaire, Questionnaire):
        questionnaire = Questionnaire.model_validate(questionnaire)
    tolerance = float(polarity_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("polarity_tolerance must be finite and >= 0")

    by_key = _index_answers(questionnaire, answers)
    questions: List[ReverseQuestion] = list(questionnaire.questions)

    n_total = len(questions)
    n_answered = n_skipped = n_unsupported = n_missing = 0
    answered_items: List[Tuple[float, float, float]] = []
    # (user_stance, politician_stance, salience)

    paired_total = paired_valid = 0
    polarity_flips = signed_consistent = 0

    for question in questions:
        _answer, _polarity, status, user_stance = _primary_answer(
            question.id, by_key)
        if status == "answered" and user_stance is not None:
            n_answered += 1
            answered_items.append((
                float(user_stance),
                float(question.politician_stance),
                _clamp(float(question.ideological_salience), 0.0, 1.0),
            ))
        elif status == "skip":
            n_skipped += 1
        elif status == "unsupported":
            n_unsupported += 1
        else:
            n_missing += 1

        positive = by_key.get((question.id, "q_pos"))
        negative = by_key.get((question.id, "q_neg"))
        if positive is not None and negative is not None:
            paired_total += 1
            if positive.status == "answered" and negative.status == "answered":
                pos_stance = positive.resolved_stance
                neg_stance = negative.resolved_stance
                if pos_stance is not None and neg_stance is not None:
                    paired_valid += 1
                    if positive.response == negative.response:
                        polarity_flips += 1
                    if abs(pos_stance + neg_stance) <= tolerance + 1e-9:
                        signed_consistent += 1

    if n_total:
        coverage = n_answered / n_total
        skip_rate = n_skipped / n_total
        unsupported_rate = n_unsupported / n_total
        missing_rate = n_missing / n_total
        masked_rate = 1.0 - coverage
    else:
        coverage = skip_rate = unsupported_rate = missing_rate = 0.0
        masked_rate = 0.0

    # Same-sign polarity agreement over non-neutral answered pairs.
    non_neutral = same_sign = 0
    for user_stance, politician_stance, _salience in answered_items:
        if (abs(user_stance) <= NEUTRAL_TOLERANCE
                or abs(politician_stance) <= NEUTRAL_TOLERANCE):
            continue
        non_neutral += 1
        if (user_stance > 0.0) == (politician_stance > 0.0):
            same_sign += 1
    same_sign_pct = (
        _round(100.0 * same_sign / non_neutral)
        if non_neutral else None
    )

    # Salience-weighted MAE and derived normalized alignment index.
    weighted_sum = 0.0
    weight_total = 0.0
    abs_sum = 0.0
    for user_stance, politician_stance, salience in answered_items:
        difference = abs(user_stance - politician_stance)
        weighted_sum += salience * difference
        weight_total += salience
        abs_sum += difference
    unweighted_mae = (
        abs_sum / n_answered if n_answered else None
    )
    mae_w = (
        weighted_sum / weight_total
        if n_answered and weight_total > 0.0 else None
    )
    a_idx = (
        _clamp(100.0 * (1.0 - (mae_w / 2.0)), 0.0, 100.0)
        if mae_w is not None else None
    )

    if answered_items:
        gaps = [
            abs(user_stance) - abs(politician_stance)
            for user_stance, politician_stance, _salience in answered_items
        ]
        intensity_gap = sum(gaps) / len(gaps)
        intensity_gap_abs = sum(abs(gap) for gap in gaps) / len(gaps)
    else:
        intensity_gap = None
        intensity_gap_abs = None

    polarity_flip_pct = (
        _round(100.0 * polarity_flips / paired_valid)
        if paired_valid else None
    )
    signed_consistency_pct = (
        _round(100.0 * signed_consistent / paired_valid)
        if paired_valid else None
    )

    rationale = RationaleSimilarityResult(None, 0, backend="", error=None)
    if compute_rationale_similarity:
        rationale = _rationale_similarity(
            questionnaire, by_key, embeddings=embeddings, settings=settings)

    return AlignmentMetrics(
        n_total=n_total,
        n_answered=n_answered,
        n_skipped=n_skipped,
        n_unsupported=n_unsupported,
        n_missing=n_missing,
        coverage=_round(coverage),
        coverage_pct=_round(100.0 * coverage),
        skip_rate=_round(skip_rate),
        unsupported_rate=_round(unsupported_rate),
        missing_rate=_round(missing_rate),
        masked_rate=_round(masked_rate),
        same_sign_polarity_agreement=_round_or_none(same_sign_pct),
        polarity_n=non_neutral,
        mae_w=_round_or_none(mae_w),
        unweighted_mae=_round_or_none(unweighted_mae),
        a_idx=_round_or_none(a_idx),
        intensity_gap=_round_or_none(intensity_gap),
        intensity_gap_abs=_round_or_none(intensity_gap_abs),
        paired_total=paired_total,
        paired_valid_n=paired_valid,
        polarity_flip_count=polarity_flips,
        signed_consistency_count=signed_consistent,
        polarity_flip_rate_pct=_round_or_none(polarity_flip_pct),
        signed_consistency_pct=_round_or_none(signed_consistency_pct),
        rationale_evidence_similarity=_round_or_none(rationale.mean),
        rationale_similarity_n=rationale.n,
        rationale_similarity_error=rationale.error,
    )


evaluate_alignment = compute_alignment

__all__ = [
    "DEFAULT_POLARITY_TOLERANCE",
    "EmbeddingConfigError",
    "EmbeddingError",
    "EmbeddingProvider",
    "ForthEmbeddingClient",
    "NEUTRAL_TOLERANCE",
    "RationaleSimilarityResult",
    "compute_alignment",
    "compute_rationale_similarity",
    "cosine_similarity",
    "evaluate_alignment",
]
