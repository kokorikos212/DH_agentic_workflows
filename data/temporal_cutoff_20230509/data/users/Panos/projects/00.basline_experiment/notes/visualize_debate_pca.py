#!/usr/bin/env python3
"""Frozen human-space PCA for the ERT debate ablation runs.

The standard PCA basis is fitted **only** on the 41 ground-truth leader
turns.  The journalist questions are projected passively as reference
anchors; generated answers are projected and never influence the fit.  Two
complementary frozen human bases sit beside it:

* ``residual_pca_model.npz`` — PCA on ``L2Norm(e_real - e_question)`` for the
  same 41 turns, which removes the shared question direction;
* ``lda_model.joblib`` / ``lda_model.npz`` — shrinkage LDA
  (``solver='lsqr'``, ``shrinkage='auto'``) fitted on the same 41 turns and
  labelled by leader.  Because sklearn's ``lsqr`` solver has no
  ``transform``, the 2-D embedding uses an SVD of the class-centered
  coefficient matrix; the axes are saved in the sidecar ``.npz``.

All three bases are frozen in the P0 run directory and reused by every later
condition.  The projection cache records their SHA-256 hashes, so a model
change invalidates the cached projections automatically.

Standalone (cache-backed; no embedding model load):
    python notes/visualize_debate_pca.py --run-dir runs/P0_lean_baseline
    python notes/visualize_debate_pca.py --run-dir runs/P1_... \
        --compare-to P0_lean_baseline
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer

from debate_pipeline_common import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    PROJECT_DIR,
    SPLITS_DIR,
    PipelineError,
    comparison_markdown,
    load_all_splits,
    make_default_embedder,
    normalize_matrix,
    read_json,
    read_jsonl,
    require,
    sha256_file,
    speaker_order,
    write_json,
)

DEFAULT_SEED = 20230510
FIT_SOURCE = "ground_truth_leader_turns_only"
RESIDUAL_FIT_SOURCE = "ground_truth_residuals_only"
LDA_FIT_SOURCE = "ground_truth_leader_turns_only"
CACHE_SCHEMA_VERSION = "factorial-v2"
RESIDUAL_MODEL_FILENAME = "residual_pca_model.npz"
LDA_MODEL_FILENAME = "lda_model.joblib"
PRESENTATION_DPI = 200
PRESENTATION_FIGSIZE = (16, 9)
SPEAKER_COLORS = {
    "Κυριάκος Μητσοτάκης": "#0072B2",
    "Αλέξης Τσίπρας": "#E69F00",
    "Νίκος Ανδρουλάκης": "#009E73",
    "Δημήτρης Κουτσούμπας": "#CC2936",
    "Κυριάκος Βελόπουλος": "#7E57C2",
    "Γιάνης Βαρουφάκης": "#8D6E63",
}
COMPARISON_METRICS = (
    "sim_target", "sim_question", "delta_gain", "cos_residual",
    "mech_f1", "length_ratio", "stylometry_fidelity",
    "speaker_centroid_separation", "question_centroid_distance",
)
PER_LEADER_COMPARISON_METRICS = (
    "sim_target", "delta_gain", "cos_residual", "mech_f1", "length_ratio",
)
STYLOMETRY_KEYS = (
    "mean_sentence_words", "question_rate_per_1k", "first_person_rate",
)
NEGATIVE_DELTA_METRICS = ("delta_gain",)


# ── Ground-truth fit set ────────────────────────────────────────────────────


def collect_pca_fit_texts(
    turns_by_split: Dict[str, Sequence[Dict[str, Any]]]
) -> List[str]:
    """Human-only fit texts: strictly the ground-truth leader turns.

    Journalist questions are **not** fitted; they are projected passively as
    reference anchors by :func:`build_projection_data`.  This keeps PC1/PC2
    anchored on inter-leader political variance rather than prompt variance.
    """
    texts: List[str] = []
    for split in ("train", "test"):
        for turn in turns_by_split.get(split, []):
            truth = str(turn.get("ground_truth_el") or "").strip()
            if truth:
                texts.append(truth)
    return sorted(set(texts))


def fit_text_sha256(texts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for text in sorted(set(str(text) for text in texts)):
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()

def ground_truth_records(
    turns_by_split: Dict[str, Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for split in ("train", "test"):
        for turn in turns_by_split.get(split, []):
            records.append({
                "split": split,
                "turn_id": turn["turn_id"],
                "speaker_el": turn["speaker_el"],
                "round": int(turn["round"]),
                "turn_type": turn["turn_type"],
                "stratum": turn["stratum"],
                "text": str(turn["ground_truth_el"]).strip(),
                "question": str(turn["prompt_el"]).strip(),
            })
    return records


def _residual_fit_hash(records: Sequence[Dict[str, Any]]) -> str:
    return fit_text_sha256([
        f"{record['text']}\x00{record['question']}" for record in records
    ])


def fit_residual_pca(vectors: Any, *,
                     random_state: int = DEFAULT_SEED) -> PCA:
    matrix = normalize_matrix(vectors)
    require(matrix.shape[0] >= 3, "residual PCA needs at least three turns")
    model = PCA(n_components=2, random_state=random_state)
    model.fit(matrix)
    return model


def _fit_scree(vectors: Any, *, random_state: int = DEFAULT_SEED,
               components: int = 10) -> np.ndarray:
    matrix = normalize_matrix(vectors)
    n_components = max(2, min(components, matrix.shape[0] - 1,
                              matrix.shape[1]))
    model = PCA(n_components=n_components, random_state=random_state)
    model.fit(matrix)
    return np.asarray(model.explained_variance_ratio_, dtype=np.float64)


def save_residual_model(
    path: Path,
    model: PCA,
    scree: np.ndarray,
    *,
    records: Sequence[Dict[str, Any]],
    embedding_model: str,
    random_state: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "embedding_model": str(embedding_model),
        "fit_source": RESIDUAL_FIT_SOURCE,
        "fit_text_sha256": _residual_fit_hash(records),
        "n_fit_samples": len(records),
        "random_state": int(random_state),
        "explained_variance_ratio": [
            float(value) for value in np.asarray(
                model.explained_variance_ratio_, dtype=np.float64
            )
        ],
    }
    np.savez_compressed(
        path,
        mean_=np.asarray(model.mean_, dtype=np.float64),
        components_=np.asarray(model.components_, dtype=np.float64),
        explained_variance_ratio_=np.asarray(
            model.explained_variance_ratio_, dtype=np.float64
        ),
        scree_explained_variance_ratio_=np.asarray(
            scree, dtype=np.float64
        ),
        fit_text_sha256=np.array(metadata["fit_text_sha256"]),
        fit_source=np.array(metadata["fit_source"]),
        n_fit_samples=np.array(metadata["n_fit_samples"]),
        embedding_model=np.array(metadata["embedding_model"]),
        random_state=np.array(metadata["random_state"]),
    )
    path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def load_residual_model(path: Path) -> Tuple[FrozenPCA, Dict[str, Any], np.ndarray]:
    path = Path(path)
    require(path.is_file(), f"residual PCA model not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        files = set(getattr(data, "files", []))
        model = FrozenPCA(
            data["mean_"], data["components_"],
            data["explained_variance_ratio_"],
        )
        scree = (
            np.asarray(data["scree_explained_variance_ratio_"],
                       dtype=np.float64)
            if "scree_explained_variance_ratio_" in files
            else np.asarray(data["explained_variance_ratio_"],
                            dtype=np.float64)
        )
        metadata = {
            "embedding_model": str(data["embedding_model"]),
            "fit_source": (
                str(data["fit_source"]) if "fit_source" in files else ""
            ),
            "fit_text_sha256": str(data["fit_text_sha256"]),
            "n_fit_samples": (
                int(data["n_fit_samples"]) if "n_fit_samples" in files else 0
            ),
            "random_state": int(data["random_state"]),
            "explained_variance_ratio": [
                float(value) for value in np.asarray(
                    data["explained_variance_ratio_"]
                )
            ],
        }
    return model, metadata, scree


def ensure_residual_model(
    path: Path,
    vectors: Any,
    records: Sequence[Dict[str, Any]],
    *,
    embedding_model: str,
    random_state: int = DEFAULT_SEED,
    refit: bool = False,
) -> Tuple[FrozenPCA, Dict[str, Any], np.ndarray, str]:
    path = Path(path)
    expected_hash = _residual_fit_hash(records)
    if path.is_file() and not refit:
        model, metadata, scree = load_residual_model(path)
        if metadata.get("fit_source") == RESIDUAL_FIT_SOURCE:
            require(metadata.get("fit_text_sha256") == expected_hash,
                    "existing residual PCA was fitted on different turns; "
                    "pass --refit-pca to rebuild")
            require(metadata.get("embedding_model") == embedding_model,
                    "existing residual PCA uses a different embedding model")
            return model, metadata, scree, "loaded"
    matrix = normalize_matrix(vectors)
    model = fit_residual_pca(matrix, random_state=random_state)
    scree = _fit_scree(matrix, random_state=random_state)
    metadata = save_residual_model(
        path, model, scree, records=records,
        embedding_model=embedding_model, random_state=random_state,
    )
    return FrozenPCA(model.mean_, model.components_,
                     model.explained_variance_ratio_), metadata, scree, "fitted"


def _lda_projection_axes(
    model: LinearDiscriminantAnalysis,
) -> np.ndarray:
    """Two orthogonal axes spanning the fitted LDA discriminant directions.

    ``solver='lsqr'`` does not implement ``transform``; the frozen model's
    coefficient rows still span the discriminant subspace.  An SVD of the
    class-centered coefficient matrix gives a deterministic 2-D embedding of
    exactly that subspace (the same role ``scalings_`` plays for ``eigen``).
    """
    coefficients = np.asarray(model.coef_, dtype=np.float64)
    centered = coefficients - coefficients.mean(axis=0, keepdims=True)
    _, _, right = np.linalg.svd(centered, full_matrices=False)
    axes = np.asarray(right[:2], dtype=np.float64)
    for index in range(axes.shape[0]):
        pivot = int(np.argmax(np.abs(axes[index])))
        if axes[index, pivot] < 0:
            axes[index] = -axes[index]
    return axes


def project_lda(model: Any, vectors: Any) -> np.ndarray:
    matrix = normalize_matrix(vectors)
    axes = getattr(model, "projection_axes_", None)
    if axes is None:
        axes = _lda_projection_axes(model)
        model.projection_axes_ = axes
    return matrix @ np.asarray(axes, dtype=np.float64).T


def fit_lda(vectors: Any, labels: Sequence[str], *,
            random_state: int = DEFAULT_SEED) -> LinearDiscriminantAnalysis:
    matrix = normalize_matrix(vectors)
    require(len(matrix) == len(labels), "LDA vectors/labels length mismatch")
    require(len(set(labels)) >= 2, "LDA needs at least two speaker classes")
    model = LinearDiscriminantAnalysis(
        n_components=2, solver="lsqr", shrinkage="auto"
    )
    model.fit(matrix, list(labels))
    model.projection_axes_ = _lda_projection_axes(model)
    return model


def save_lda_model(
    path: Path,
    model: LinearDiscriminantAnalysis,
    *,
    records: Sequence[Dict[str, Any]],
    embedding_model: str,
    random_state: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    np.savez_compressed(
        path.with_suffix(".npz"),
        projection_axes_=np.asarray(model.projection_axes_, dtype=np.float64),
        coef_=np.asarray(model.coef_, dtype=np.float64),
        intercept_=np.asarray(model.intercept_, dtype=np.float64),
        classes_=np.asarray(model.classes_),
        means_=np.asarray(model.means_, dtype=np.float64),
    )
    metadata = {
        "embedding_model": str(embedding_model),
        "fit_source": LDA_FIT_SOURCE,
        "fit_text_sha256": fit_text_sha256(
            [record["text"] for record in records]
        ),
        "n_fit_samples": len(records),
        "random_state": int(random_state),
        "classes": [str(value) for value in model.classes_],
        "solver": "lsqr",
        "shrinkage": "auto",
        "projection": (
            "SVD of class-centered coef_ (2 components); lsqr has no "
            "sklearn transform"
        ),
    }
    path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def load_lda_model(path: Path) -> Tuple[Any, Dict[str, Any]]:
    path = Path(path)
    require(path.is_file(), f"LDA model not found: {path}")
    model = joblib.load(path)
    if getattr(model, "projection_axes_", None) is None:
        npz_path = path.with_suffix(".npz")
        if npz_path.is_file():
            with np.load(npz_path, allow_pickle=False) as payload:
                if "projection_axes_" in payload.files:
                    model.projection_axes_ = np.asarray(
                        payload["projection_axes_"], dtype=np.float64
                    )
        if getattr(model, "projection_axes_", None) is None:
            model.projection_axes_ = _lda_projection_axes(model)
    metadata_path = path.with_suffix(".json")
    metadata = read_json(metadata_path) if metadata_path.is_file() else {}
    return model, metadata


def ensure_lda_model(
    path: Path,
    vectors: Any,
    labels: Sequence[str],
    records: Sequence[Dict[str, Any]],
    *,
    embedding_model: str,
    random_state: int = DEFAULT_SEED,
    refit: bool = False,
) -> Tuple[Any, Dict[str, Any], str]:
    path = Path(path)
    expected_hash = fit_text_sha256([record["text"] for record in records])
    if path.is_file() and not refit:
        model, metadata = load_lda_model(path)
        if metadata.get("fit_source") == LDA_FIT_SOURCE:
            require(metadata.get("fit_text_sha256") == expected_hash,
                    "existing LDA was fitted on different turns; pass "
                    "--refit-pca to rebuild")
            require(metadata.get("embedding_model") == embedding_model,
                    "existing LDA uses a different embedding model")
            if not path.with_suffix(".npz").is_file():
                metadata = save_lda_model(
                    path, model, records=records,
                    embedding_model=embedding_model,
                    random_state=random_state,
                )
            return model, metadata, "loaded"
    model = fit_lda(vectors, labels, random_state=random_state)
    metadata = save_lda_model(
        path, model, records=records,
        embedding_model=embedding_model, random_state=random_state,
    )
    return model, metadata, "fitted"


_GREEK_STOPWORDS = frozenset("""
και να το η ο οι τα των την της του σε με για που πως ως από αλλά ή αν όταν
είναι ήταν θα δεν μην σας μας μου σου τι ποιος ποια πόσο πώς γιατί επειδή
λοιπόν τώρα σήμερα κύριε πρόεδρε συνάδελφοι ευχαριστώ παρακαλώ μάλιστα
δηλαδή όμως επίσης μόνο πολύ πιο αυτό αυτά εκείνο εδώ εκεί πριν μετά μέχρι
κατά μεταξύ χωρίς υπό πάνω κάτω μέσα έξω
""".split())


def _pole_terms(
    texts: Sequence[str],
    projections: np.ndarray,
    *,
    pole_size: int = 8,
    top_n: int = 3,
) -> Dict[str, List[str]]:
    require(len(texts) == len(projections), "pole texts/projections mismatch")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[Α-Ωα-ωΆ-Ώά-ώA-Za-z]{3,}\b",
        stop_words=list(_GREEK_STOPWORDS),
        min_df=1,
        max_features=800,
    )
    matrix = vectorizer.fit_transform(texts)
    names = vectorizer.get_feature_names_out()
    order = np.argsort(np.asarray(projections))
    low = order[:min(pole_size, len(order))]
    high = order[-min(pole_size, len(order)):]
    low_scores = np.asarray(matrix[low].mean(axis=0)).ravel()
    high_scores = np.asarray(matrix[high].mean(axis=0)).ravel()
    high_distinct = high_scores - low_scores
    low_distinct = low_scores - high_scores
    high_terms = [
        names[index] for index in np.argsort(high_distinct)[::-1]
        if high_distinct[index] > 0
    ][:top_n]
    low_terms = [
        names[index] for index in np.argsort(low_distinct)[::-1]
        if low_distinct[index] > 0
    ][:top_n]
    return {"negative": low_terms, "positive": high_terms}


# ── PCA fit / freeze / project ──────────────────────────────────────────────


class FrozenPCA:
    """Minimal transform-only PCA loaded from ``pca_model.npz``."""

    def __init__(self, mean_: np.ndarray, components_: np.ndarray,
                 explained_variance_ratio_: np.ndarray) -> None:
        self.mean_ = np.asarray(mean_, dtype=np.float64)
        self.components_ = np.asarray(components_, dtype=np.float64)
        self.explained_variance_ratio_ = np.asarray(
            explained_variance_ratio_, dtype=np.float64
        )

    def transform(self, vectors: Any) -> np.ndarray:
        matrix = np.asarray(vectors, dtype=np.float64)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return (matrix - self.mean_) @ self.components_.T


def fit_pca(vectors: Any, *, random_state: int = DEFAULT_SEED) -> PCA:
    """Fit a two-component PCA on human vectors (never on generated text)."""
    matrix = normalize_matrix(vectors)
    require(matrix.shape[0] >= 3, "PCA needs at least three human texts")
    model = PCA(n_components=2, random_state=random_state)
    model.fit(matrix)
    return model


def project_pca(model: Any, vectors: Any) -> np.ndarray:
    """Project vectors with an already fitted model; never calls fit."""
    matrix = normalize_matrix(vectors)
    require(hasattr(model, "transform"), "PCA model has no transform()")
    return np.asarray(model.transform(matrix), dtype=np.float64)


def save_pca_model(
    path: Path,
    model: Any,
    *,
    fit_texts: Sequence[str],
    embedding_model: str,
    random_state: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "embedding_model": str(embedding_model),
        "fit_source": FIT_SOURCE,
        "fit_text_count": len(set(fit_texts)),
        "fit_text_sha256": fit_text_sha256(fit_texts),
        "random_state": int(random_state),
        "n_fit_samples": len(set(fit_texts)),
        "n_samples": int(getattr(model, "n_samples_", 0)
                         or len(set(fit_texts))),
        "explained_variance_ratio": [
            float(value) for value in np.asarray(
                model.explained_variance_ratio_, dtype=np.float64
            )
        ],
    }
    np.savez_compressed(
        path,
        mean_=np.asarray(model.mean_, dtype=np.float64),
        components_=np.asarray(model.components_, dtype=np.float64),
        explained_variance_ratio_=np.asarray(
            model.explained_variance_ratio_, dtype=np.float64
        ),
        singular_values_=np.asarray(
            getattr(model, "singular_values_", np.zeros(2)), dtype=np.float64
        ),
        fit_text_sha256=np.array(metadata["fit_text_sha256"]),
        fit_text_count=np.array(metadata["fit_text_count"]),
        fit_source=np.array(metadata["fit_source"]),
        n_fit_samples=np.array(metadata["n_fit_samples"]),
        embedding_model=np.array(metadata["embedding_model"]),
        random_state=np.array(metadata["random_state"]),
    )
    (path.with_suffix(".json")).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def load_pca_model(path: Path) -> Tuple[FrozenPCA, Dict[str, Any]]:
    path = Path(path)
    require(path.is_file(), f"PCA model not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        files = set(getattr(data, "files", []))
        model = FrozenPCA(
            data["mean_"], data["components_"],
            data["explained_variance_ratio_"],
        )
        metadata = {
            "embedding_model": str(data["embedding_model"]),
            "fit_source": (
                str(data["fit_source"]) if "fit_source" in files else ""
            ),
            "fit_text_count": int(data["fit_text_count"]),
            "fit_text_sha256": str(data["fit_text_sha256"]),
            "random_state": int(data["random_state"]),
            "n_fit_samples": (
                int(data["n_fit_samples"]) if "n_fit_samples" in files
                else int(data["fit_text_count"])
            ),
            "explained_variance_ratio": [
                float(value)
                for value in np.asarray(data["explained_variance_ratio_"])
            ],
        }
    return model, metadata


def ensure_pca_model(
    path: Path,
    fit_vectors: Any,
    fit_texts: Sequence[str],
    *,
    embedding_model: str,
    random_state: int = DEFAULT_SEED,
    refit: bool = False,
    fit_source: str = FIT_SOURCE,
) -> Tuple[Any, Dict[str, Any], str]:
    """Load the frozen basis, or fit and save it when it does not exist.

    A basis fitted on a different human text set is refused unless the
    ``fit_source`` definition changed (the P0 basis migrated from GT+questions
    to GT-only) or ``refit`` is explicitly requested.  That keeps P1..P4 on the
    same axes while allowing a documented basis-definition migration.
    """
    path = Path(path)
    expected_hash = fit_text_sha256(fit_texts)
    if path.is_file() and not refit:
        model, metadata = load_pca_model(path)
        if metadata.get("fit_source") != fit_source:
            reason = "refitted_fit_source"
        else:
            require(
                metadata.get("fit_text_sha256") == expected_hash,
                "existing PCA model was fitted on a different ground-truth "
                "text set; pass --refit-pca only when you intend a new basis",
            )
            require(
                metadata.get("embedding_model") == embedding_model,
                "existing PCA model uses a different embedding model",
            )
            require(
                model.components_.shape[1] == np.asarray(fit_vectors).shape[1],
                "existing PCA model has a different embedding dimension",
            )
            return model, metadata, "loaded"
    else:
        reason = "fitted"
    model = fit_pca(fit_vectors, random_state=random_state)
    metadata = save_pca_model(
        path, model, fit_texts=fit_texts,
        embedding_model=embedding_model, random_state=random_state,
    )
    metadata["fit_source"] = fit_source
    return model, metadata, reason


# ── Projection data ─────────────────────────────────────────────────────────


def _prediction_path(
    run_dir: Path,
    split: str,
    *,
    seed: Optional[int] = None,
    primary_seed: Optional[int] = None,
) -> Path:
    if (seed is None or primary_seed is None
            or int(seed) == int(primary_seed)):
        return Path(run_dir) / f"predictions_{split}.jsonl"
    return Path(run_dir) / f"predictions_{split}_seed{int(seed)}.jsonl"


def load_predictions(
    run_dir: Path,
    split: str,
    *,
    seed: Optional[int] = None,
    primary_seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    path = _prediction_path(
        run_dir, split, seed=seed, primary_seed=primary_seed
    )
    rows = read_jsonl(path)
    require(rows, f"prediction file is empty: {path}")
    return rows


def validate_predictions(
    turns_by_split: Dict[str, Sequence[Dict[str, Any]]],
    predictions_by_split: Dict[str, Sequence[Dict[str, Any]]],
) -> None:
    for split in ("train", "test"):
        turns = list(turns_by_split.get(split, []))
        predictions = list(predictions_by_split.get(split, []))
        turn_map = {turn["turn_id"]: turn for turn in turns}
        require(len(turn_map) == len(turns), f"{split} turn_ids are not unique")
        prediction_map = {
            row["turn_id"]: row for row in predictions
        }
        require(len(prediction_map) == len(predictions),
                f"{split} prediction turn_ids are not unique")
        require(set(prediction_map) == set(turn_map),
                f"{split} predictions do not cover exactly the split turns")
        for turn_id, turn in turn_map.items():
            prediction = prediction_map[turn_id]
            require(prediction.get("split") == split,
                    f"{turn_id}: prediction split mismatch")
            require(prediction.get("prompt_el") == turn.get("prompt_el"),
                    f"{turn_id}: prediction prompt differs from the split")
            require(prediction.get("ground_truth_el")
                    == turn.get("ground_truth_el"),
                    f"{turn_id}: prediction ground truth differs from the split")
            require(isinstance(prediction.get("generated_el"), str)
                    and prediction["generated_el"].strip(),
                    f"{turn_id}: generated_el is empty")


def projection_texts(
    turns_by_split: Dict[str, Sequence[Dict[str, Any]]],
    predictions_by_split: Dict[str, Sequence[Dict[str, Any]]],
) -> List[str]:
    validate_predictions(turns_by_split, predictions_by_split)
    texts: List[str] = []
    for split in ("train", "test"):
        for turn in turns_by_split.get(split, []):
            texts.append(str(turn["ground_truth_el"]).strip())
            if turn.get("stratum") == "qa":
                texts.append(str(turn["prompt_el"]).strip())
        for prediction in predictions_by_split.get(split, []):
            texts.append(str(prediction["generated_el"]).strip())
    return sorted(set(texts))


def _points(records: Sequence[Dict[str, Any]],
            coordinates: np.ndarray) -> List[Dict[str, Any]]:
    points: List[Dict[str, Any]] = []
    for record, (x, y) in zip(records, coordinates):
        points.append({
            **{key: value for key, value in record.items() if key != "text"},
            "x": float(x),
            "y": float(y),
        })
    return points


def _centroids(points: Sequence[Dict[str, Any]],
               order: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    centroids: Dict[str, Tuple[float, float]] = {}
    for speaker in order:
        own = [point for point in points
               if point["speaker_el"] == speaker]
        if not own:
            continue
        coordinates = np.asarray(
            [[point["x"], point["y"]] for point in own], dtype=np.float64
        )
        mean = coordinates.mean(axis=0)
        centroids[speaker] = (float(mean[0]), float(mean[1]))
    return centroids


def _question_centroid(points: Sequence[Dict[str, Any]]
                       ) -> Optional[Tuple[float, float]]:
    if not points:
        return None
    coordinates = np.asarray(
        [[point["x"], point["y"]] for point in points], dtype=np.float64
    )
    mean = coordinates.mean(axis=0)
    return float(mean[0]), float(mean[1])


def build_projection_data(
    turns_by_split: Dict[str, Sequence[Dict[str, Any]]],
    predictions_by_split: Dict[str, Sequence[Dict[str, Any]]],
    embedding_lookup: Dict[str, np.ndarray],
    model: Any,
    order: Sequence[str],
) -> Dict[str, Any]:
    validate_predictions(turns_by_split, predictions_by_split)
    ground_truth: List[Dict[str, Any]] = []
    questions: List[Dict[str, Any]] = []
    generated: List[Dict[str, Any]] = []
    for split in ("train", "test"):
        for turn in turns_by_split.get(split, []):
            ground_truth.append({
                "split": split,
                "turn_id": turn["turn_id"],
                "speaker_el": turn["speaker_el"],
                "round": int(turn["round"]),
                "turn_type": turn["turn_type"],
                "stratum": turn["stratum"],
                "text": str(turn["ground_truth_el"]).strip(),
            })
            if turn.get("stratum") == "qa":
                questions.append({
                    "split": split,
                    "turn_id": turn["turn_id"],
                    "speaker_el": turn["speaker_el"],
                    "round": int(turn["round"]),
                    "turn_type": turn["turn_type"],
                    "text": str(turn["prompt_el"]).strip(),
                })
        for prediction in predictions_by_split.get(split, []):
            generated.append({
                "split": split,
                "turn_id": prediction["turn_id"],
                "speaker_el": prediction["speaker_el"],
                "round": int(prediction["round"]),
                "turn_type": prediction["turn_type"],
                "stratum": "closing" if prediction["turn_type"] == "closing"
                else "qa",
                "text": str(prediction["generated_el"]).strip(),
            })

    def project(records: Sequence[Dict[str, Any]]) -> np.ndarray:
        vectors = np.stack([embedding_lookup[record["text"]]
                            for record in records])
        return project_pca(model, vectors)

    gt_points = _points(ground_truth, project(ground_truth))
    question_points = _points(questions, project(questions))
    gen_points = _points(generated, project(generated))

    by_split: Dict[str, Any] = {}
    for split in ("train", "test"):
        split_gt = [point for point in gt_points if point["split"] == split]
        split_q = [point for point in question_points
                   if point["split"] == split]
        split_gen = [point for point in gen_points if point["split"] == split]
        by_split[split] = {
            "points": {
                "ground_truth": split_gt,
                "questions": split_q,
                "generated": split_gen,
            },
            "centroids": {
                "ground_truth": _centroids(split_gt, order),
                "generated": _centroids(split_gen, order),
                "question": _question_centroid(split_q),
            },
        }

    return {
        "explained_variance_ratio": [
            float(value) for value in np.asarray(
                model.explained_variance_ratio_, dtype=np.float64
            )
        ],
        "points": {
            "ground_truth": gt_points,
            "questions": question_points,
            "generated": gen_points,
        },
        "centroids": {
            "ground_truth": _centroids(gt_points, order),
            "generated": _centroids(gen_points, order),
            "question": _question_centroid(question_points),
        },
        "by_split": by_split,
    }


def projection_cache_key(
    run_dir: Path,
    splits_dir: Path,
    pca_path: Path,
    seeds: Sequence[int],
    primary_seed: int,
) -> str:
    digest = hashlib.sha256()
    model_dir = Path(pca_path).parent
    residual_path = model_dir / RESIDUAL_MODEL_FILENAME
    lda_path = model_dir / LDA_MODEL_FILENAME
    parts = [
        ("schema", CACHE_SCHEMA_VERSION),
        ("pca", sha256_file(Path(pca_path))),
        ("residual", (
            sha256_file(residual_path) if residual_path.is_file()
            else "missing"
        )),
        ("lda", (
            sha256_file(lda_path) if lda_path.is_file() else "missing"
        )),
        ("split_manifest", sha256_file(Path(splits_dir) / "split_manifest.json")),
        ("train", sha256_file(Path(splits_dir) / "ert_debate_train.json")),
        ("test", sha256_file(Path(splits_dir) / "ert_debate_test.json")),
        ("primary_seed", str(primary_seed)),
        ("seeds", ",".join(str(seed) for seed in seeds)),
    ]
    for seed in seeds:
        for split in ("train", "test"):
            path = _prediction_path(
                run_dir, split, seed=seed, primary_seed=primary_seed
            )
            require(path.is_file(), f"prediction checkpoint missing: {path}")
            parts.append((f"{split}:{seed}", sha256_file(path)))
    for label, value in parts:
        digest.update(label.encode("utf-8"))
        digest.update(b"=")
        digest.update(value.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def load_projection_cache(
    run_dir: Path,
    cache_key: str,
) -> Optional[Dict[str, Any]]:
    path = Path(run_dir) / "projection_cache.json"
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except PipelineError:
        return None
    if payload.get("cache_key") != cache_key:
        return None
    projection = payload.get("projection")
    return projection if isinstance(projection, dict) else None


def save_projection_cache(
    run_dir: Path,
    cache_key: str,
    projection: Dict[str, Any],
    *,
    pca_basis_sha256: str,
    seeds: Sequence[int],
    primary_seed: int,
) -> None:
    write_json(Path(run_dir) / "projection_cache.json", {
        "cache_key": cache_key,
        "pca_basis_sha256": pca_basis_sha256,
        "seeds": [int(seed) for seed in seeds],
        "primary_seed": int(primary_seed),
        "projection": projection,
    })

def _projected_points(
    records: Sequence[Dict[str, Any]],
    coordinates: np.ndarray,
) -> List[Dict[str, Any]]:
    points: List[Dict[str, Any]] = []
    for record, (x, y) in zip(records, coordinates):
        points.append({
            "split": record["split"],
            "turn_id": record["turn_id"],
            "speaker_el": record["speaker_el"],
            "round": record.get("round"),
            "turn_type": record.get("turn_type"),
            "stratum": record.get("stratum"),
            "x": float(x),
            "y": float(y),
        })
    return points


def _centroids_from_points(
    points: Sequence[Dict[str, Any]], order: Sequence[str]
) -> Dict[str, Tuple[float, float]]:
    result: Dict[str, Tuple[float, float]] = {}
    for speaker in order:
        own = [point for point in points if point["speaker_el"] == speaker]
        if own:
            result[speaker] = (
                float(np.mean([point["x"] for point in own])),
                float(np.mean([point["y"] for point in own])),
            )
    return result


def build_residual_lda_data(
    *,
    records: Sequence[Dict[str, Any]],
    predictions_by_split: Dict[str, Sequence[Dict[str, Any]]],
    lookup: Dict[str, np.ndarray],
    residual_model: Any,
    lda_model: Any,
    order: Sequence[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    truth = normalize_matrix([lookup[record["text"]] for record in records])
    question = normalize_matrix([
        lookup[record["question"]] for record in records
    ])
    residual_truth = normalize_matrix(truth - question)
    residual_gt_coords = project_pca(residual_model, residual_truth)
    lda_gt_coords = project_lda(lda_model, truth)

    gt_records = list(records)
    gen_records: List[Dict[str, Any]] = []
    residual_gen_vectors: List[np.ndarray] = []
    lda_gen_vectors: List[np.ndarray] = []
    for split, predictions in predictions_by_split.items():
        for prediction in predictions:
            turn = next(
                record for record in records
                if record["turn_id"] == prediction["turn_id"]
            )
            generated = lookup[str(prediction["generated_el"]).strip()]
            question_vector = lookup[turn["question"]]
            residual_gen_vectors.append(
                normalize_matrix([generated - question_vector])[0]
            )
            lda_gen_vectors.append(generated)
            gen_records.append({
                "split": split,
                "turn_id": prediction["turn_id"],
                "speaker_el": prediction["speaker_el"],
                "round": prediction.get("round"),
                "turn_type": prediction.get("turn_type"),
                "stratum": prediction.get("stratum"),
                "x": 0.0,
                "y": 0.0,
            })
    residual_gen_coords = project_pca(
        residual_model, np.stack(residual_gen_vectors)
    ) if residual_gen_vectors else np.zeros((0, 2))
    lda_gen_coords = (
        project_lda(lda_model, np.stack(lda_gen_vectors))
        if lda_gen_vectors else np.zeros((0, 2))
    )
    for record, (x, y) in zip(gen_records, residual_gen_coords):
        record["x"], record["y"] = float(x), float(y)
    residual_points = _projected_points(gt_records, residual_gt_coords)
    residual_points.extend(gen_records)
    lda_points = _projected_points(gt_records, lda_gt_coords)
    for record, (x, y) in zip(gen_records, lda_gen_coords):
        lda_points.append({
            **{key: record[key] for key in (
                "split", "turn_id", "speaker_el", "round", "turn_type",
                "stratum",
            )},
            "x": float(x), "y": float(y),
        })
    residual_gt_points = residual_points[:len(gt_records)]
    residual_gen_points = residual_points[len(gt_records):]
    residual_data = {
        "points": {
            "ground_truth": residual_gt_points,
            "generated": residual_gen_points,
        },
        "centroids": {
            "ground_truth": _centroids_from_points(
                residual_gt_points, order
            ),
            "generated": _centroids_from_points(
                residual_gen_points, order
            ),
        },
        "explained_variance_ratio": [
            float(value) for value in np.asarray(
                residual_model.explained_variance_ratio_, dtype=np.float64
            )
        ],
    }
    lda_data = {
        "points": {
            "ground_truth": lda_points[:len(gt_records)],
            "generated": lda_points[len(gt_records):],
        },
        "centroids": {
            "ground_truth": _centroids_from_points(
                lda_points[:len(gt_records)], order
            ),
            "generated": _centroids_from_points(
                lda_points[len(gt_records):], order
            ),
        },
        "classes": [str(value) for value in lda_model.classes_],
    }
    return residual_data, lda_data


def build_axis_terms(
    *,
    records: Sequence[Dict[str, Any]],
    lookup: Dict[str, np.ndarray],
    pca_model: Any,
    residual_model: Any,
    lda_model: Any,
) -> Dict[str, Any]:
    """Top Greek TF-IDF terms at both poles of every projected axis."""
    texts = [record["text"] for record in records]
    truth = normalize_matrix([lookup[text] for text in texts])
    question = normalize_matrix([
        lookup[record["question"]] for record in records
    ])
    residual = normalize_matrix(truth - question)
    standard_coordinates = truth @ np.asarray(
        pca_model.components_, dtype=np.float64
    ).T
    residual_coordinates = residual @ np.asarray(
        residual_model.components_, dtype=np.float64
    ).T
    lda_coordinates = project_lda(lda_model, truth)
    lda_coordinates = lda_coordinates - lda_coordinates.mean(axis=0)
    return {
        "pca": {
            "x": _pole_terms(texts, standard_coordinates[:, 0]),
            "y": _pole_terms(texts, standard_coordinates[:, 1]),
        },
        "residual_pca": {
            "x": _pole_terms(texts, residual_coordinates[:, 0]),
            "y": _pole_terms(texts, residual_coordinates[:, 1]),
        },
        "lda": {
            "x": _pole_terms(texts, lda_coordinates[:, 0]),
            "y": _pole_terms(texts, lda_coordinates[:, 1]),
        },
    }


def prepare_projection(
    *,
    run_dir: Path,
    splits_dir: Path,
    pca_path: Path,
    embedding_model: str,
    seeds: Sequence[int],
    primary_seed: int,
    embed_fn: Optional[Any] = None,
    refit_pca: bool = False,
) -> Tuple[Dict[str, Any], Any, Dict[str, Any], str, str]:
    """Load or build the projection cache; returns data, PCA, metadata, status, hash."""
    run_dir = Path(run_dir)
    splits_dir = Path(splits_dir)
    pca_path = Path(pca_path)
    turns_by_split = load_all_splits(splits_dir)
    fit_texts = collect_pca_fit_texts(turns_by_split)
    predictions_by_split = {
        split: load_predictions(
            run_dir, split, seed=primary_seed, primary_seed=primary_seed
        )
        for split in ("train", "test")
    }
    validate_predictions(turns_by_split, predictions_by_split)
    seed_predictions: Dict[int, Dict[str, Sequence[Dict[str, Any]]]] = {}
    for seed in seeds:
        seed_predictions[seed] = {
            split: load_predictions(
                run_dir, split, seed=seed, primary_seed=primary_seed
            )
            for split in ("train", "test")
        }
        validate_predictions(turns_by_split, seed_predictions[seed])

    model = None
    metadata: Dict[str, Any] = {}
    status = "loaded"
    pca_ready = False
    if pca_path.is_file() and not refit_pca:
        model, metadata = load_pca_model(pca_path)
        pca_ready = (
            metadata.get("fit_source") == FIT_SOURCE
            and metadata.get("fit_text_sha256") == fit_text_sha256(fit_texts)
            and metadata.get("embedding_model") == embedding_model
        )
        if not pca_ready and metadata.get("fit_source") == FIT_SOURCE:
            # A real basis change must be explicit; a fit_source migration
            # is allowed to refit automatically.
            require(
                metadata.get("fit_text_sha256") == fit_text_sha256(fit_texts),
                "existing PCA model was fitted on a different ground-truth "
                "text set; pass --refit-pca only when you intend a new basis",
            )
    if not pca_ready:
        if embed_fn is None:
            embed_fn = make_default_embedder(embedding_model)
        fit_vectors = normalize_matrix(embed_fn(fit_texts))
        model, metadata, status = ensure_pca_model(
            pca_path, fit_vectors, fit_texts,
            embedding_model=embedding_model,
            random_state=DEFAULT_SEED,
            refit=refit_pca,
        )
        pca_ready = True

    pca_hash = sha256_file(pca_path)
    model_dir = pca_path.parent
    residual_path = model_dir / RESIDUAL_MODEL_FILENAME
    lda_path = model_dir / LDA_MODEL_FILENAME

    # The cache key names the frozen bases, so a cache can only be reused once
    # the residual/LDA models actually exist.  If either is missing we skip
    # the lookup, fit the missing bases, and only then compute the final key.
    cache_key: Optional[str] = None
    if residual_path.is_file() and lda_path.is_file():
        cache_key = projection_cache_key(
            run_dir, splits_dir, pca_path, seeds, primary_seed
        )
        cached = load_projection_cache(run_dir, cache_key)
        if cached is not None:
            return cached, model, metadata, status, pca_hash

    if embed_fn is None:
        embed_fn = make_default_embedder(embedding_model)
    records = ground_truth_records(turns_by_split)
    require(len(records) == 41,
            f"frozen residual/LDA fit expects 41 ground-truth turns, "
            f"got {len(records)}")
    texts = projection_texts(turns_by_split, predictions_by_split)
    all_texts = set(texts)
    # Residual/LDA fit turns need every GT passage and every prompt, including
    # moderator hand-offs that the standard projection does not draw.
    for record in records:
        all_texts.add(record["text"])
        all_texts.add(record["question"])
    for seed in seeds:
        for split in ("train", "test"):
            for prediction in seed_predictions[seed][split]:
                all_texts.add(str(prediction["generated_el"]).strip())
    ordered_texts = sorted(all_texts)
    vectors = normalize_matrix(embed_fn(ordered_texts))
    lookup = {
        text: vector for text, vector in zip(ordered_texts, vectors)
    }
    truth_vectors = normalize_matrix([
        lookup[record["text"]] for record in records
    ])
    question_vectors = normalize_matrix([
        lookup[record["question"]] for record in records
    ])
    residual_vectors = normalize_matrix(truth_vectors - question_vectors)
    residual_model, residual_metadata, residual_scree, residual_status = (
        ensure_residual_model(
            residual_path, residual_vectors, records,
            embedding_model=embedding_model,
            random_state=DEFAULT_SEED,
            refit=refit_pca,
        )
    )
    lda_model, lda_metadata, lda_status = ensure_lda_model(
        lda_path, truth_vectors, [record["speaker_el"] for record in records],
        records,
        embedding_model=embedding_model,
        random_state=DEFAULT_SEED,
        refit=refit_pca,
    )
    manifest = read_json(Path(splits_dir) / "split_manifest.json")
    order = speaker_order(manifest)
    data = build_projection_data(
        turns_by_split, predictions_by_split, lookup, model, order,
    )
    residual_data, lda_data = build_residual_lda_data(
        records=records,
        predictions_by_split=predictions_by_split,
        lookup=lookup,
        residual_model=residual_model,
        lda_model=lda_model,
        order=order,
    )
    data["residual_pca"] = residual_data
    data["lda"] = lda_data
    data["scree"] = {
        "standard": [
            float(value) for value in _fit_scree(truth_vectors)
        ],
        "residual": [
            float(value) for value in np.asarray(residual_scree)
        ],
    }
    data["axis_terms"] = build_axis_terms(
        records=records, lookup=lookup, pca_model=model,
        residual_model=residual_model, lda_model=lda_model,
    )
    data["fit_provenance"] = {
        "residual": residual_metadata,
        "residual_status": residual_status,
        "lda": lda_metadata,
        "lda_status": lda_status,
    }
    data["seed_centroids"] = build_seed_centroids(
        seed_predictions, lookup, model, order,
    )
    cache_key = projection_cache_key(
        run_dir, splits_dir, pca_path, seeds, primary_seed
    )
    save_projection_cache(
        run_dir, cache_key, data,
        pca_basis_sha256=pca_hash,
        seeds=seeds,
        primary_seed=primary_seed,
    )
    return data, model, metadata, status, pca_hash


def load_condition_projection(
    *,
    condition_dir: Path,
    splits_dir: Path,
    pca_path: Path,
    seeds: Sequence[int],
    primary_seed: int,
) -> Dict[str, Any]:
    """Load a condition's cached projection (comparison requires the cache)."""
    condition_dir = Path(condition_dir)
    pca_path = Path(pca_path)
    require(pca_path.is_file(), f"PCA model missing for {condition_dir}")
    key = projection_cache_key(
        condition_dir, Path(splits_dir), pca_path, seeds, primary_seed
    )
    cached = load_projection_cache(condition_dir, key)
    require(cached is not None,
            f"projection cache missing/stale for {condition_dir}; run "
            "visualization for that condition first")
    return cached

def build_seed_centroids(
    seed_predictions: Dict[int, Dict[str, Sequence[Dict[str, Any]]]],
    embedding_lookup: Dict[str, np.ndarray],
    model: Any,
    order: Sequence[str],
) -> Dict[str, Any]:
    """Per-seed generated speaker centroids in the frozen PCA space."""
    output: Dict[str, Any] = {
        "all": {speaker: [] for speaker in order},
        "by_split": {
            split: {speaker: [] for speaker in order}
            for split in ("train", "test")
        },
    }
    for seed in sorted(seed_predictions):
        combined: Dict[str, List[np.ndarray]] = {speaker: []
                                                 for speaker in order}
        for split, predictions in seed_predictions[seed].items():
            per_split: Dict[str, List[np.ndarray]] = {
                speaker: [] for speaker in order
            }
            for prediction in predictions:
                speaker = prediction["speaker_el"]
                vector = embedding_lookup[
                    str(prediction["generated_el"]).strip()
                ]
                combined[speaker].append(vector)
                per_split[speaker].append(vector)
            for speaker in order:
                if per_split[speaker]:
                    point = project_pca(
                        model, np.stack(per_split[speaker])
                    ).mean(axis=0)
                    output["by_split"][split][speaker].append(
                        (float(point[0]), float(point[1]))
                    )
        for speaker in order:
            if combined[speaker]:
                point = project_pca(
                    model, np.stack(combined[speaker])
                ).mean(axis=0)
                output["all"][speaker].append(
                    (float(point[0]), float(point[1]))
                )
    return output


# ── Comparison metrics ──────────────────────────────────────────────────────


def stylometry_fidelity(split_metrics: Dict[str, Any]) -> float:
    """``1 - mean(MAE / |human mean|)`` across the three style features."""
    penalties: List[float] = []
    for feature in STYLOMETRY_KEYS:
        row = split_metrics["stylometry"][feature]
        denominator = max(abs(float(row["ground_truth_mean"])), 1e-6)
        penalties.append(float(row["mae"]) / denominator)
    return max(0.0, 1.0 - float(np.mean(penalties)))


def _comparison_metric_value(split_metrics: Dict[str, Any],
                             key: str) -> Optional[float]:
    if key == "stylometry_fidelity":
        return stylometry_fidelity(split_metrics)
    if key == "speaker_centroid_separation":
        return split_metrics["centroid_separation"].get("speaker_centroids")
    if key == "question_centroid_distance":
        return split_metrics["centroid_separation"].get(
            "question_centroid_distance",
            split_metrics["centroid_separation"].get("question_centroids"),
        )
    if key == "length_ratio":
        return split_metrics["metrics"]["length_ratio"]["mean"]
    return split_metrics["metrics"].get(key, {}).get("mean")


def _delta_row(before: Optional[float],
               after: Optional[float]) -> Dict[str, Any]:
    if before is None or after is None:
        return {"before": before, "after": after, "delta": None}
    return {
        "before": float(before),
        "after": float(after),
        "delta": float(after) - float(before),
    }


def compute_comparison_deltas(
    base_metrics: Dict[str, Any],
    target_metrics: Dict[str, Any],
    *,
    base_condition: str,
    target_condition: str,
    trajectory: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Exact ``after - before`` deltas for the presentation dashboards."""
    output: Dict[str, Any] = {
        "base_condition": base_condition,
        "target_condition": target_condition,
        "pca_basis_sha256": target_metrics.get(
            "reproducibility", {}
        ).get("pca_basis_sha256"),
        "split_hashes": {
            "split_manifest_sha256": target_metrics.get(
                "reproducibility", {}
            ).get("split_manifest_sha256"),
            "train_sha256": target_metrics.get("reproducibility", {}).get(
                "train_sha256"
            ),
            "test_sha256": target_metrics.get("reproducibility", {}).get(
                "test_sha256"
            ),
        },
        "trajectory": list(trajectory or [base_condition, target_condition]),
        "splits": {},
    }
    for split in ("train", "test"):
        before = base_metrics.get("splits", {}).get(split)
        after = target_metrics.get("splits", {}).get(split)
        require(before is not None and after is not None,
                f"comparison is missing the {split} split")
        metrics: Dict[str, Any] = {}
        for key in COMPARISON_METRICS:
            metrics[key] = _delta_row(
                _comparison_metric_value(before, key),
                _comparison_metric_value(after, key),
            )
        per_speaker: Dict[str, Any] = {}
        speakers = list(dict.fromkeys(
            list(before.get("per_speaker", {})) +
            list(after.get("per_speaker", {}))
        ))
        for speaker in speakers:
            before_speaker = before.get("per_speaker", {}).get(speaker, {})
            after_speaker = after.get("per_speaker", {}).get(speaker, {})
            per_speaker[speaker] = {}
            for key in PER_LEADER_COMPARISON_METRICS:
                per_speaker[speaker][key] = _delta_row(
                    before_speaker.get(key, {}).get("mean"),
                    after_speaker.get(key, {}).get("mean"),
                )
        output["splits"][split] = {
            "metrics": metrics,
            "per_speaker": per_speaker,
        }
    return output


def validate_comparison_compatibility(
    base_metrics: Dict[str, Any],
    target_metrics: Dict[str, Any],
) -> None:
    """Refuse a comparison unless both runs share the frozen basis and splits."""
    base_repro = base_metrics.get("reproducibility", {})
    target_repro = target_metrics.get("reproducibility", {})
    for key in (
        "pca_basis_sha256", "split_manifest_sha256", "train_sha256",
        "test_sha256", "embedding_model",
    ):
        before = base_repro.get(key)
        after = target_repro.get(key)
        require(before is not None and after is not None and before == after,
                f"comparison incompatible: {key} differs or is missing "
                f"(base={before!r}, target={after!r})")


def resolve_condition_dir(name: str, target_run_dir: Path) -> Path:
    candidate = Path(name).expanduser()
    if candidate.is_dir():
        return candidate
    sibling = Path(target_run_dir).parent / name
    if sibling.is_dir():
        return sibling
    fallback = PROJECT_DIR / "runs" / name
    if fallback.is_dir():
        return fallback
    raise PipelineError(f"comparison condition directory not found: {name}")


def load_condition_metrics(condition_dir: Path) -> Dict[str, Any]:
    return read_json(Path(condition_dir) / "eval_metrics.json")


# ── Plots ───────────────────────────────────────────────────────────────────


def _presentation_style():
    plt, _ = _matplotlib()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.titlesize": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": PRESENTATION_DPI,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    return plt


def speaker_palette(order: Sequence[str]) -> Dict[str, str]:
    return {
        speaker: SPEAKER_COLORS.get(speaker, "#555555")
        for speaker in order
    }


def provenance_banner(
    run_manifest: Dict[str, Any],
    pca_metadata: Optional[Dict[str, Any]],
    pca_hash: Optional[str],
    split_label: str,
) -> str:
    model = run_manifest.get("generation", {}).get("model") or "model=unknown"
    variance = (pca_metadata or {}).get("explained_variance_ratio") or []
    pc1 = f"{float(variance[0]) * 100:.1f}%" if len(variance) > 0 else "—"
    pc2 = f"{float(variance[1]) * 100:.1f}%" if len(variance) > 1 else "—"
    sha = (pca_hash or "—")[:12]
    return (
        f"{model} · split={split_label} · PCA sha={sha} · "
        f"PC1 {pc1} · PC2 {pc2}"
    )


def add_banner(figure: Any, text: str) -> None:
    figure.text(
        0.5, 0.012, text, ha="center", va="bottom",
        fontsize=7.5, color="#555555",
    )


def _save_presentation(figure: Any, path: Path) -> None:
    """Save at exactly 16:9 / 200 dpi (3200 × 1800) without tight cropping."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=PRESENTATION_DPI, bbox_inches=None)


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def _matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    return plt, Line2D


def render_metric_overview(
    metrics: Dict[str, Any],
    out_path: Path,
    *,
    condition: str,
    run_manifest: Dict[str, Any],
    pca_metadata: Optional[Dict[str, Any]],
    pca_hash: Optional[str],
) -> Path:
    """Graph 1 — train/test metric profile + separation contraction bars."""
    plt = _presentation_style()
    order = ("sim_question", "sim_target", "cos_residual", "mech_f1",
             "delta_gain")
    labels = {
        "sim_question": "Sim_question",
        "sim_target": "Sim_target",
        "cos_residual": "Cos_residual",
        "mech_f1": "Mech_F1",
        "delta_gain": "Delta_gain",
    }
    figure, axes = plt.subplots(
        1, 2, figsize=PRESENTATION_FIGSIZE, gridspec_kw={"wspace": 0.28}
    )
    axis = axes[0]
    x = np.arange(len(order))
    width = 0.36
    train_values = [
        metrics["splits"]["train"]["metrics"][key]["mean"] for key in order
    ]
    test_values = [
        metrics["splits"]["test"]["metrics"][key]["mean"] for key in order
    ]
    bars_train = axis.bar(
        x - width / 2, train_values, width, label="Train",
        color="#C9D6E3", edgecolor="#6B7C8F", linewidth=0.5,
    )
    bars_test = axis.bar(
        x + width / 2, test_values, width, label="Test",
        color="#426B8A", edgecolor="#24445C", linewidth=0.5,
    )
    values = train_values + test_values
    low = min(values + [0.0]) - 0.08
    high = max(values + [1.0]) + 0.10
    axis.axhspan(low, 0.0, color="#FBE4E4", alpha=0.6, zorder=0)
    axis.text(
        -0.42, low + (abs(low) * 0.10), "Delta_gain < 0\nquestion echo",
        fontsize=7, color="#9B3B46", va="bottom", ha="left",
    )
    for bar in list(bars_train) + list(bars_test):
        height = float(bar.get_height())
        axis.text(
            bar.get_x() + bar.get_width() / 2, height,
            f"{height:+.2f}", ha="center",
            va="bottom" if height >= 0 else "top", fontsize=7,
        )
    axis.axhline(0.0, color="#333333", linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels([labels[key] for key in order], rotation=0)
    axis.set_ylim(low, high)
    axis.set_ylabel("Mean score")
    axis.set_title("Grouped metric profile — Train vs Test")
    axis.legend(loc="upper right", fontsize=8, frameon=False)
    axis.grid(axis="y", alpha=0.18, linewidth=0.6)

    axis = axes[1]
    groups = ("Train", "Test")
    series = (
        ("P0 speaker-centroid", "#426B8A"),
        ("Question-centroid", "#D55E00"),
        ("Human speaker-centroid", "#009E73"),
    )
    separation = {
        "train": metrics["splits"]["train"]["centroid_separation"],
        "test": metrics["splits"]["test"]["centroid_separation"],
    }
    separation_values = {
        "P0 speaker-centroid": [
            separation[split]["speaker_centroids"] for split in ("train", "test")
        ],
        "Question-centroid": [
            separation[split].get(
                "question_centroid_distance",
                separation[split].get("question_centroids"),
            ) for split in ("train", "test")
        ],
        "Human speaker-centroid": [
            separation[split]["human_speaker_centroids"]
            for split in ("train", "test")
        ],
    }
    x = np.arange(len(groups))
    width = 0.24
    for offset, (name, color) in zip((-width, 0.0, width), series):
        values = separation_values[name]
        bars = axis.bar(
            x + offset, values, width, label=name, color=color,
            edgecolor="white", linewidth=0.5,
        )
        for bar in bars:
            height = float(bar.get_height())
            axis.text(
                bar.get_x() + bar.get_width() / 2, height,
                f"{height:.3f}", ha="center", va="bottom", fontsize=7,
            )
    axis.set_xticks(x)
    axis.set_xticklabels(groups)
    axis.set_ylabel("Mean pairwise cosine distance")
    axis.set_title("Contraction & separation — question anchoring")
    axis.set_ylim(0, max(
        value for values in separation_values.values() for value in values
        if value is not None
    ) * 1.22 + 0.02)
    axis.legend(loc="upper left", fontsize=7.5, frameon=False)
    axis.grid(axis="y", alpha=0.18, linewidth=0.6)

    figure.suptitle(
        f"{condition} — metric overview", fontsize=16, fontweight="bold"
    )
    banner = provenance_banner(
        run_manifest, pca_metadata, pca_hash, "train+test"
    )
    add_banner(figure, banner)
    figure.tight_layout(rect=(0, 0.035, 1, 0.94))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _save_presentation(figure, out_path)
    plt.close(figure)
    return out_path


def _turn_type_label(turn_type: str) -> str:
    return {
        "primary": "Primary 90s",
        "followup": "Follow-up 45s",
        "closing": "Closing 180s",
    }.get(turn_type, turn_type)


def render_stylometry_comparison(
    metrics: Dict[str, Any],
    out_path: Path,
    *,
    condition: str,
    run_manifest: Dict[str, Any],
    pca_metadata: Optional[Dict[str, Any]],
    pca_hash: Optional[str],
    before_metrics: Optional[Dict[str, Any]] = None,
) -> Path:
    """Graph 4 — stylometric means and turn word-count calibration."""
    plt = _presentation_style()
    from matplotlib.patches import Patch

    figure, axes = plt.subplots(
        1, 3, figsize=PRESENTATION_FIGSIZE, gridspec_kw={"wspace": 0.30}
    )
    features = (
        ("mean_sentence_words", "Mean sentence length", "words / sentence"),
        ("first_person_rate", "First-person marking", "per 1,000 words"),
        ("question_rate_per_1k", "Question rate", "per 1,000 words"),
    )
    split_labels = ("Train", "Test")
    for axis, (feature, title, ylabel) in zip(axes[:2], features):
        x = np.arange(len(split_labels))
        width = 0.24
        human = [
            metrics["splits"][split]["stylometry"][feature]
            ["ground_truth_mean"]
            for split in ("train", "test")
        ]
        after = [
            metrics["splits"][split]["stylometry"][feature]["generated_mean"]
            for split in ("train", "test")
        ]
        bars_h = axis.bar(
            x - width, human, width, label="Human ground truth",
            color="#B0BEC5", edgecolor="white", linewidth=0.5,
        )
        bars_a = axis.bar(
            x, after, width, label=condition, color="#0072B2",
            edgecolor="white", linewidth=0.5,
        )
        bars_b = None
        if before_metrics is not None:
            before = [
                before_metrics["splits"][split]["stylometry"][feature]
                ["generated_mean"] for split in ("train", "test")
            ]
            bars_b = axis.bar(
                x + width, before, width, label="Before", color="#E69F00",
                edgecolor="white", linewidth=0.5,
            )
        for bars in (bars_h, bars_a, bars_b):
            if bars is None:
                continue
            for bar in bars:
                height = float(bar.get_height())
                axis.text(
                    bar.get_x() + bar.get_width() / 2, height,
                    f"{height:.1f}", ha="center", va="bottom", fontsize=7,
                )
        axis.set_xticks(x)
        axis.set_xticklabels(split_labels)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.legend(fontsize=7, frameon=False, loc="upper right")
        axis.grid(axis="y", alpha=0.18, linewidth=0.6)
        axis.set_ylim(0, max(human + after + ([0] if not before_metrics else [
            before_metrics["splits"][split]["stylometry"][feature]
            ["generated_mean"] for split in ("train", "test")
        ])) * 1.24 + 0.2)

    axis = axes[2]
    turn_types = ("primary", "followup", "closing")
    positions = np.arange(len(turn_types))
    turn_map = {
        turn_type: turn_type for turn_type in turn_types
    }
    human_values = []
    after_values = []
    before_values = []
    for turn_type in turn_types:
        human_values.append([
            row["ground_truth_word_count"]
            for split in ("train", "test")
            for row in metrics["splits"][split]["per_turn"]
            if row["turn_type"] == turn_type
        ])
        after_values.append([
            row["generated_word_count"]
            for split in ("train", "test")
            for row in metrics["splits"][split]["per_turn"]
            if row["turn_type"] == turn_type
        ])
        if before_metrics is not None:
            before_values.append([
                row["generated_word_count"]
                for split in ("train", "test")
                for row in before_metrics["splits"][split]["per_turn"]
                if row["turn_type"] == turn_type
            ])
    width = 0.22
    box_h = axis.boxplot(
        human_values, positions=positions - width, widths=width * 0.9,
        patch_artist=True, showfliers=False,
        medianprops={"color": "#333333", "linewidth": 1},
        boxprops={"facecolor": "#B0BEC5", "edgecolor": "#607D8B"},
        whiskerprops={"color": "#607D8B"}, capprops={"color": "#607D8B"},
    )
    box_a = axis.boxplot(
        after_values, positions=positions, widths=width * 0.9,
        patch_artist=True, showfliers=False,
        medianprops={"color": "#333333", "linewidth": 1},
        boxprops={"facecolor": "#0072B2", "edgecolor": "#005A8C"},
        whiskerprops={"color": "#005A8C"}, capprops={"color": "#005A8C"},
    )
    box_b = None
    if before_metrics is not None:
        box_b = axis.boxplot(
            before_values, positions=positions + width, widths=width * 0.9,
            patch_artist=True, showfliers=False,
            medianprops={"color": "#333333", "linewidth": 1},
            boxprops={"facecolor": "#E69F00", "edgecolor": "#B37400"},
            whiskerprops={"color": "#B37400"}, capprops={"color": "#B37400"},
        )
    axis.set_xticks(positions)
    axis.set_xticklabels([_turn_type_label(turn_type)
                          for turn_type in turn_types])
    axis.set_ylabel("Words per turn")
    axis.set_title("Turn word-count distribution")
    handles = [
        Patch(facecolor="#B0BEC5", label="Human"),
        Patch(facecolor="#0072B2", label=condition),
    ]
    if before_metrics is not None:
        handles.append(Patch(facecolor="#E69F00", label="Before"))
    axis.legend(handles=handles, fontsize=7, frameon=False, loc="upper left")
    axis.grid(axis="y", alpha=0.18, linewidth=0.6)

    figure.suptitle(
        f"{condition} — stylometry & word-budget calibration",
        fontsize=16, fontweight="bold",
    )
    add_banner(
        figure,
        provenance_banner(run_manifest, pca_metadata, pca_hash, "train+test"),
    )
    figure.tight_layout(rect=(0, 0.035, 1, 0.94))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _save_presentation(figure, out_path)
    plt.close(figure)
    return out_path

def _draw_seed_ellipses(ax, seed_centroids: Optional[Dict[str, Any]],
                        order: Sequence[str],
                        colors: Dict[str, str]) -> bool:
    """Draw 1-SD covariance ellipses around per-seed speaker centroids."""
    if not seed_centroids:
        return False
    from matplotlib.patches import Ellipse

    drew = False
    for speaker in order:
        points = np.asarray(seed_centroids.get(speaker, []), dtype=np.float64)
        if points.shape[0] < 3:
            continue
        covariance = np.cov(points, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order_idx], 0.0)
        principal = eigenvectors[:, order_idx[0]]
        angle = float(np.degrees(np.arctan2(principal[1], principal[0])))
        width, height = 2.0 * np.sqrt(eigenvalues)
        ax.add_patch(Ellipse(
            xy=points.mean(axis=0), width=float(width), height=float(height),
            angle=angle, fill=False, edgecolor=colors[speaker], alpha=0.55,
            linewidth=1.0, linestyle="--", zorder=4,
        ))
        drew = True
    return drew


def _draw_panel(ax, points: Dict[str, Any], centroids: Dict[str, Any],
                order: Sequence[str], colors: Dict[str, str], *,
                show_question_points: bool = True,
                seed_centroids: Optional[Dict[str, Any]] = None) -> None:
    plt, _ = _matplotlib()
    if show_question_points and points["questions"]:
        ax.scatter(
            [point["x"] for point in points["questions"]],
            [point["y"] for point in points["questions"]],
            marker="x", s=18, color="#8a8a8a", alpha=0.25,
            linewidths=0.6, zorder=1,
        )
    for speaker in order:
        own_gt = [point for point in points["ground_truth"]
                  if point["speaker_el"] == speaker]
        own_gen = [point for point in points["generated"]
                   if point["speaker_el"] == speaker]
        if own_gt:
            ax.scatter(
                [point["x"] for point in own_gt],
                [point["y"] for point in own_gt],
                marker="o", s=26, color=colors[speaker], alpha=0.30,
                edgecolors="none", zorder=2,
            )
        if own_gen:
            ax.scatter(
                [point["x"] for point in own_gen],
                [point["y"] for point in own_gen],
                marker="^", s=38, color=colors[speaker], alpha=0.72,
                edgecolors="white", linewidths=0.35, zorder=3,
            )
    _draw_seed_ellipses(ax, seed_centroids, order, colors)
    for speaker, (x, y) in centroids["ground_truth"].items():
        ax.scatter(
            [x], [y], marker="*", s=360, color=colors[speaker],
            edgecolors="black", linewidths=0.7, zorder=5,
        )
    for speaker, (x, y) in centroids["generated"].items():
        ax.scatter(
            [x], [y], marker="^", s=240, color=colors[speaker],
            edgecolors="black", linewidths=0.8, zorder=6,
        )
    if centroids.get("question") is not None:
        x, y = centroids["question"]
        ax.scatter(
            [x], [y], marker="X", s=280, color="black",
            edgecolors="white", linewidths=0.7, zorder=7,
        )


def _legend_handles(Line2D, order: Sequence[str],
                    colors: Dict[str, str],
                    include_seed_ellipse: bool = False) -> List[Any]:
    handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=colors[speaker], markeredgecolor="none",
               markersize=7, label=speaker)
        for speaker in order
    ]
    handles.extend([
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#777777",
               markeredgecolor="none", markersize=7,
               label="Ground-truth turn"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#777777",
               markeredgecolor="none", markersize=7,
               label="P0 generated turn"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#bbbbbb",
               markeredgecolor="black", markersize=12,
               label="Ground-truth centroid"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#bbbbbb",
               markeredgecolor="black", markersize=10,
               label="P0 generated centroid"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="black",
               markeredgecolor="none", markersize=9,
               label="Journalist-question centroid"),
    ])
    if include_seed_ellipse:
        handles.append(Line2D(
            [0], [0], color="#555555", linestyle="--", linewidth=1.0,
            label="1-SD seed ellipse",
        ))
    return handles


def _has_seed_ellipses(seed_centroids: Optional[Dict[str, Any]]) -> bool:
    if not seed_centroids:
        return False
    return any(
        len(points) >= 3
        for points in seed_centroids.values()
        if isinstance(points, list)
    )


def render_plots(
    data: Dict[str, Any],
    out_dir: Path,
    *,
    condition: str,
    order: Sequence[str],
    run_manifest: Optional[Dict[str, Any]] = None,
    pca_metadata: Optional[Dict[str, Any]] = None,
    pca_hash: Optional[str] = None,
) -> Dict[str, Path]:
    plt = _presentation_style()
    from matplotlib.lines import Line2D

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = speaker_palette(order)
    variance = data["explained_variance_ratio"]
    x_label = f"PC1 ({variance[0] * 100:.1f}% variance)"
    y_label = f"PC2 ({variance[1] * 100:.1f}% variance)"
    seed_centroids = data.get("seed_centroids") or {}
    include_ellipses = _has_seed_ellipses(seed_centroids.get("all"))
    banner = provenance_banner(
        run_manifest or {}, pca_metadata, pca_hash, "train+test"
    )

    # Plot 1 — combined mode-collapse map.
    figure, axis = plt.subplots(figsize=PRESENTATION_FIGSIZE)
    _draw_panel(
        axis, data["points"], data["centroids"], order, colors,
        seed_centroids=seed_centroids.get("all"),
    )
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.set_title(
        f"{condition} — mode-collapse map in frozen human PCA space"
    )
    _draw_pole_terms(
        axis, (data.get("axis_terms") or {}).get("pca", {}),
        fontsize=6.2,
    )
    axis.grid(alpha=0.22, linewidth=0.6)
    axis.legend(
        handles=_legend_handles(
            Line2D, order, colors, include_seed_ellipse=include_ellipses
        ),
        loc="upper right", frameon=True, fontsize=7.0,
        framealpha=0.92, title="Marker / speaker",
    )
    add_banner(figure, banner)
    figure.tight_layout(rect=(0, 0.035, 1, 0.95))
    mode_path = out_dir / (
        "p0_mode_collapse_map.png"
        if condition == "P0_lean_baseline"
        else f"{condition.lower()}_mode_collapse_map.png"
    )
    _save_presentation(figure, mode_path)
    plt.close(figure)

    # Plot 2 — train vs test in the same frozen coordinates.
    figure, axes = plt.subplots(
        1, 2, figsize=PRESENTATION_FIGSIZE, sharex=True, sharey=True
    )
    combined = (
        data["points"]["ground_truth"]
        + data["points"]["generated"]
        + data["points"]["questions"]
    )
    x_values = [point["x"] for point in combined]
    y_values = [point["y"] for point in combined]
    x_pad = (max(x_values) - min(x_values)) * 0.06 or 1.0
    y_pad = (max(y_values) - min(y_values)) * 0.06 or 1.0
    limits = (
        min(x_values) - x_pad, max(x_values) + x_pad,
        min(y_values) - y_pad, max(y_values) + y_pad,
    )
    for axis, split in zip(axes, ("train", "test")):
        panel = data["by_split"][split]
        _draw_panel(
            axis, panel["points"], panel["centroids"], order, colors,
            seed_centroids=seed_centroids.get("by_split", {}).get(split),
        )
        axis.set_title(
            f"{split.capitalize()} — "
            f"{len(panel['points']['ground_truth'])} ground-truth / "
            f"{len(panel['points']['generated'])} generated turns"
        )
        axis.set_xlabel(x_label)
        axis.grid(alpha=0.22, linewidth=0.6)
        axis.set_xlim(limits[0], limits[1])
        axis.set_ylim(limits[2], limits[3])
        _draw_pole_terms(
            axis, (data.get("axis_terms") or {}).get("pca", {}),
            fontsize=6.2,
        )
    axes[0].set_ylabel(y_label)
    figure.suptitle(
        f"{condition} — train vs held-out test projection "
        "(same frozen human PCA basis)"
    )
    figure.legend(
        handles=_legend_handles(
            Line2D, order, colors, include_seed_ellipse=include_ellipses
        ),
        loc="lower center", bbox_to_anchor=(0.5, 0.005),
        ncol=6, frameon=True, fontsize=7,
    )
    add_banner(figure, banner)
    figure.tight_layout(rect=(0, 0.055, 1, 0.95))
    split_path = out_dir / (
        "p0_train_vs_test_projection.png"
        if condition == "P0_lean_baseline"
        else f"{condition.lower()}_train_vs_test_projection.png"
    )
    _save_presentation(figure, split_path)
    plt.close(figure)
    return {"mode_collapse": mode_path, "train_vs_test": split_path}


# ── Comparison plots ────────────────────────────────────────────────────────


def _euclidean(left: Sequence[float], right: Sequence[float]) -> float:
    return float(np.linalg.norm(
        np.asarray(left, dtype=np.float64)
        - np.asarray(right, dtype=np.float64)
    ))


def render_comparison_pca(
    *,
    before_data: Dict[str, Any],
    after_data: Dict[str, Any],
    comparison: Dict[str, Any],
    out_path: Path,
    condition: str,
    order: Sequence[str],
    run_manifest: Dict[str, Any],
    pca_metadata: Optional[Dict[str, Any]],
    pca_hash: Optional[str],
    trajectory_data: Optional[Sequence[Tuple[str, Dict[str, Any]]]] = None,
) -> Path:
    """Graph 2 — before/after or multi-step displacement on one PCA plane."""
    plt = _presentation_style()
    from matplotlib.lines import Line2D

    colors = speaker_palette(order)
    figure, axis = plt.subplots(figsize=PRESENTATION_FIGSIZE)
    points = after_data["points"]
    for speaker in order:
        own_gt = [point for point in points["ground_truth"]
                  if point["speaker_el"] == speaker]
        axis.scatter(
            [point["x"] for point in own_gt],
            [point["y"] for point in own_gt],
            marker="o", s=22, facecolors="none",
            edgecolors=colors[speaker], alpha=0.22, linewidths=0.7,
            zorder=1,
        )
    for speaker, (x, y) in after_data["centroids"]["ground_truth"].items():
        axis.scatter(
            [x], [y], marker="*", s=380, color=colors[speaker],
            edgecolors="black", linewidths=0.8, zorder=6,
        )
    if after_data["centroids"].get("question") is not None:
        qx, qy = after_data["centroids"]["question"]
        axis.scatter(
            [qx], [qy], marker="X", s=320, color="black",
            edgecolors="white", linewidths=0.8, zorder=7,
        )

    _draw_seed_ellipses(
        axis, before_data.get("seed_centroids", {}).get("all"),
        order, colors,
    )
    _draw_seed_ellipses(
        axis, after_data.get("seed_centroids", {}).get("all"),
        order, colors,
    )

    shift_values: Dict[str, float] = {}
    if trajectory_data:
        for index, (name, data) in enumerate(trajectory_data):
            for speaker in order:
                point = data["centroids"]["generated"].get(speaker)
                if point is None:
                    continue
                axis.scatter(
                    [point[0]], [point[1]], marker="o", s=40,
                    color=colors[speaker], alpha=0.55,
                    edgecolors="white", linewidths=0.4, zorder=4,
                )
        for speaker in order:
            coordinates = [
                data["centroids"]["generated"].get(speaker)
                for _, data in trajectory_data
            ]
            coordinates = [point for point in coordinates if point is not None]
            if len(coordinates) < 2:
                continue
            axis.plot(
                [point[0] for point in coordinates],
                [point[1] for point in coordinates],
                color=colors[speaker], linewidth=2.0, alpha=0.85,
                zorder=4,
            )
            start = coordinates[0]
            end = coordinates[-1]
            target = after_data["centroids"]["ground_truth"][speaker]
            axis.annotate(
                "", xy=end, xytext=start,
                arrowprops=dict(
                    arrowstyle="-|>", color=colors[speaker], lw=2.0,
                    shrinkA=7, shrinkB=7, alpha=0.9,
                ),
                zorder=5,
            )
            axis.plot(
                [end[0], target[0]], [end[1], target[1]],
                color=colors[speaker], linewidth=1.0,
                linestyle=":", alpha=0.8, zorder=3,
            )
            improvement = _euclidean(start, target) - _euclidean(end, target)
            shift_values[speaker] = improvement
    else:
        for speaker in order:
            before = before_data["centroids"]["generated"].get(speaker)
            after = after_data["centroids"]["generated"].get(speaker)
            if before is None or after is None:
                continue
            axis.scatter(
                [before[0]], [before[1]], marker="^", s=180,
                facecolors="none", edgecolors=colors[speaker],
                linewidths=1.6, zorder=4,
            )
            axis.scatter(
                [after[0]], [after[1]], marker="o", s=120,
                color=colors[speaker], edgecolors="black",
                linewidths=0.7, zorder=5,
            )
            axis.annotate(
                "", xy=after, xytext=before,
                arrowprops=dict(
                    arrowstyle="-|>", color=colors[speaker], lw=2.6,
                    shrinkA=5, shrinkB=5, alpha=0.95,
                ),
                zorder=5,
            )
            target = after_data["centroids"]["ground_truth"][speaker]
            improvement = _euclidean(before, target) - _euclidean(after, target)
            shift_values[speaker] = improvement

    _draw_pole_terms(
        axis, (after_data.get("axis_terms") or {}).get("pca", {}),
        fontsize=6.4,
    )
    labels = (
        [name for name, _ in trajectory_data]
        if trajectory_data else [
            comparison["base_condition"], comparison["target_condition"]
        ]
    )
    handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=colors[speaker], markeredgecolor="none",
               markersize=7,
               label=f"{speaker} · Δ★ {shift_values.get(speaker, 0.0):+.3f}")
        for speaker in order
    ]
    handles.extend([
        Line2D([0], [0], marker="^", color="none", markerfacecolor="none",
               markeredgecolor="#555555", markersize=9,
               label=f"Before ({labels[0]})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555",
               markeredgecolor="none", markersize=8,
               label=f"After ({labels[-1]})"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#bbbbbb",
               markeredgecolor="black", markersize=13,
               label="Ground-truth party centroid"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="black",
               markeredgecolor="none", markersize=9,
               label="Journalist-question centroid"),
        Line2D([0], [0], color="#555555", linewidth=2.2,
               label="Displacement arrow"),
    ])
    if trajectory_data:
        handles.append(Line2D(
            [0], [0], color="#555555", linewidth=1.0, linestyle=":",
            label="After → human target",
        ))
    axis.legend(
        handles=handles, loc="upper right", frameon=True, fontsize=7.2,
        framealpha=0.92, title="Speaker · Δ★ to human target",
    )
    axis.set_xlabel(
        f"PC1 ({(after_data['explained_variance_ratio'][0] * 100):.1f}% variance)"
    )
    axis.set_ylabel(
        f"PC2 ({(after_data['explained_variance_ratio'][1] * 100):.1f}% variance)"
    )
    trajectory_label = (
        " → ".join(labels) if trajectory_data else
        f"{comparison['base_condition']} → {comparison['target_condition']}"
    )
    axis.set_title(
        f"{condition} — Before → After displacement: {trajectory_label}"
    )
    axis.grid(alpha=0.20, linewidth=0.6)
    add_banner(
        figure,
        provenance_banner(
            run_manifest, pca_metadata, pca_hash, "train+test"
        ),
    )
    figure.tight_layout(rect=(0, 0.035, 1, 0.95))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _save_presentation(figure, out_path)
    plt.close(figure)
    return out_path


def _delta_color(value: Optional[float]) -> str:
    if value is None:
        return "#777777"
    if value > 0:
        return "#009E73"
    if value < 0:
        return "#CC2936"
    return "#777777"


def render_comparison_deltas(
    *,
    comparison: Dict[str, Any],
    out_path: Path,
    condition: str,
    order: Sequence[str],
    run_manifest: Dict[str, Any],
    pca_metadata: Optional[Dict[str, Any]],
    pca_hash: Optional[str],
) -> Path:
    """Graph 3 — overall metric shift and per-leader dumbbells."""
    plt = _presentation_style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    core_metrics = (
        "sim_target", "sim_question", "delta_gain", "cos_residual",
        "mech_f1", "stylometry_fidelity",
    )
    metric_labels = {
        "sim_target": "Sim_target",
        "sim_question": "Sim_question",
        "delta_gain": "Delta_gain",
        "cos_residual": "Cos_residual",
        "mech_f1": "Mech_F1",
        "stylometry_fidelity": "Stylometry fidelity",
    }
    figure = plt.figure(figsize=PRESENTATION_FIGSIZE)
    grid = figure.add_gridspec(1, 2, width_ratios=(1.05, 1.0), wspace=0.38)
    axis = figure.add_subplot(grid[0, 0])
    left_axis = axis
    rows: List[Tuple[str, str, Dict[str, Any]]] = []
    for metric in core_metrics:
        for split in ("train", "test"):
            rows.append((
                metric, split,
                comparison["splits"][split]["metrics"][metric],
            ))
    y_positions = np.arange(len(rows))
    for index, (metric, split, row) in enumerate(rows):
        before = row.get("before")
        after = row.get("after")
        if before is None or after is None:
            continue
        axis.plot([before, after], [index, index], color="#AAB4BE",
                  linewidth=3.0, zorder=1)
        axis.scatter(
            [before], [index], s=65, facecolors="white",
            edgecolors="#607D8B", linewidths=1.3, zorder=3,
        )
        axis.scatter(
            [after], [index], s=80, color="#333333",
            edgecolors="black", linewidths=0.7, zorder=4,
        )
        delta = row.get("delta")
        max_x = max(before, after)
        axis.text(
            max_x + 0.035, index, f"{delta:+.3f}" if delta is not None else "—",
            va="center", ha="left", fontsize=7.5,
            color=_delta_color(delta), fontweight="bold",
        )
    axis.set_yticks(y_positions)
    axis.set_yticklabels([
        f"{metric_labels[metric]} · {split}"
        for metric, split, _ in rows
    ], fontsize=7.5)
    axis.invert_yaxis()
    axis.set_xlabel("Metric value")
    axis.set_title("Overall metric shift — Before vs After")
    values = [
        value for _, _, row in rows
        for value in (row.get("before"), row.get("after"))
        if value is not None
    ]
    axis.set_xlim(min(values + [0.0]) - 0.06, max(values + [1.0]) + 0.30)
    axis.grid(axis="x", alpha=0.18, linewidth=0.6)
    for index in range(0, len(rows), 2):
        axis.axhspan(index - 0.45, index + 0.45, color="#F6F8FA", zorder=0)

    right = grid[0, 1].subgridspec(2, 1, hspace=0.45)
    for subplot_index, metric in enumerate(("delta_gain", "mech_f1")):
        axis = figure.add_subplot(right[subplot_index])
        y_positions = np.arange(len(order))
        for leader_index, speaker in enumerate(order):
            test_row = comparison["splits"]["test"]["per_speaker"][speaker][metric]
            train_row = comparison["splits"]["train"]["per_speaker"][speaker][metric]
            for offset, row, alpha, linewidth in (
                (-0.16, train_row, 0.42, 2.0),
                (0.16, test_row, 0.95, 3.0),
            ):
                before = row.get("before")
                after = row.get("after")
                if before is None or after is None:
                    continue
                y = leader_index + offset
                axis.plot([before, after], [y, y],
                          color=speaker_palette(order)[speaker],
                          alpha=alpha, linewidth=linewidth, zorder=1)
                axis.scatter(
                    [before], [y], s=44, facecolors="white",
                    edgecolors=speaker_palette(order)[speaker],
                    linewidths=1.0, alpha=alpha, zorder=3,
                )
                axis.scatter(
                    [after], [y], s=54,
                    color=speaker_palette(order)[speaker],
                    edgecolors="black", linewidths=0.5,
                    alpha=alpha, zorder=4,
                )
                if offset > 0:
                    delta = row.get("delta")
                    axis.text(
                        max(before, after) + 0.03, y,
                        f"{delta:+.3f}" if delta is not None else "—",
                        va="center", ha="left", fontsize=7,
                        color=_delta_color(delta), fontweight="bold",
                    )
        axis.set_yticks(np.arange(len(order)))
        axis.set_yticklabels(order, fontsize=7.5)
        axis.invert_yaxis()
        axis.set_title(
            f"{'Delta_gain' if metric == 'delta_gain' else 'Mech_F1'}"
            " — test bold / train muted"
        )
        axis.set_xlabel("Score")
        values = [
            value
            for speaker in order
            for split in ("train", "test")
            for value in (
                comparison["splits"][split]["per_speaker"][speaker][metric]
                .get("before"),
                comparison["splits"][split]["per_speaker"][speaker][metric]
                .get("after"),
            )
            if value is not None
        ]
        axis.set_xlim(min(values + [0.0]) - 0.05,
                      max(values + [0.3]) + 0.20)
        axis.grid(axis="x", alpha=0.18, linewidth=0.6)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#607D8B", markersize=7, label="Before"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555",
               markeredgecolor="none", markersize=7, label="After"),
        Patch(facecolor="#009E73", label="Positive Δ"),
        Patch(facecolor="#CC2936", label="Negative Δ"),
    ]
    left_axis.legend(
        handles=handles, loc="lower right", frameon=False, fontsize=7,
    )
    figure.suptitle(
        f"{condition} — change dashboard "
        f"({comparison['base_condition']} → {comparison['target_condition']})",
        fontsize=16, fontweight="bold",
    )
    add_banner(
        figure,
        provenance_banner(
            run_manifest, pca_metadata, pca_hash, "train+test"
        ),
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.94))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _save_presentation(figure, out_path)
    plt.close(figure)
    return out_path


def _draw_pole_terms(
    axis: Any,
    terms: Dict[str, Any],
    *,
    fontsize: float = 6.6,
    color: str = "#455A64",
) -> None:
    """Put the Greek TF-IDF pole terms at the four edges of a 2-D plane."""
    x_terms = terms.get("x", {})
    y_terms = terms.get("y", {})
    placements = (
        (0.012, 0.018, "left", "bottom",
         "− " + " · ".join(x_terms.get("negative", []))),
        (0.988, 0.018, "right", "bottom",
         "+ " + " · ".join(x_terms.get("positive", []))),
        (0.012, 0.50, "left", "center",
         "− " + " · ".join(y_terms.get("negative", []))),
        (0.988, 0.50, "right", "center",
         "+ " + " · ".join(y_terms.get("positive", []))),
    )
    for index, (x, y, horizontal, vertical, label) in enumerate(placements):
        if not label.strip("−+ "):
            continue
        axis.text(
            x, y, label, transform=axis.transAxes,
            ha=horizontal, va=vertical, rotation=90 if index >= 2 else 0,
            fontsize=fontsize, color=color, alpha=0.90,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor="none", alpha=0.72),
            zorder=2,
        )


def _draw_scree_inset(
    axis: Any,
    projection: Dict[str, Any],
) -> None:
    scorer = projection.get("scree") or {}
    standard = np.asarray(scorer.get("standard") or [], dtype=np.float64)
    residual = np.asarray(scorer.get("residual") or [], dtype=np.float64)
    if standard.size < 2 and residual.size < 2:
        return
    inset = axis.inset_axes((0.055, 0.66, 0.30, 0.27))
    maximum = int(max(standard.size, residual.size))
    positions = np.arange(1, maximum + 1)
    for values, label, color, marker in (
        (standard, "standard PCA", "#607D8B", "o"),
        (residual, "residual PCA", "#E69F00", "s"),
    ):
        if values.size >= 2:
            cumulative = np.cumsum(values) * 100.0
            inset.plot(
                positions[:cumulative.size], cumulative,
                color=color, linewidth=1.6, marker=marker, markersize=2.6,
                label=label,
            )
    inset.set_title("Scree PC1–PC10 (cumulative)", fontsize=6.6, pad=2)
    inset.set_xlabel("component", fontsize=5.8, labelpad=1)
    inset.set_ylabel("cumulative %", fontsize=5.8, labelpad=1)
    inset.tick_params(labelsize=5.4, length=2, pad=1)
    inset.grid(alpha=0.2, linewidth=0.4)
    inset.legend(fontsize=5.2, frameon=False, loc="lower right")
    for spine in ("top", "right"):
        inset.spines[spine].set_visible(False)


def _draw_centroid_transition(
    axis: Any,
    *,
    data: Dict[str, Any],
    before_data: Dict[str, Any],
    order: Sequence[str],
    colors: Dict[str, str],
    field: str,
    arrow_width: float = 2.4,
) -> Dict[str, float]:
    shift_values: Dict[str, float] = {}
    before_points = before_data[field]["points"]["ground_truth"]
    after_points = data[field]["points"]["ground_truth"]
    for speaker in order:
        own = [point for point in after_points
               if point["speaker_el"] == speaker]
        axis.scatter(
            [point["x"] for point in own],
            [point["y"] for point in own],
            marker="o", s=16, facecolors="none", edgecolors=colors[speaker],
            alpha=0.18, linewidths=0.55, zorder=1,
        )
    for speaker in order:
        human = data[field]["centroids"]["ground_truth"].get(speaker)
        if human is not None:
            axis.scatter(
                [human[0]], [human[1]], marker="*", s=300,
                color=colors[speaker], edgecolors="black",
                linewidths=0.65, zorder=6,
            )
    for speaker in order:
        before = before_data[field]["centroids"]["generated"].get(speaker)
        after = data[field]["centroids"]["generated"].get(speaker)
        if before is None or after is None:
            continue
        axis.scatter(
            [before[0]], [before[1]], marker="^", s=150,
            facecolors="none", edgecolors=colors[speaker],
            linewidths=1.4, zorder=4,
        )
        axis.scatter(
            [after[0]], [after[1]], marker="o", s=105,
            color=colors[speaker], edgecolors="black",
            linewidths=0.6, zorder=5,
        )
        axis.annotate(
            "", xy=after, xytext=before,
            arrowprops=dict(
                arrowstyle="-|>", color=colors[speaker],
                lw=arrow_width, shrinkA=4, shrinkB=4, alpha=0.95,
            ),
            zorder=5,
        )
        human = data[field]["centroids"]["ground_truth"].get(speaker)
        if human is not None:
            shift_values[speaker] = (
                _euclidean(before, human) - _euclidean(after, human)
            )
            axis.plot(
                [after[0], human[0]], [after[1], human[1]],
                color=colors[speaker], linewidth=0.75, linestyle=":",
                alpha=0.55, zorder=3,
            )
    return shift_values


def render_empowered_comparison(
    *,
    before_data: Dict[str, Any],
    after_data: Dict[str, Any],
    comparison: Dict[str, Any],
    out_path: Path,
    condition: str,
    order: Sequence[str],
    run_manifest: Dict[str, Any],
    pca_metadata: Optional[Dict[str, Any]],
    pca_hash: Optional[str],
) -> Path:
    """Empowered 2-D view: question-residual PCA beside shrinkage LDA."""
    require("residual_pca" in after_data and "lda" in after_data,
            "empowered comparison needs residual-PCA/LDA projection data; "
            "rerun visualization to rebuild the projection cache")
    require("residual_pca" in before_data and "lda" in before_data,
            "baseline condition is missing residual-PCA/LDA data; rerun "
            "visualization for the baseline first")
    plt = _presentation_style()
    from matplotlib.lines import Line2D

    colors = speaker_palette(order)
    figure, axes = plt.subplots(1, 2, figsize=PRESENTATION_FIGSIZE)
    panels = (
        ("residual_pca", axes[0], "Question-residualized PCA"),
        ("lda", axes[1], "Shrinkage LDA (6 leaders)"),
    )
    shift_by_field: Dict[str, Dict[str, float]] = {}
    for field, axis, title in panels:
        shifts = _draw_centroid_transition(
            axis, data=after_data, before_data=before_data, order=order,
            colors=colors, field=field,
        )
        shift_by_field[field] = shifts
        variance = after_data[field].get("explained_variance_ratio") or []
        if field == "residual_pca" and len(variance) >= 2:
            axis.set_xlabel(
                f"Residual PC1 ({variance[0] * 100:.1f}% variance)"
            )
            axis.set_ylabel(
                f"Residual PC2 ({variance[1] * 100:.1f}% variance)"
            )
        elif field == "lda":
            axis.set_xlabel("LD1 — between-leader discriminant")
            axis.set_ylabel("LD2 — second discriminant")
        else:
            axis.set_xlabel("Component 1")
            axis.set_ylabel("Component 2")
        axis.set_title(title)
        axis.grid(alpha=0.20, linewidth=0.6)
        axis.axhline(0.0, color="#B0BEC5", linewidth=0.6, zorder=0)
        axis.axvline(0.0, color="#B0BEC5", linewidth=0.6, zorder=0)
        terms = (after_data.get("axis_terms") or {}).get(field, {})
        _draw_pole_terms(axis, terms)
    _draw_scree_inset(axes[0], after_data)

    handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor=colors[speaker], markeredgecolor="none",
               markersize=7, label=speaker)
        for speaker in order
    ]
    handles.extend([
        Line2D([0], [0], marker="^", color="none", markerfacecolor="none",
               markeredgecolor="#555555", markersize=8,
               label=f"Before ({comparison['base_condition']})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555",
               markeredgecolor="none", markersize=7,
               label=f"After ({comparison['target_condition']})"),
        Line2D([0], [0], marker="*", color="none",
               markerfacecolor="#bbbbbb", markeredgecolor="black",
               markersize=12, label="Ground-truth leader centroid"),
        Line2D([0], [0], color="#555555", linewidth=2.0,
               label="Before → after displacement"),
    ])
    figure.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.045),
        ncol=6, frameon=True, fontsize=7.0, framealpha=0.93,
        title="Leader · residual-PCA and LDA transitions",
    )
    figure.suptitle(
        f"{condition} — empowered projection: "
        f"{comparison['base_condition']} → {comparison['target_condition']}",
        fontsize=16, fontweight="bold",
    )
    add_banner(
        figure,
        provenance_banner(
            run_manifest, pca_metadata, pca_hash,
            "train+test · frozen 41-turn human bases",
        ),
    )
    figure.tight_layout(rect=(0, 0.085, 1, 0.94))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _save_presentation(figure, out_path)
    plt.close(figure)
    return out_path


FACTOR_PROFILE_METRICS = (
    "sim_target", "delta_gain", "cos_residual", "mech_f1",
    "speaker_centroid_separation", "stylometry_fidelity",
)
FACTOR_PROFILE_LABELS = {
    "sim_target": "Sim_target",
    "delta_gain": "Delta_gain",
    "cos_residual": "Cos_residual",
    "mech_f1": "Mech_F1",
    "speaker_centroid_separation": "Centroid separation",
    "stylometry_fidelity": "Stylometry fidelity",
}


def render_factor_attribution_profile(
    *,
    comparison: Dict[str, Any],
    out_path: Path,
    condition: str,
    run_manifest: Dict[str, Any],
    pca_metadata: Optional[Dict[str, Any]],
    pca_hash: Optional[str],
    effects: Optional[Dict[str, Any]] = None,
) -> Path:
    """Normalized multi-axis profile plus per-factor effect bars.

    Without ``effects`` the right panel shows the observed condition effect
    (after − before) for each split.  Factorial runs may pass an ``effects``
    payload with ``main`` and ``interaction`` mappings keyed by metric.
    """
    plt = _presentation_style()
    from matplotlib.patches import Patch

    figure, (profile_axis, effect_axis) = plt.subplots(
        1, 2, figsize=PRESENTATION_FIGSIZE,
        gridspec_kw={"width_ratios": (1.05, 1.15), "wspace": 0.32},
    )
    rows: List[Tuple[str, str, Dict[str, Any]]] = []
    for metric in FACTOR_PROFILE_METRICS:
        for split in ("train", "test"):
            rows.append((
                metric, split,
                comparison["splits"][split]["metrics"][metric],
            ))
    domains: Dict[str, Tuple[float, float]] = {}
    for metric in FACTOR_PROFILE_METRICS:
        values = [
            value
            for split in ("train", "test")
            for value in (
                comparison["splits"][split]["metrics"][metric].get("before"),
                comparison["splits"][split]["metrics"][metric].get("after"),
            )
            if value is not None
        ]
        if not values:
            domains[metric] = (0.0, 1.0)
            continue
        low, high = min(values), max(values)
        if high - low < 1e-9:
            low, high = low - 0.5, high + 0.5
        domains[metric] = (low, high)

    def normalized(metric: str, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        low, high = domains[metric]
        return (value - low) / (high - low)

    y_positions: List[float] = []
    y_labels: List[str] = []
    row_colors = {"train": "#90A4AE", "test": "#37474F"}
    for metric in FACTOR_PROFILE_METRICS:
        for split in ("train", "test"):
            row = comparison["splits"][split]["metrics"][metric]
            y = len(y_positions)
            y_positions.append(y)
            y_labels.append(f"{FACTOR_PROFILE_LABELS[metric]} · {split}")
            before = normalized(metric, row.get("before"))
            after = normalized(metric, row.get("after"))
            if before is not None and after is not None:
                profile_axis.plot(
                    [before, after], [y, y], color="#CFD8DC",
                    linewidth=3.0, zorder=1,
                )
                profile_axis.scatter(
                    [before], [y], s=48, facecolors="white",
                    edgecolors=row_colors[split], linewidths=1.2,
                    zorder=3,
                )
                profile_axis.scatter(
                    [after], [y], s=58, color=row_colors[split],
                    edgecolors="black", linewidths=0.5, zorder=4,
                )
                delta = row.get("delta")
                profile_axis.text(
                    min(1.04, max(0.94, after + 0.04)), y,
                    f"{delta:+.3f}" if delta is not None else "—",
                    va="center", ha="left", fontsize=6.8,
                    color=_delta_color(delta), fontweight="bold",
                )
    profile_axis.set_yticks(y_positions)
    profile_axis.set_yticklabels(y_labels, fontsize=7.0)
    profile_axis.invert_yaxis()
    profile_axis.set_xlim(-0.06, 1.18)
    profile_axis.set_xlabel("Per-axis normalized position (0 → 1)")
    profile_axis.set_title("Normalized multi-axis profile — before vs after")
    profile_axis.grid(axis="x", alpha=0.18, linewidth=0.6)
    profile_axis.axvline(0.0, color="#B0BEC5", linewidth=0.7)
    profile_axis.axvline(1.0, color="#B0BEC5", linewidth=0.7)

    if effects:
        main = effects.get("main", {})
        interaction = effects.get("interaction", {})
        legend_handles = [
            Patch(facecolor="#0072B2", alpha=0.85, label="Main effect"),
            Patch(facecolor="#E69F00", alpha=0.85, label="2-way interaction"),
        ]
        bar_height = 0.30
        for metric_index, metric in enumerate(FACTOR_PROFILE_METRICS):
            main_value = main.get(metric)
            interaction_value = interaction.get(metric)
            low, high = domains[metric]
            scale = max(high - low, 1e-9)
            y = metric_index
            if main_value is not None:
                effect_axis.barh(
                    y + bar_height / 2, main_value / scale,
                    height=bar_height, color="#0072B2", alpha=0.85,
                )
                effect_axis.text(
                    main_value / scale + (0.01 if main_value >= 0 else -0.01),
                    y + bar_height / 2, f"{main_value:+.3f}",
                    va="center",
                    ha="left" if main_value >= 0 else "right",
                    fontsize=6.6, fontweight="bold",
                )
            if interaction_value is not None:
                effect_axis.barh(
                    y - bar_height / 2, interaction_value / scale,
                    height=bar_height, color="#E69F00", alpha=0.85,
                )
                effect_axis.text(
                    interaction_value / scale + (
                        0.01 if interaction_value >= 0 else -0.01
                    ),
                    y - bar_height / 2, f"{interaction_value:+.3f}",
                    va="center",
                    ha="left" if interaction_value >= 0 else "right",
                    fontsize=6.6, fontweight="bold",
                )
        effect_axis.set_yticks(np.arange(len(FACTOR_PROFILE_METRICS)))
        effect_axis.set_yticklabels(
            [FACTOR_PROFILE_LABELS[metric]
             for metric in FACTOR_PROFILE_METRICS],
            fontsize=7.4,
        )
        effect_axis.set_title("Factorial main effects and interactions")
        effect_axis.legend(
            handles=legend_handles, loc="lower right", frameon=False,
            fontsize=7.2,
        )
    else:
        bar_height = 0.34
        for metric_index, metric in enumerate(FACTOR_PROFILE_METRICS):
            for offset, split, alpha in (
                (bar_height / 2, "test", 0.95),
                (-bar_height / 2, "train", 0.45),
            ):
                row = comparison["splits"][split]["metrics"][metric]
                delta = row.get("delta")
                if delta is None:
                    continue
                low, high = domains[metric]
                scale = max(high - low, 1e-9)
                normalized_delta = delta / scale
                color = "#009E73" if delta >= 0 else "#CC2936"
                effect_axis.barh(
                    metric_index + offset, normalized_delta,
                    height=bar_height, color=color, alpha=alpha,
                )
                effect_axis.text(
                    normalized_delta + (
                        0.012 if normalized_delta >= 0 else -0.012
                    ),
                    metric_index + offset, f"{delta:+.3f}",
                    va="center",
                    ha="left" if normalized_delta >= 0 else "right",
                    fontsize=6.8, fontweight="bold",
                    color="#263238",
                )
        effect_axis.set_yticks(np.arange(len(FACTOR_PROFILE_METRICS)))
        effect_axis.set_yticklabels(
            [FACTOR_PROFILE_LABELS[metric]
             for metric in FACTOR_PROFILE_METRICS],
            fontsize=7.4,
        )
        effect_axis.set_title(
            "Main effect (condition − baseline) — test bold / train muted"
        )
        effect_axis.legend(
            handles=[
                Patch(facecolor="#009E73", label="Positive Δ"),
                Patch(facecolor="#CC2936", label="Negative Δ"),
            ],
            loc="lower right", frameon=False, fontsize=7.2,
        )
    effect_axis.invert_yaxis()
    effect_axis.set_xlabel("Effect (fraction of observed metric range)")
    effect_axis.grid(axis="x", alpha=0.18, linewidth=0.6)
    effect_axis.axvline(0.0, color="#455A64", linewidth=0.8, zorder=0)
    figure.suptitle(
        f"{condition} — factor attribution profile "
        f"({comparison['base_condition']} → {comparison['target_condition']})",
        fontsize=16, fontweight="bold",
    )
    if not effects:
        figure.text(
            0.5, 0.055,
            "Isolation comparison: bars are the observed main effect of "
            "this condition vs baseline; 2-way interactions require the "
            "full 2^4 grid.",
            ha="center", fontsize=8.4, color="#455A64",
        )
    add_banner(
        figure,
        provenance_banner(
            run_manifest, pca_metadata, pca_hash,
            "train+test · axes: Sim_target, Δ_gain, Cos_residual, "
            "Mech_F1, Centroid separation, Stylometry fidelity",
        ),
    )
    figure.tight_layout(rect=(0, 0.035, 1, 0.94))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _save_presentation(figure, out_path)
    plt.close(figure)
    return out_path


# ── Orchestration / CLI ─────────────────────────────────────────────────────


def update_comparison_artifacts(
    run_dir: Path,
    comparison: Dict[str, Any],
) -> None:
    """Write comparison_deltas into eval_metrics and append/replace summary."""
    run_dir = Path(run_dir)
    metrics_path = run_dir / "eval_metrics.json"
    if metrics_path.is_file():
        metrics = read_json(metrics_path)
        metrics["comparison_deltas"] = comparison
        write_json(metrics_path, metrics)
    summary_path = run_dir / "EVAL_SUMMARY.md"
    if summary_path.is_file():
        text = summary_path.read_text(encoding="utf-8")
        marker = f"## Comparison vs. {comparison['base_condition']}"
        if marker in text:
            text = text[:text.index(marker)].rstrip() + "\n"
        text += "\n".join(comparison_markdown(comparison)).rstrip() + "\n"
        summary_path.write_text(text, encoding="utf-8")


def _condition_seeds(metrics: Dict[str, Any],
                     fallback: int) -> Tuple[List[int], int]:
    seeds = metrics.get("reproducibility", {}).get("seeds") or [fallback]
    normalized = [int(seed) for seed in seeds]
    return normalized, normalized[0]


def run_visualization(
    *,
    run_dir: Path,
    splits_dir: Path = SPLITS_DIR,
    condition: str = "P0_lean_baseline",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    random_state: int = DEFAULT_SEED,
    pca_model_path: Optional[Path] = None,
    refit_pca: bool = False,
    embed_fn: Optional[Any] = None,
    out_dir: Optional[Path] = None,
    seeds: Optional[Sequence[int]] = None,
    primary_seed: Optional[int] = None,
    compare_to: Optional[str] = None,
    trajectory: Optional[Sequence[str]] = None,
    write_comparison: bool = True,
    only: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    selected = set(only) if only else None

    def want(key: str) -> bool:
        return selected is None or key in selected

    run_dir = Path(run_dir)
    splits_dir = Path(splits_dir)
    seed_list = list(dict.fromkeys(int(seed) for seed in (
        seeds or [primary_seed if primary_seed is not None else DEFAULT_SEED]
    )))
    primary = int(
        primary_seed if primary_seed is not None else seed_list[0]
    )
    require(primary in seed_list, "primary seed is not in the seed list")
    turn_data = load_all_splits(splits_dir)
    manifest = read_json(splits_dir / "split_manifest.json")
    order = speaker_order(manifest)
    run_manifest = (
        read_json(run_dir / "run_manifest.json")
        if (run_dir / "run_manifest.json").is_file() else {}
    )
    pca_path = Path(pca_model_path or (run_dir / "pca_model.npz"))
    projection, model, pca_metadata, pca_status, pca_hash = prepare_projection(
        run_dir=run_dir,
        splits_dir=splits_dir,
        pca_path=pca_path,
        embedding_model=embedding_model,
        seeds=seed_list,
        primary_seed=primary,
        embed_fn=embed_fn,
        refit_pca=refit_pca,
    )
    plot_dir = Path(out_dir or (run_dir / "plots"))
    plots: Dict[str, str] = {}
    if want("mode_collapse") or want("train_vs_test"):
        plot_paths = render_plots(
            projection, plot_dir, condition=condition, order=order,
            run_manifest=run_manifest, pca_metadata=pca_metadata,
            pca_hash=pca_hash,
        )
        plots.update({
            key: str(value) for key, value in plot_paths.items()
        })
    target_metrics_path = run_dir / "eval_metrics.json"
    target_metrics = (
        read_json(target_metrics_path)
        if target_metrics_path.is_file() else None
    )
    if target_metrics is not None:
        if want("metric_overview"):
            plots["metric_overview"] = str(render_metric_overview(
                target_metrics,
                plot_dir / f"{condition.lower()}_metric_overview.png",
                condition=condition,
                run_manifest=run_manifest,
                pca_metadata=pca_metadata,
                pca_hash=pca_hash,
            ))
        if want("stylometry_comparison"):
            plots["stylometry_comparison"] = str(render_stylometry_comparison(
                target_metrics,
                plot_dir / f"{condition.lower()}_stylometry_comparison.png",
                condition=condition,
                run_manifest=run_manifest,
                pca_metadata=pca_metadata,
                pca_hash=pca_hash,
            ))

    comparison: Optional[Dict[str, Any]] = None
    comparison_plots: Dict[str, str] = {}
    comparison_needed = (
        selected is None
        or bool(selected & {
            "comparison_pca", "comparison_deltas", "stylometry_comparison",
            "comparison_empowered", "factor_attribution",
        })
    )
    if trajectory is None and compare_to is None and (
        condition != "P0_lean_baseline"
    ) and comparison_needed:
        try:
            resolve_condition_dir("P0_lean_baseline", run_dir)
        except PipelineError:
            compare_to = None
        else:
            compare_to = "P0_lean_baseline"
    if comparison_needed and (
        compare_to is not None or trajectory is not None
    ):
        require(target_metrics is not None,
                "comparison requires the target eval_metrics.json")
        condition_names = list(dict.fromkeys(
            [str(name) for name in (
                trajectory if trajectory is not None
                else [compare_to, condition]
            )]
        ))
        require(len(condition_names) >= 2,
                "comparison/trajectory needs at least two conditions")
        require(
            resolve_condition_dir(condition_names[-1], run_dir).resolve()
            == run_dir.resolve(),
            "trajectory must end at the current condition/run directory",
        )
        condition_data: List[Tuple[str, Dict[str, Any]]] = []
        condition_metrics: List[Tuple[str, Dict[str, Any]]] = []
        for name in condition_names:
            condition_dir = resolve_condition_dir(name, run_dir)
            if condition_dir.resolve() == run_dir.resolve():
                data = projection
                metrics = target_metrics
            else:
                metrics = load_condition_metrics(condition_dir)
                validate_comparison_compatibility(target_metrics, metrics)
                condition_seeds, condition_primary = _condition_seeds(
                    metrics, primary
                )
                condition_pca = condition_dir / "pca_model.npz"
                if not condition_pca.is_file():
                    condition_pca = pca_path
                data = load_condition_projection(
                    condition_dir=condition_dir,
                    splits_dir=splits_dir,
                    pca_path=condition_pca,
                    seeds=condition_seeds,
                    primary_seed=condition_primary,
                )
            condition_data.append((name, data))
            condition_metrics.append((name, metrics))
        base_name, base_metrics = condition_metrics[0]
        target_name, final_metrics = condition_metrics[-1]
        validate_comparison_compatibility(final_metrics, target_metrics)
        comparison = compute_comparison_deltas(
            base_metrics, target_metrics,
            base_condition=base_name,
            target_condition=target_name,
            trajectory=condition_names,
        )
        if want("comparison_pca"):
            comparison_plots["pca"] = str(render_comparison_pca(
            before_data=condition_data[0][1],
            after_data=condition_data[-1][1],
            comparison=comparison,
            out_path=plot_dir / (
                f"comparison_{_safe_name(base_name)}_to_"
                f"{_safe_name(target_name)}_pca.png"
            ),
            condition=condition,
            order=order,
            run_manifest=run_manifest,
            pca_metadata=pca_metadata,
            pca_hash=pca_hash,
                trajectory_data=(
                    condition_data if trajectory is not None else None
                ),
            ))
        if want("comparison_deltas"):
            comparison_plots["deltas"] = str(render_comparison_deltas(
                comparison=comparison,
                out_path=plot_dir / (
                    f"comparison_{_safe_name(base_name)}_to_"
                    f"{_safe_name(target_name)}_deltas.png"
                ),
                condition=condition,
                order=order,
                run_manifest=run_manifest,
                pca_metadata=pca_metadata,
                pca_hash=pca_hash,
            ))
        if want("stylometry_comparison"):
            plots["stylometry_comparison"] = str(render_stylometry_comparison(
                target_metrics,
                plot_dir / f"{condition.lower()}_stylometry_comparison.png",
                condition=condition,
                run_manifest=run_manifest,
                pca_metadata=pca_metadata,
                pca_hash=pca_hash,
                before_metrics=base_metrics,
            ))
        if want("comparison_empowered"):
            comparison_plots["empowered_2d"] = str(
                render_empowered_comparison(
                    before_data=condition_data[0][1],
                    after_data=condition_data[-1][1],
                    comparison=comparison,
                    out_path=plot_dir / (
                        f"comparison_{_safe_name(base_name)}_to_"
                        f"{_safe_name(target_name)}_empowered_2d.png"
                    ),
                    condition=condition,
                    order=order,
                    run_manifest=run_manifest,
                    pca_metadata=pca_metadata,
                    pca_hash=pca_hash,
                )
            )
        if want("factor_attribution"):
            comparison_plots["factor_attribution"] = str(
                render_factor_attribution_profile(
                    comparison=comparison,
                    out_path=plot_dir / "factor_attribution_profile.png",
                    condition=condition,
                    run_manifest=run_manifest,
                    pca_metadata=pca_metadata,
                    pca_hash=pca_hash,
                )
            )
        plots.update(comparison_plots)
        if write_comparison:
            update_comparison_artifacts(run_dir, comparison)

    residual_path = Path(pca_path).parent / RESIDUAL_MODEL_FILENAME
    lda_path = Path(pca_path).parent / LDA_MODEL_FILENAME
    return {
        "pca_model": str(pca_path),
        "pca_status": pca_status,
        "pca_metadata": pca_metadata,
        "pca_basis_sha256": pca_hash,
        "residual_model": str(residual_path),
        "residual_model_sha256": (
            sha256_file(residual_path) if residual_path.is_file() else None
        ),
        "lda_model": str(lda_path),
        "lda_model_sha256": (
            sha256_file(lda_path) if lda_path.is_file() else None
        ),
        "fit_text_count": int((pca_metadata or {}).get(
            "n_fit_samples", (pca_metadata or {}).get("fit_text_count", 0)
        )),
        "seeds": seed_list,
        "primary_seed": primary,
        "plots": plots,
        "comparison_plots": comparison_plots,
        "comparison_deltas": comparison,
        "explained_variance_ratio": projection["explained_variance_ratio"],
    }


def _safe_name(value: str) -> str:
    return value.replace("/", "_").replace(" ", "_")



def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Project an ablation run into the frozen human PCA space."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--condition", default="")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--pca-model", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Optional multi-seed prediction list")
    parser.add_argument("--compare-to", default=None,
                        help="Baseline condition for before/after figures")
    parser.add_argument("--trajectory", nargs="+", default=None,
                        help="Ordered conditions for a multi-step trajectory")
    parser.add_argument("--only", nargs="+", default=None,
                        choices=("mode_collapse", "train_vs_test",
                                 "metric_overview", "stylometry_comparison",
                                 "comparison_pca", "comparison_deltas",
                                 "comparison_empowered",
                                 "factor_attribution"),
                        help="Render only the selected figure(s)")
    parser.add_argument("--refit-pca", action="store_true")
    args = parser.parse_args(argv)
    condition = args.condition or args.run_dir.name
    seeds = args.seeds or [args.seed]
    try:
        result = run_visualization(
            run_dir=args.run_dir,
            splits_dir=args.splits_dir,
            condition=condition,
            embedding_model=args.embedding_model,
            random_state=DEFAULT_SEED,
            pca_model_path=args.pca_model,
            refit_pca=args.refit_pca,
            out_dir=args.out_dir,
            seeds=seeds,
            primary_seed=seeds[0],
            compare_to=args.compare_to,
            trajectory=args.trajectory,
            write_comparison=True,
            only=args.only,
        )
    except PipelineError as exc:
        print(f"PCA visualization failed: {exc}", file=sys.stderr)
        return 1
    print(f"PCA status: {result['pca_status']}")
    print(f"PCA model:  {result['pca_model']}")
    print(
        "Explained variance: "
        f"PC1={result['explained_variance_ratio'][0]:.4f}, "
        f"PC2={result['explained_variance_ratio'][1]:.4f}"
    )
    for name, path in result["plots"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
