#!/usr/bin/env python3
"""Shared helpers for the ERT debate ablation pipeline.

This module sits beside the P0 runner and the PCA stage.  It owns the paths,
the split-manifest verification, JSON/JSONL I/O, the Greek word count, and the
lazy bge-m3 loader.  It imports the application only when an actual embedding
model is requested, so the unit tests can import it without loading torch or
opening any Qdrant store.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
SPLITS_DIR = PROJECT_DIR / "splits"
RUNS_DIR = PROJECT_DIR / "runs"
SPLIT_MANIFEST = SPLITS_DIR / "split_manifest.json"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"


class PipelineError(RuntimeError):
    """A split, prediction, or evaluation invariant failed."""


def require(condition: Any, message: str) -> None:
    if not condition:
        raise PipelineError(message)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PipelineError(f"JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise PipelineError(f"invalid JSON in {path}: {exc}") from exc


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise PipelineError(f"JSONL file not found: {path}") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PipelineError(
                f"invalid JSONL in {path} at line {number}: {exc}"
            ) from exc
        require(isinstance(row, dict), f"{path}:{number} is not an object")
        rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def word_count(text: str) -> int:
    """Whitespace tokens containing at least one letter or digit."""
    return sum(
        1 for token in str(text or "").split()
        if any(character.isalnum() for character in token)
    )


def normalize_matrix(vectors: Any) -> np.ndarray:
    """Return float64 rows with unit L2 norm; zero rows stay zero."""
    array = np.asarray(vectors, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    require(array.ndim == 2, "embedding matrix must be two-dimensional")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norms, 1e-12)


def find_repo_root(start: Optional[Path] = None) -> Path:
    current = Path(start or __file__).resolve()
    for parent in (current, *current.parents):
        if (parent / "app.py").is_file() and (parent / "src").is_dir():
            return parent
    raise PipelineError("repository root with app.py and src/ was not found")


def find_cutoff_root(start: Optional[Path] = None) -> Path:
    current = Path(start or PROJECT_DIR).resolve()
    for parent in (current, *current.parents):
        if ((parent / ".env").is_file()
                and (parent / "data" / "users").is_dir()):
            return parent
    raise PipelineError("cutoff studio root (.env + data/users) was not found")


_BOOTSTRAPPED = False


def bootstrap_app() -> None:
    """Load the cutoff studio environment without importing it in tests.

    The embedding loader is the only part of this pipeline that needs the
    application package.  It is imported lazily and only after the cutoff
    root is pinned, exactly as the Studio does.
    """
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    repo_root = find_repo_root()
    cutoff_root = find_cutoff_root()
    os.environ["TALOS_PROJECT_ROOT"] = str(cutoff_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import app  # noqa: F401,E402 — binds engine paths and loads the cutoff .env
    _BOOTSTRAPPED = True


def make_default_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Return a batched, L2-normalising bge-m3 callable."""
    bootstrap_app()
    from talos_src.core.rag.embeddings import get_embedding_model  # noqa: E402

    model = get_embedding_model(model_name)

    def embed(texts: Sequence[str]) -> np.ndarray:
        raw = [
            model.get_text_embedding(str(text) if str(text).strip() else " ")
            for text in texts
        ]
        return normalize_matrix(raw)

    return embed


def _source_path(manifest: Dict[str, Any]) -> Path:
    label = str(manifest.get("source", {}).get("file") or "")
    require(label, "split manifest has no source.file")
    candidate = PROJECT_DIR / label
    if candidate.is_file():
        return candidate
    candidate = find_repo_root() / label
    require(candidate.is_file(), f"split source not found: {label}")
    return candidate


def verify_split_manifest(splits_dir: Path = SPLITS_DIR) -> Dict[str, Any]:
    """Fail closed unless the manifest hashes and IDs match the split files."""
    splits_dir = Path(splits_dir)
    manifest_path = splits_dir / "split_manifest.json"
    manifest = read_json(manifest_path)
    require(manifest.get("cutoff_date") == "2023-05-09",
            "split manifest cutoff_date is not 2023-05-09")
    counts = manifest.get("counts", {})
    require(int(counts.get("train_turns", -1)) == 24,
            "split manifest does not record 24 train turns")
    require(int(counts.get("test_turns", -1)) == 17,
            "split manifest does not record 17 test turns")
    require(int(counts.get("total_selected_turns", -1)) == 41,
            "split manifest does not record 41 selected turns")
    hashes = manifest.get("hashes", {})
    for split, expected_key, expected_count in (
        ("train", "train_sha256", 24),
        ("test", "test_sha256", 17),
    ):
        path = splits_dir / f"ert_debate_{split}.json"
        require(path.is_file(), f"split file missing: {path}")
        actual = sha256_file(path)
        require(actual == hashes.get(expected_key),
                f"{split} split hash does not match split_manifest.json")
        payload = read_json(path)
        require(payload.get("split") == split,
                f"{split} payload has the wrong split field")
        turns = payload.get("turns") or []
        require(len(turns) == expected_count,
                f"{split} split has {len(turns)} turns, expected {expected_count}")
        require(payload.get("turn_count") == expected_count,
                f"{split} split turn_count is inconsistent")
        ids = [turn.get("turn_id") for turn in turns]
        require(len(ids) == len(set(ids)), f"{split} turn_ids are not unique")
        expected_ids = manifest.get(f"{split}_turn_ids") or []
        require(ids == expected_ids,
                f"{split} turns do not match the manifest turn_id list")
    source = _source_path(manifest)
    require(sha256_file(source) == hashes.get("source_sha256"),
            "source ERT transcript hash does not match split_manifest.json")
    return manifest


def load_split_turns(splits_dir: Path, split: str) -> List[Dict[str, Any]]:
    path = Path(splits_dir) / f"ert_debate_{split}.json"
    payload = read_json(path)
    require(payload.get("split") == split,
            f"{path}: split field is {payload.get('split')!r}")
    turns = payload.get("turns") or []
    require(payload.get("turn_count") == len(turns),
            f"{path}: turn_count mismatch")
    return turns


def load_all_splits(splits_dir: Path = SPLITS_DIR) -> Dict[str, List[Dict[str, Any]]]:
    verify_split_manifest(splits_dir)
    return {
        "train": load_split_turns(splits_dir, "train"),
        "test": load_split_turns(splits_dir, "test"),
    }


def speaker_order(manifest: Dict[str, Any]) -> List[str]:
    leaders = manifest.get("leaders") or []
    names = [str(row.get("speaker_el")) for row in leaders
             if row.get("speaker_el")]
    require(len(names) == 6, "split manifest does not list all six leaders")
    return names


def load_talos_src() -> None:
    """Expose this repository's ``src/`` package as ``talos_src``.

    The app's bootstrap does this for the full Studio; the evaluation helpers
    only need the pure policy-lexicon/Mech_F1 modules, so the tests can load
    them without importing FastAPI, torch, or any Qdrant store.
    """
    if "talos_src" in sys.modules:
        return
    repo_root = find_repo_root()
    package_dir = repo_root / "src"
    spec = importlib.util.spec_from_file_location(
        "talos_src",
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    require(spec is not None and spec.loader is not None,
            "could not load the repository src package as talos_src")
    module = importlib.util.module_from_spec(spec)
    sys.modules["talos_src"] = module
    spec.loader.exec_module(module)


def load_mech_tools():
    """Return ``(mech_f1, policy_terms)`` without bootstrapping the app."""
    load_talos_src()
    from talos_src.core.parliament.personas.mech import mech_f1
    from talos_src.core.rag.query import policy_terms
    return mech_f1, policy_terms


def _fmt_metric(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.4f}"


def comparison_markdown(comparison: Dict[str, Any]) -> List[str]:
    """Markdown section for a comparison_deltas payload."""
    base = comparison.get("base_condition", "baseline")
    target = comparison.get("target_condition", "target")
    lines: List[str] = [
        "",
        f"## Comparison vs. {base}",
        "",
        f"- Target: `{target}`",
        f"- PCA basis SHA-256: `{comparison.get('pca_basis_sha256')}`",
    ]
    trajectory = comparison.get("trajectory") or []
    if trajectory:
        lines.append(
            "- Trajectory: " + " → ".join(f"`{name}`" for name in trajectory)
        )
    lines.extend([
        "",
        "| Split | Metric | Before | After | Δ (After − Before) |",
        "|---|---|---:|---:|---:|",
    ])
    for split, split_data in comparison.get("splits", {}).items():
        for key, row in split_data.get("metrics", {}).items():
            lines.append(
                f"| {split} | {key} | {_fmt_metric(row.get('before'))} | "
                f"{_fmt_metric(row.get('after'))} | "
                f"{_fmt_metric(row.get('delta'))} |"
            )
    test_compare = comparison.get("splits", {}).get("test", {})
    per_speaker = test_compare.get("per_speaker") or {}
    if per_speaker:
        lines.extend([
            "",
            "### Per-leader — test",
            "",
            "| Leader | Metric | Before | After | Δ |",
            "|---|---|---:|---:|---:|",
        ])
        for speaker, metrics in per_speaker.items():
            for key in ("delta_gain", "mech_f1"):
                row = metrics.get(key, {})
                lines.append(
                    f"| {speaker} | {key} | "
                    f"{_fmt_metric(row.get('before'))} | "
                    f"{_fmt_metric(row.get('after'))} | "
                    f"{_fmt_metric(row.get('delta'))} |"
                )
    return lines
