"""Turn a Wikipedia catalogue + YouTube candidates into a downloadable plan.

The plan is the approval artifact: it records the works the catalogue yielded,
the albums chosen to cover them, the coverage gap, the track count, the total
duration and a size estimate. Nothing is downloaded until the operator
approves and the agent starts the job.

Selection is a greedy set cover: score each album, then take albums that add
works not yet covered. A broad "Complete Works" playlist therefore wins early
because it covers the most catalogue entries per download, while a
single-work upload only enters the plan when nothing broader covers it.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .catalogue import wikipedia_catalogue
from .text import human_duration, normalize, slugify, tokens
from .youtube import search_album_candidates

#: MP3 at 320 kbps is 40 KB/s; the workspace default format.
BYTES_PER_SECOND = 40 * 1024

#: Assumed track length when a playlist could not be measured.
FALLBACK_TRACK_SECONDS = 240

#: Single-token titles that are too generic to count on token presence alone.
_GENERIC_SINGLE_WORDS = {
    "valse", "valses", "sonata", "sonate", "concerto", "suite", "song",
    "chanson", "chansons", "piece", "pieces", "nocturne", "prelude",
    "minuet", "menuett", "rhapsody", "ballade", "etude", "toccata",
    "fugue", "aria", "romance", "berceuse", "pavane", "danse", "dance",
}

_ALBUM_WORDS = ("complete", "integrale", "integral", "works", "album",
                "collection", "edition", "box set")
_LOW_VALUE_WORDS = ("best of", "greatest hits", "highlights", "mix",
                    "reaction", "analysis", "documentary")


def _track_norms(album: Dict[str, Any]) -> List[str]:
    return [normalize(track.get("title", ""))
            for track in album.get("tracks") or [] if track.get("title")]


def _work_in_album(work_title: str, album: Dict[str, Any],
                   track_norms: Optional[List[str]] = None) -> bool:
    """Whether a catalogue work appears in an album's title or tracks.

    Token checks run per track, never across the concatenation of every
    track: otherwise "Piano Concerto in G" could be "found" in an album whose
    separate tracks mention piano and concerto independently.
    """
    work_norm = normalize(work_title)
    if not work_norm:
        return False
    track_norms = track_norms if track_norms is not None else _track_norms(album)
    title_norm = normalize(f"{album.get('title', '')} {album.get('channel', '')}")
    title_tokens = set(title_norm.split())

    if len(work_norm) >= 8 and work_norm in title_norm:
        return True
    for track_norm in track_norms:
        if len(work_norm) >= 8 and work_norm in track_norm:
            return True

    work_tokens = tokens(work_title)
    if not work_tokens:
        return False
    if len(work_tokens) == 1:
        word = work_tokens[0]
        if word in _GENERIC_SINGLE_WORDS:
            # A generic one-word title ("Valse") only counts on an exact
            # phrase, not on the word appearing in an unrelated track.
            return work_norm in title_norm or any(
                work_norm in track_norm for track_norm in track_norms)
        return (word in title_tokens
                or any(word in set(track_norm.split()) for track_norm in track_norms))

    if all(word in title_tokens for word in work_tokens):
        return True

    work_set = set(work_tokens)
    for track_norm in track_norms:
        track_set = set(track_norm.split())
        if all(word in track_set for word in work_tokens):
            return True
        # Fuzzy matching only absorbs spelling/punctuation drift. A lower
        # threshold would equate "Piano Concerto in G" with an unrelated
        # "Violin Concerto in G" on the shared generic words.
        if SequenceMatcher(None, work_norm, track_norm).ratio() >= 0.88:
            return True
        common = work_set & track_set
        if common and len(common) / len(work_set) >= 0.85 and len(common) >= 2:
            return True
    return False


def _annotate_album(album: Dict[str, Any], works: List[Dict[str, str]],
                    composer: str) -> Dict[str, Any]:
    """Add matched works and a relevance score to one candidate."""
    track_norms = _track_norms(album)
    matched = [work["title"] for work in works
               if _work_in_album(work["title"], album, track_norms)]
    album["matched_works"] = matched

    title_norm = normalize(album.get("title", ""))
    surname = normalize((composer.split() or [composer])[-1])
    composer_norm = normalize(composer)
    score = 0.0
    if composer_norm and composer_norm in title_norm:
        score += 3.0
    elif surname and surname in title_norm:
        score += 2.0
    if any(word in title_norm for word in _ALBUM_WORDS):
        score += 2.0
    if any(word in title_norm for word in _LOW_VALUE_WORDS):
        score -= 1.5
    if works:
        score += 4.0 * (len(matched) / len(works))
    track_count = int(album.get("track_count") or 0)
    if track_count >= 3:
        score += 0.5
    elif track_count <= 1:
        score -= 2.0
    if int(album.get("duration_seconds") or 0) >= 20 * 60:
        score += 0.5
    album["score"] = round(score, 3)
    return album


def _select_albums(albums: List[Dict[str, Any]],
                   works: List[Dict[str, str]],
                   max_albums: int) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Greedy set cover over the catalogue; returns albums and warnings."""
    warnings: List[str] = []
    ranked = sorted(albums, key=lambda item: item.get("score", 0.0),
                    reverse=True)
    if not works:
        return ranked[:max_albums], [
            "No catalogue was parsed, so albums were selected by relevance "
            "alone and coverage cannot be reported."]

    selected: List[Dict[str, Any]] = []
    covered: set = set()
    for album in ranked:
        new_works = {normalize(title) for title in album.get("matched_works", [])}
        new_works -= covered
        if not new_works:
            continue
        selected.append(album)
        covered |= new_works
        if len(selected) >= max_albums:
            break

    if not selected:
        warnings.append(
            "No album matched a catalogue title; the best-scoring candidates "
            "were selected without coverage evidence.")
        selected = ranked[:min(max_albums, 3)]
    return selected, warnings


def _stats(works: List[Dict[str, str]], albums: List[Dict[str, Any]]) -> Dict[str, Any]:
    covered = set()
    for album in albums:
        covered |= {normalize(title) for title in album.get("matched_works", [])}
    work_norms = [normalize(work["title"]) for work in works]
    unmatched = [work["title"] for work, norm in zip(works, work_norms)
                 if norm not in covered]
    total_tracks = sum(int(album.get("track_count") or 0) for album in albums)
    total_seconds = sum(int(album.get("duration_seconds") or 0)
                        for album in albums)
    if total_seconds <= 0 and total_tracks:
        total_seconds = total_tracks * FALLBACK_TRACK_SECONDS
    covered_count = len(work_norms) - len(unmatched)
    return {
        "works_total": len(works),
        "works_covered": covered_count,
        "coverage_percent": (round(100.0 * covered_count / len(works), 1)
                             if works else None),
        "albums": len(albums),
        "tracks": total_tracks,
        "duration_seconds": total_seconds,
        "duration_human": human_duration(total_seconds),
        "estimated_size_mb": round(total_seconds * BYTES_PER_SECOND / (1024 * 1024), 1),
        "size_basis": "mp3 @ 320 kbps" + (
            " (track count × 4 min where durations were unavailable)"
            if total_seconds == total_tracks * FALLBACK_TRACK_SECONDS and total_tracks
            else ""),
    }


def build_plan(composer: str, *, max_albums: int = 12,
               max_candidates: int = 24,
               max_enumerate: int = 14) -> Dict[str, Any]:
    """Research the catalogue, search albums, select and score a plan."""
    composer = (composer or "").strip()
    if not composer:
        raise ValueError("composer is required")

    catalogue = wikipedia_catalogue(composer)
    works = catalogue.get("works", [])
    discovery = search_album_candidates(composer, max_candidates=max_candidates,
                                        max_enumerate=max_enumerate)
    albums = [_annotate_album(album, works, composer)
              for album in discovery.get("candidates", [])]
    selected, selection_warnings = _select_albums(albums, works, max_albums)

    warnings = list(catalogue.get("warnings", [])) + list(discovery.get("warnings", []))
    warnings.extend(selection_warnings)
    if not selected:
        warnings.append("No album candidates were found on YouTube.")

    # Plan ids are addressed in URLs and validated as ``[A-Za-z0-9._-]``;
    # ``slugify`` keeps spaces and accents for folder names, so use the
    # normalized (accent-folded, hyphen-joined) form here instead.
    composer_slug = "-".join(normalize(composer).split())[:40].strip("-")
    plan_id = (f"{composer_slug or 'composer'}-"
               f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}")
    plan = {
        "plan_id": plan_id,
        "composer": composer,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "title": catalogue.get("page_title", ""),
            "url": catalogue.get("page_url", ""),
        },
        "works": works,
        "albums": selected,
        "stats": _stats(works, selected),
        "unmatched_works": [work["title"] for work in works
                            if normalize(work["title"]) not in {
                                normalize(title)
                                for album in selected
                                for title in album.get("matched_works", [])}],
        "download_dir": f"downloads/{slugify(composer)}",
        "format": "mp3",
        "warnings": warnings,
    }
    return plan


def collections_root(project_dir: Path | str) -> Path:
    root = Path(project_dir) / "collections"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_plan_id(plan_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}", plan_id or ""):
        raise ValueError("invalid plan id")
    return plan_id


def catalogue_markdown(plan: Dict[str, Any]) -> str:
    """Render the plan's works as a human-readable Markdown catalogue.

    ``plan.json`` is the machine artifact; this is the "complete list" the
    operator asked for, written beside it so the chat can point at a file
    instead of trying to print 100+ titles inside a tool-result cap.
    """
    composer = plan.get("composer") or "Composer"
    works = plan.get("works") or []
    source = plan.get("source") or {}
    lines = [f"# {composer} — complete work catalogue", ""]
    if source.get("url"):
        title = source.get("title") or source["url"]
        lines.append(f"Source: [{title}]({source['url']})")
    lines += ["", f"{len(works)} works", ""]
    if works:
        lines += ["| # | Title | Date | Genre | Catalogue |",
                  "|---:|---|---|---|---|"]
        for index, work in enumerate(works, 1):
            cells = [str(work.get(key) or "").replace("|", "\\|")
                     .replace("\n", " ").strip()
                     for key in ("title", "date", "genre", "catalogue")]
            lines.append(f"| {index} | " + " | ".join(cells) + " |")
    else:
        lines.append("_No works were parsed from the source._")
    return "\n".join(lines) + "\n"


def save_plan(project_dir: Path | str, plan: Dict[str, Any]) -> Path:
    plan_id = _safe_plan_id(plan["plan_id"])
    folder = collections_root(project_dir) / plan_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "plan.json"
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    (folder / "works.md").write_text(catalogue_markdown(plan),
                                     encoding="utf-8")
    return path


def load_plan(project_dir: Path | str, plan_id: str) -> Dict[str, Any]:
    plan_id = _safe_plan_id(plan_id)
    path = collections_root(project_dir) / plan_id / "plan.json"
    if not path.is_file():
        raise FileNotFoundError(f"no collection plan {plan_id!r}")
    return json.loads(path.read_text(encoding="utf-8"))


def latest_plan(project_dir: Path | str, composer: str = "") -> Dict[str, Any]:
    """Newest stored plan, optionally restricted to one composer.

    This is what lets the agent approve in a second chat turn without having
    to echo an opaque plan id: if the model omits it, the newest plan for the
    composer in this workspace is the one it just presented.
    """
    wanted = normalize(composer) if composer else ""
    newest: Tuple[str, Dict[str, Any]] | None = None
    for path in collections_root(project_dir).glob("*/plan.json"):
        try:
            plan = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if wanted and normalize(plan.get("composer", "")) != wanted:
            continue
        stamp = str(plan.get("created_at", ""))
        if newest is None or stamp > newest[0]:
            newest = (stamp, plan)
    if newest is None:
        raise FileNotFoundError(
            "no collection plan found" + (f" for {composer!r}" if composer else ""))
    return newest[1]
