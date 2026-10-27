"""Keyless YouTube discovery used by both the agent tools and the planner.

yt-dlp's flat extraction gives us search results and playlist metadata with
no API key. The planner calls :func:`search_album_candidates`, which fans out
several album-shaped queries, deduplicates by playlist id and counts tracks and
durations for the most relevant candidates.
"""

from __future__ import annotations

from typing import Any, Dict, List
from urllib.parse import parse_qs, quote_plus, urlparse

from .text import normalize

#: YouTube's results-page filter for playlists only.
PLAYLIST_FILTER = "EgIQAw%3D%3D"

#: Queries that surface album-length playlists rather than single uploads.
ALBUM_QUERIES = (
    "{composer} complete works",
    "{composer} complete works playlist",
    "{composer} full album",
    "{composer} greatest works",
    "{composer} integrale",
    "{composer} orchestral works",
    "{composer} piano works",
    "{composer} chamber works",
)

_ALBUM_WORDS = ("complete", "integrale", "integral", "works", "album",
                "collection", "edition", "box set")
_LOW_VALUE_WORDS = ("best of", "greatest hits", "highlights", "mix",
                    "compilation", "reaction", "analysis", "documentary")


def ydl_options() -> Dict[str, Any]:
    return {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        # Discovery must not swallow a top-level failure. With ignoreerrors,
        # a YouTube 429 or a private playlist returns None/[] exactly like a
        # query with no hits, so the planner would report "nothing found"
        # instead of the real rate limit. Flat extraction still tolerates
        # [Private video] entries inside a playlist without raising.
        "ignoreerrors": False,
        "socket_timeout": 20,
        "noprogress": True,
    }


def playlist_id(url: str) -> str:
    try:
        return (parse_qs(urlparse(url).query).get("list") or [""])[0]
    except Exception:
        return ""


def search_playlists(query: str, max_results: int) -> List[Dict[str, Any]]:
    import yt_dlp

    url = ("https://www.youtube.com/results?search_query="
           + quote_plus(query) + "&sp=" + PLAYLIST_FILTER)
    with yt_dlp.YoutubeDL(ydl_options()) as ydl:
        info = ydl.extract_info(url, download=False)
    entries = (info or {}).get("entries") or []
    results: List[Dict[str, Any]] = []
    seen = set()
    for entry in entries:
        if not entry:
            continue
        link = entry.get("url") or entry.get("webpage_url") or ""
        title = (entry.get("title") or "").strip()
        if not link or not title or link in seen:
            continue
        seen.add(link)
        results.append({
            "title": title,
            "url": link,
            "playlist_id": entry.get("id") or playlist_id(link),
            "channel": entry.get("channel") or entry.get("uploader") or "",
            "duration": entry.get("duration"),
        })
        if len(results) >= max_results:
            break
    return results


def search_videos(query: str, max_results: int) -> List[Dict[str, Any]]:
    import yt_dlp

    with yt_dlp.YoutubeDL(ydl_options()) as ydl:
        info = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)
    entries = (info or {}).get("entries") or []
    results = []
    for entry in entries:
        if not entry:
            continue
        results.append({
            "title": (entry.get("title") or "").strip(),
            "url": entry.get("url") or entry.get("webpage_url") or "",
            "video_id": entry.get("id") or "",
            "channel": entry.get("channel") or entry.get("uploader") or "",
            "duration": entry.get("duration"),
        })
    return results[:max_results]


def playlist_info(url: str, max_items: int = 60) -> Dict[str, Any]:
    """Flat-enumerate a playlist: identity, size, duration and first tracks."""
    import yt_dlp

    with yt_dlp.YoutubeDL(ydl_options()) as ydl:
        info = ydl.extract_info(url, download=False)
    if not info:
        raise ValueError("playlist unavailable or private")
    entries = [entry for entry in (info.get("entries") or []) if entry]
    durations = [entry.get("duration") for entry in entries
                 if isinstance(entry.get("duration"), (int, float))]
    tracks = []
    for entry in entries[:max_items]:
        tracks.append({
            "title": (entry.get("title") or "").strip(),
            "video_id": entry.get("id") or "",
            "url": entry.get("url") or "",
            "duration": entry.get("duration"),
        })
    return {
        "ok": True,
        "title": (info.get("title") or "").strip(),
        "playlist_id": info.get("id") or playlist_id(url),
        "channel": info.get("channel") or info.get("uploader") or "",
        "url": url,
        "track_count": len(entries),
        "duration_seconds": int(sum(durations)),
        "tracks": tracks,
        "tracks_truncated": len(entries) > max_items,
    }


def _pre_score(composer: str, title: str) -> float:
    """Cheap relevance score used before spending a request per playlist."""
    normalized_title = normalize(title)
    normalized_composer = normalize(composer)
    surname = normalize((composer.split() or [composer])[-1])
    score = 0.0
    if normalized_composer and normalized_composer in normalized_title:
        score += 3.0
    elif surname and surname in normalized_title:
        score += 2.0
    else:
        return -10.0  # no composer mention: almost certainly not a candidate
    if any(word in normalized_title for word in _ALBUM_WORDS):
        score += 2.0
    if any(word in normalized_title for word in _LOW_VALUE_WORDS):
        score -= 1.5
    return score


def search_album_candidates(composer: str, *, max_candidates: int = 24,
                            max_enumerate: int = 14,
                            per_query: int = 8) -> Dict[str, Any]:
    """Fan out album queries, dedupe, rank, and enumerate the best.

    Enumeration costs one yt-dlp request per playlist, so only the top
    ``max_enumerate`` are measured; the rest survive with unknown size.
    """
    candidates: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    for template in ALBUM_QUERIES:
        query = template.format(composer=composer)
        try:
            hits = search_playlists(query, per_query)
        except Exception as exc:  # a failed query must not sink the plan
            warnings.append(f"YouTube search failed for {query!r}: {exc}")
            continue
        for hit in hits:
            key = hit.get("playlist_id") or hit.get("url")
            if key in candidates:
                continue
            hit["score"] = _pre_score(composer, hit.get("title", ""))
            if hit["score"] < 0:
                continue
            candidates[key] = hit

    ranked = sorted(candidates.values(), key=lambda item: item["score"],
                    reverse=True)[:max_candidates]
    for album in ranked[:max_enumerate]:
        try:
            info = playlist_info(album["url"])
        except Exception as exc:
            warnings.append(f"Could not inspect {album.get('title')!r}: {exc}")
            album.setdefault("track_count", 0)
            album.setdefault("duration_seconds", 0)
            album.setdefault("tracks", [])
            continue
        album["title"] = info.get("title") or album.get("title", "")
        album["channel"] = info.get("channel") or album.get("channel", "")
        album["track_count"] = info.get("track_count", 0)
        album["duration_seconds"] = info.get("duration_seconds", 0)
        album["tracks"] = info.get("tracks", [])
        album["tracks_truncated"] = info.get("tracks_truncated", False)

    return {"candidates": ranked, "warnings": warnings}
