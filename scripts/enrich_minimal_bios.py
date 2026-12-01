#!/usr/bin/env python3
"""Minimal, idempotent Greek-Wikipedia biographical enrichment.

One request per MP to ``el.wikipedia.org`` REST summary, then (only when the
lead extract is usable) one DeepSeek call with ``max_tokens=180`` and
``temperature=0``.  Nothing bulky is cached: the distilled fields go into the
persona note and the process keeps only transient HTTP/LLM responses.

The script never sends parliamentary chunks to the LLM.  Wikipedia supplies
external biography only; style/rhetoric remain the deterministic mining
output.

Usage:
    venv/bin/python scripts/enrich_minimal_bios.py \
        --vault-dir data/users/Panos/agents --top-n 100
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and loads .env
import frontmatter  # noqa: E402

from src.config import get_llm_profile  # noqa: E402
from src.llm import LLMTarget, build_chat_client  # noqa: E402
from talos_src.core.agent.persona_prompt_compiler import strip_greek  # noqa: E402

WIKI_SUMMARY = "https://el.wikipedia.org/api/rest_v1/page/summary/"
USER_AGENT = "TalosPersonaResearch/1.0 (academic research; minimal bio enrichment)"
MIN_EXTRACT_CHARS = 80
MAX_EXTRACT_CHARS = 1200
MAX_ANCHOR_WORDS = 65
MAX_ANCHOR_CHARS = 600
MAX_BIO_SUMMARY_WORDS = 65
MAX_BIO_LEAD_WORDS = 22
DEFAULT_MANIFEST = PROJECT_ROOT / "data/validation/split_manifest.json"
DEFAULT_RAG_ROOT = (
    PROJECT_ROOT / "data/parliament_corpus/personas/rag/personas")
DEFAULT_SLEEP = 0.3

_GREEK = re.compile(r"[Ͱ-Ͽἀ-῿]")
_TONE = re.compile(r"[άέήίόύώΆΈΉΊΌΎΏ]")
_CITATION = re.compile(r"\s*\[grpar-[^\]]+\]")
_ARCHIVE_RE = re.compile(
    r"(<details>\s*<summary>\s*Empirical Dossier \(Archived\)\s*"
    r"</summary>.*?)(\s*</details>)", re.DOTALL)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.bio.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def _clip_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return " ".join(words)
    clipped = " ".join(words[:limit])
    for separator in (". ", "; ", ", "):
        index = clipped.rfind(separator)
        if index >= int(len(clipped) * 0.5):
            return clipped[:index].rstrip(" ,;:")
    return clipped.rstrip(" ,;:")


def _one_sentence(text: str) -> str:
    text = " ".join(strip_greek(text).split()).strip(" ,;:")
    if not text:
        return ""
    match = re.search(r"(?<=[.!?])\s+", text)
    sentence = text[:match.start()] if match else text
    sentence = _clip_words(sentence, MAX_BIO_LEAD_WORDS)
    return sentence if sentence.endswith((".", "!", "?", "…")) else sentence + "."


def _bio_summary(text: str) -> str:
    cleaned = " ".join(strip_greek(text).split()).strip(" ,;:")
    return _clip_words(cleaned, MAX_BIO_SUMMARY_WORDS)


def _merge_anchor(bio_lead: str, existing: str) -> str:
    """Prepend the biographical lead and keep the total at most 65 words."""
    lead = _one_sentence(bio_lead)
    existing = " ".join(strip_greek(existing).split()).strip()
    if ("simulated research persona" in existing.lower()
            or existing.lstrip().startswith("#")):
        existing = ""
    if not lead:
        return _clip_words(existing, MAX_ANCHOR_WORDS)
    if not existing:
        return lead
    budget = MAX_ANCHOR_WORDS - len(lead.split())
    if budget <= 0:
        return lead
    tail = _clip_words(existing, budget)
    merged = f"{lead} {tail}".strip()
    merged = _clip_words(merged, MAX_ANCHOR_WORDS)
    return merged[:MAX_ANCHOR_CHARS].rstrip(" ,;:.")


def _accented_name_from_rag(agent_id: str, rag_root: Path) -> str:
    """The most frequent accented speaker name retained in the RAG payload."""
    path = Path(rag_root) / f"{agent_id}.json"
    try:
        chunks = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    names: Counter[str] = Counter()
    for chunk in chunks if isinstance(chunks, list) else ():
        if not isinstance(chunk, dict):
            continue
        metadata = chunk.get("metadata")
        if not isinstance(metadata, dict):
            continue
        name = str(metadata.get("speaker_name") or "").strip()
        if name and _TONE.search(name):
            names[name] += 1
    if not names:
        return ""
    def score(item: tuple[str, int]) -> tuple[int, int, int]:
        name, count = item
        noise = sum(name.count(char) for char in "-–().0123456789")
        return (noise, -count, len(name))
    return min(names.items(), key=score)[0]


def _greek_name(path: Path, metadata: Dict[str, Any],
                body: str, *, agent_id: str = "",
                rag_root: Optional[Path] = None) -> str:
    """The Greek record name used for the one Wikipedia lookup."""
    candidates: List[str] = []
    if agent_id and rag_root is not None:
        accented = _accented_name_from_rag(agent_id, rag_root)
        if accented:
            candidates.append(accented)
    title = str(metadata.get("title") or "").strip()
    if title and _GREEK.search(title):
        candidates.append(title)
    for pattern in (r"Recorded name:\s*([^;\n.]+)",
                    r"Display name in the pack:\s*([^;\n.]+)",
                    r"Display name in the corpus:\s*([^;\n.]+)"):
        match = re.search(pattern, body)
        if match:
            candidates.append(match.group(1).strip())
    for candidate in candidates:
        cleaned = re.sub(r"\s*\([^)]*\)", "", candidate)
        cleaned = _CITATION.sub("", cleaned).strip(" ,;:.")
        if cleaned and _GREEK.search(cleaned):
            return cleaned
    return ""


def _wiki_lookup(name: str, *, timeout: float = 20.0) -> Tuple[Optional[Dict[str, Any]], str]:
    url = WIKI_SUMMARY + urllib.parse.quote(name.replace(" ", "_"))
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if getattr(response, "status", 200) != 200:
                return None, f"http_{getattr(response, 'status', 'unknown')}"
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return None, f"http_{exc.code}"
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return None, f"error_{type(exc).__name__}"
    return payload, ""


def _valid_extract(payload: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    if not payload:
        return "", "no_payload"
    if str(payload.get("type") or "").lower() == "disambiguation":
        return "", "disambiguation"
    extract = str(payload.get("extract") or "").strip()
    if len(extract) < MIN_EXTRACT_CHARS:
        return "", "short_extract"
    return extract[:MAX_EXTRACT_CHARS], ""


def _deepseek_client(user_id: str) -> Tuple[Any, str]:
    profile = get_llm_profile("deepseek")
    from src import auth_keys

    api_key = auth_keys.resolve_llm_api_key(user_id, "deepseek")
    if not api_key:
        raise RuntimeError(
            "no DeepSeek key configured; save one in the Client Key Enclave "
            "or set DEEPSEEK_KEY")
    target = LLMTarget(
        profile=profile.name,
        provider="deepseek",
        base_url=profile.base_url,
        model=profile.model,
        api_key=api_key,
        request_defaults={},
    )
    return build_chat_client(target, timeout=60, max_retries=1), profile.model


def _llm_client(user_id: str, provider: str) -> Tuple[Any, str]:
    if provider == "deepseek":
        return _deepseek_client(user_id)
    from talos_src.core.agent.persona_chat import resolve_chat_client

    return resolve_chat_client(user_id, "default")


SYSTEM_PROMPT = (
    "You extract only verified biographical facts from a Greek Wikipedia "
    "summary. Return strict JSON, never prose outside it."
)
USER_PROMPT = (
    "Extract ONLY verified biographical facts from this Greek Wikipedia "
    "summary (profession/education, party affiliation(s), "
    "ministerial/institutional offices, constituency). Output strict JSON: "
    '{"bio_summary": "Max 65 words in English covering career, party, '
    'offices, constituency.", "bio_lead_sentence": "One crisp English '
    "sentence (<=22 words) identifying who this politician is (party, key "
    'office/profession) for a deliberation persona header."}\n\n'
    "Summary:\n{extract}"
)


def _extract_bio(client: Any, model: str, extract: str) -> Dict[str, str]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": USER_PROMPT.replace("{extract}", extract)},
    ]
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 180,
    }
    try:
        response = client.chat.completions.create(
            **kwargs, response_format={"type": "json_object"})
    except Exception:  # noqa: BLE001 — older DeepSeek endpoints lack JSON mode
        response = client.chat.completions.create(**kwargs)
    raw = (response.choices[0].message.content or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw,
                     flags=re.IGNORECASE | re.DOTALL)
    payload = json.loads(cleaned)
    summary = str(payload.get("bio_summary") or "").strip()
    lead = str(payload.get("bio_lead_sentence") or "").strip()
    if not summary or not lead:
        raise ValueError("DeepSeek response is missing bio fields")
    return {
        "bio_summary": _bio_summary(summary),
        "bio_lead_sentence": _one_sentence(lead),
    }


def _insert_archive_section(body: str, summary: str) -> str:
    section = (
        "## BIOGRAPHICAL CONTEXT (EXTERNAL)\n\n"
        f"- {summary}\n\n"
    )
    match = _ARCHIVE_RE.search(body)
    if match is None:
        return body
    prefix = match.group(1)
    # Idempotent replacement of a previous external-bio section.
    prefix = re.sub(
        r"\n## BIOGRAPHICAL CONTEXT \(EXTERNAL\)\n\n- .*?(?=\n## |\Z)",
        "\n", prefix, flags=re.DOTALL)
    return (body[:match.start()] + prefix.rstrip()
            + "\n\n" + section + body[match.start(2):])


def _mark_miss(note: Path, post: frontmatter.Post, reason: str,
               *, dry_run: bool) -> None:
    metadata = dict(post.metadata or {})
    metadata["bio_enriched"] = False
    metadata["bio_skip_reason"] = reason
    metadata["bio_checked_at"] = _utc_now()
    post.metadata = metadata
    if not dry_run:
        _atomic_text(note, frontmatter.dumps(post) + "\n")


def _apply(note: Path, post: frontmatter.Post, *, summary: str, lead: str,
           source: str, provider: str, model: str,
           dry_run: bool) -> None:
    metadata = dict(post.metadata or {})
    metadata["persona_anchor"] = _merge_anchor(
        lead, str(metadata.get("persona_anchor") or ""))
    metadata["bio_enriched"] = True
    metadata["bio_source"] = source
    metadata["bio_provider"] = provider
    metadata["bio_model"] = model
    metadata["bio_enriched_at"] = _utc_now()
    metadata.pop("bio_skip_reason", None)
    post.metadata = metadata
    post.content = _insert_archive_section(post.content, summary)
    if not dry_run:
        _atomic_text(note, frontmatter.dumps(post) + "\n")


def _note_index(vault: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for note in sorted(vault.rglob("agent.md")):
        try:
            post = frontmatter.load(note)
        except Exception:  # noqa: BLE001
            continue
        metadata = post.metadata or {}
        if metadata.get("type") != "agent-workflow-node":
            continue
        agent_id = str(metadata.get("agent_id") or note.parent.name).strip()
        if agent_id:
            index[agent_id] = note
    return index


def _priority_ids(manifest: Dict[str, Any], limit: int = 20) -> List[str]:
    agents = manifest.get("agents") or {}
    rows = []
    for agent_id, split in agents.items():
        if not isinstance(split, dict):
            continue
        total = int(split.get("train_chunks") or 0) + int(
            split.get("held_out_chunks") or 0)
        rows.append((total, agent_id))
    rows.sort(reverse=True)
    return [agent_id for _, agent_id in rows[:limit]]


def _select(manifest: Dict[str, Any], index: Dict[str, Path],
            top_n: int) -> List[str]:
    agents = manifest.get("agents") or {}
    ranked = sorted(
        (agent_id for agent_id in agents if agent_id in index),
        key=lambda agent_id: (
            -len((agents[agent_id] or {}).get("train_sessions") or []),
            -int((agents[agent_id] or {}).get("train_chunks") or 0),
            agent_id))
    selected = ranked[:max(0, top_n)]
    required = set(_priority_ids(manifest, 20))
    required.update(("afroditi_ktena_agent",
                     "adamantios_karanastasis_agent"))
    for agent_id in sorted(required):
        if agent_id in index and agent_id not in selected:
            selected.append(agent_id)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal Greek-Wikipedia bio enrichment for personas.")
    parser.add_argument("--vault-dir", default="data/users/Panos/agents")
    parser.add_argument(
        "--manifest", default=str(DEFAULT_MANIFEST),
        help="split_manifest.json from scripts/mine_persona_vectors.py")
    parser.add_argument(
        "--rag-root", default=str(DEFAULT_RAG_ROOT),
        help="Per-persona RAG payloads for accented speaker names")
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--agents", default="",
                        help="Optional comma-separated ids for a test run")
    parser.add_argument("--user", default="Panos",
                        help="User scope for the synthesis key")
    parser.add_argument(
        "--provider", choices=("deepseek", "active"), default="deepseek",
        help="deepseek = public API; active = configured lab profile")
    parser.add_argument("--sleep", type=float, default=DEFAULT_SLEEP)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--dry-run", action="store_true",
                        help="Select and look up names without LLM calls/writes")
    parser.add_argument("--force", action="store_true",
                        help="Re-enrich notes even if bio_enriched is true")
    parser.add_argument("--report", default="",
                        help="Optional compact JSON summary path")
    args = parser.parse_args()

    vault = Path(args.vault_dir).expanduser().resolve()
    rag_root = Path(args.rag_root).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"split manifest is not readable: {manifest_path} ({exc}); "
            "run scripts/mine_persona_vectors.py --split-validation first")
    index = _note_index(vault)
    if args.agents.strip():
        selected = [item.strip() for item in args.agents.split(",")
                    if item.strip()]
    else:
        selected = _select(manifest, index, args.top_n)
    missing = [agent_id for agent_id in selected if agent_id not in index]
    if missing:
        raise SystemExit("missing notes: " + ", ".join(sorted(missing)))

    client = model = None
    if not args.dry_run:
        try:
            client, model = _llm_client(args.user, args.provider)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"DeepSeek is not usable: {exc}")

    counts = {
        "selected": len(selected),
        "enriched": 0,
        "skipped_existing": 0,
        "skipped_miss": 0,
        "errors": 0,
    }
    details: List[Dict[str, str]] = []
    print(f"Selected {len(selected)} persona(s)")
    for position, agent_id in enumerate(selected, start=1):
        note = index[agent_id]
        post = frontmatter.load(note)
        metadata = dict(post.metadata or {})
        if metadata.get("bio_enriched") is True and not args.force:
            counts["skipped_existing"] += 1
            details.append({"agent_id": agent_id, "status": "existing"})
            print(f"[{position}/{len(selected)}] {agent_id}: already enriched")
            continue
        body = post.content
        name = _greek_name(
            note, metadata, body, agent_id=agent_id, rag_root=rag_root)
        if not name:
            counts["skipped_miss"] += 1
            details.append({"agent_id": agent_id, "status": "no_greek_name"})
            _mark_miss(note, post, "no_greek_name", dry_run=args.dry_run)
            print(f"[{position}/{len(selected)}] {agent_id}: no Greek name")
            continue
        payload, http_error = _wiki_lookup(name, timeout=args.timeout)
        extract, extract_error = _valid_extract(payload)
        if not extract:
            reason = http_error or extract_error or "no_extract"
            counts["skipped_miss"] += 1
            details.append({"agent_id": agent_id, "status": reason})
            _mark_miss(note, post, reason, dry_run=args.dry_run)
            print(f"[{position}/{len(selected)}] {agent_id}: {reason}")
            time.sleep(max(0.0, args.sleep))
            continue
        source = WIKI_SUMMARY + urllib.parse.quote(
            name.replace(" ", "_"))
        if args.dry_run:
            print(f"[{position}/{len(selected)}] {agent_id}: extract "
                  f"{len(extract)} chars -> would call DeepSeek")
            details.append({"agent_id": agent_id, "status": "ready",
                            "name": name})
            time.sleep(max(0.0, args.sleep))
            continue
        try:
            bio = _extract_bio(client, model or "deepseek-chat", extract)
            _apply(note, post, summary=bio["bio_summary"],
                   lead=bio["bio_lead_sentence"], source=source,
                   provider=args.provider, model=model or "default",
                   dry_run=False)
            counts["enriched"] += 1
            details.append({"agent_id": agent_id, "status": "enriched"})
            print(f"[{position}/{len(selected)}] {agent_id}: enriched")
        except Exception as exc:  # noqa: BLE001 — one MP is not the batch
            counts["errors"] += 1
            details.append({"agent_id": agent_id,
                            "status": f"error:{type(exc).__name__}"})
            print(f"[{position}/{len(selected)}] {agent_id}: "
                  f"{type(exc).__name__}: {exc}")
        time.sleep(max(0.0, args.sleep))

    print("\n" + json.dumps(counts, ensure_ascii=False))
    if args.report:
        _atomic_json(Path(args.report).expanduser().resolve(), {
            "generated_at": _utc_now(),
            "vault": str(vault),
            "manifest": str(manifest_path),
            "counts": counts,
            "agents": details,
        })


if __name__ == "__main__":
    main()
