#!/usr/bin/env python3
"""One-turn live smoke test for the active LLM profile.

Runs against the real endpoint selected by ``LLM_PROFILE`` (or ``--profile``)
and checks the four things a provider rewire can silently break:

1. the configured model id is actually served by the endpoint,
2. a Greek UTF-8 reply arrives at ``temperature=0``,
3. persona-memory retrieval injects real RAG context into the prompt,
4. OpenAI-compatible tool calling returns a ``search_persona_memory`` call.

No chat content is written to disk.  Exit status is 0 only when every check
passes; a missing credential, unreachable endpoint or malformed tool call is
reported as a failure rather than a traceback.

Usage::

    venv/bin/python scripts/smoke_llm_provider.py
    venv/bin/python scripts/smoke_llm_provider.py --profile gemma
    venv/bin/python scripts/smoke_llm_provider.py --json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
talos_src = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = talos_src
_spec.loader.exec_module(talos_src)

from talos_src import paths  # noqa: E402

paths.bind_engine_paths()

GREEK_REPLY_SYSTEM = (
    "Απάντησε στα ελληνικά, σε μία σύντομη παράγραφο. "
    "Χρησιμοποίησε μόνο τις πληροφορίες του πλαισίου που σου δίνεται."
)
GREEK_MIN_CHARS = 20


def _has_greek(text: str) -> bool:
    return any("Ͱ" <= character <= "Ͽ"
               or "ἀ" <= character <= "῿"
               for character in text)


def _result(checks: List[Dict[str, Any]], name: str, ok: bool,
            detail: str = "") -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}"
          + (f" — {detail}" if detail else ""))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smoke_llm_provider",
        description="Live connectivity, Greek UTF-8, RAG and tool-calling "
                    "probe for the active LLM profile.")
    parser.add_argument("--profile", default="",
                        help="override LLM_PROFILE (qwen|gemma|deepseek|hf)")
    parser.add_argument("--user", default="Panos",
                        help="user whose saved keys/profile are resolved")
    parser.add_argument("--agent", default="dr_eleanor_vance",
                        help="persona whose memory is injected as RAG context")
    parser.add_argument("--query", default="education funding",
                        help="retrieval query and tool-call probe query")
    parser.add_argument("--no-rag", action="store_true",
                        help="skip persona-memory retrieval")
    parser.add_argument("--json", dest="json_out", action="store_true",
                        help="print a machine-readable summary last")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.profile:
        # Must happen before src.config is imported: Config reads the
        # profile at construction time.
        os.environ["LLM_PROFILE"] = args.profile.strip().lower()

    env_note = "not loaded; using the process environment"
    try:
        from src.config import config as engine_config

        engine_config.load_env()
        env_note = "loaded"
    except Exception as exc:  # noqa: BLE001 — the environment may carry keys
        engine_config = None
        env_note = f"not loaded ({exc}); using the process environment"

    from src.llm import build_chat_client, resolve_llm_target
    from talos_src.core.agent.tools.rag_tools import (
        MEMORY_TOOL_NAME,
        build_bound_memory_tool,
    )

    print(f"Environment: {env_note}")
    target = resolve_llm_target(args.user)
    checks: List[Dict[str, Any]] = []
    print(f"Profile:     {target.profile} ({target.base_url})")
    print(f"Model:       {target.model}")
    print(f"Credential:  {'configured' if target.configured else 'MISSING'}"
          f" ({target.key_label})")
    if target.request_defaults:
        print(f"Request:     {json.dumps(target.request_defaults)}")
    if not target.configured:
        _result(checks, "credential", False,
                "set LLM_API_KEY (or HF_TOKEN for the hf profile)")
        _finish(checks, args.json_out)
        return 2

    try:
        client = build_chat_client(target)

        # ── 1. the model is served ──────────────────────────────────────
        try:
            served = [model.id for model in client.models.list().data]
            _result(checks, "endpoint.models",
                    target.model in served,
                    f"served: {', '.join(served) or '(none)'}")
        except Exception as exc:  # noqa: BLE001 — the probe reports it
            _result(checks, "endpoint.models", False, str(exc))

        # ── 2. RAG context from a real persona store ────────────────────
        context_text = ""
        rag_reason = "skipped"
        if not args.no_rag:
            try:
                from talos_src.core.rag.service import search_memory

                retrieval = search_memory(
                    user_id=args.user, agent_id=args.agent,
                    query=args.query, top_k=3)
                rag_reason = retrieval.reason
                context_text = "\n".join(
                    f"[{chunk.chunk_id}] {chunk.text}"
                    for chunk in retrieval.chunks)
                _result(checks, "rag.retrieval", bool(retrieval.chunks),
                        f"{rag_reason}, {len(retrieval.chunks)} chunk(s) "
                        f"for {args.agent}")
            except Exception as exc:  # noqa: BLE001 — no store must not abort
                rag_reason = f"error: {exc}"
                _result(checks, "rag.retrieval", False, rag_reason)

        if not context_text:
            # The retrieval path is optional; the injection path is not.
            context_text = (
                "[smoke-context-1] Η χρηματοδότηση της δημόσιας εκπαίδευσης "
                "είναι το ζητούμενο θέμα αυτής της δοκιμής.")
            print("INFO  rag.injection — using a synthetic context chunk")

        # ── 3. Greek UTF-8 reply at temperature 0 ───────────────────────
        prompt = (
            "Πλαίσιο (αποσπάσματα από το αρχείο της περσόνας):\n"
            f"{context_text}\n\n"
            f"Ερώτηση: Ποια είναι η θέση σου για το θέμα «{args.query}»; "
            "Απάντησε σε μία παράγραφο και ανέφερε το αναγνωριστικό του "
            "αποσπάσματος σε αγκύλες.")
        try:
            response = client.chat.completions.create(
                model=target.model,
                messages=[
                    {"role": "system", "content": GREEK_REPLY_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=600,
            )
            message = response.choices[0].message
            reply = (message.content or "").strip()
            greek = _has_greek(reply) and len(reply) >= GREEK_MIN_CHARS
            _result(checks, "chat.greek_utf8", greek,
                    f"{len(reply)} chars, finish="
                    f"{response.choices[0].finish_reason}")
            if reply:
                print(f"      reply: {reply[:280]}")
        except Exception as exc:  # noqa: BLE001 — the probe reports it
            _result(checks, "chat.greek_utf8", False, str(exc))

        # ── 4. tool calling, against the real TOOL_REGISTRY schema ──────
        try:
            from talos_src.core.agent.registry import TOOL_REGISTRY

            tool_target = resolve_llm_target(
                args.user, require_tools=True)
            tool_client = (
                client if tool_target.base_url == target.base_url
                and tool_target.model == target.model
                else build_chat_client(tool_target))
            if tool_target.profile != target.profile:
                print(f"INFO  tools.profile — {target.profile} cannot call "
                      f"tools; using {tool_target.profile} "
                      f"({tool_target.model})")
            tool_schema = next(
                (definition for definition in TOOL_REGISTRY.get_definitions()
                 if definition.get("function", {}).get("name")
                 == MEMORY_TOOL_NAME),
                None)
            if tool_schema is None:
                tool_schema = build_bound_memory_tool()
            tool_response = tool_client.chat.completions.create(
                model=tool_target.model,
                messages=[{
                    "role": "user",
                    "content": (
                        f"You must call the {MEMORY_TOOL_NAME} tool with "
                        f"agent_id {args.agent!r} and query "
                        f"{args.query!r} before answering. Do not answer "
                        "yet."),
                }],
                tools=[tool_schema],
                tool_choice="auto",
                temperature=0.0,
                max_tokens=200,
            )
            calls = getattr(
                tool_response.choices[0].message, "tool_calls", None) or []
            matching = [
                call for call in calls
                if call.function.name == MEMORY_TOOL_NAME
                and "query" in (call.function.arguments or "")]
            _result(checks, "tools.search_persona_memory",
                    bool(matching),
                    f"{len(calls)} call(s)"
                    + (f", {matching[0].function.arguments[:120]}"
                       if matching else ""))
        except Exception as exc:  # noqa: BLE001 — the probe reports it
            _result(checks, "tools.search_persona_memory", False, str(exc))
    finally:
        # Close the embedded vector store before interpreter teardown;
        # otherwise qdrant's finalizer prints an ImportError traceback.
        try:
            from talos_src.core.rag.vector_store import reset_stores

            reset_stores()
        except Exception:  # noqa: BLE001 — teardown noise only
            pass

    return _finish(checks, args.json_out)


def _finish(checks: List[Dict[str, Any]], json_out: bool) -> int:
    failed = [check for check in checks if not check["ok"]]
    if json_out:
        print(json.dumps({"ok": not failed, "checks": checks},
                         ensure_ascii=False))
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed"
          + ("" if not failed else
             f" — failed: {', '.join(c['check'] for c in failed)}"))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
