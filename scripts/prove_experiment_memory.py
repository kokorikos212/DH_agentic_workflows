#!/usr/bin/env python3
"""Prove the experiment memory audit end to end: one real lap, one sidecar.

Not product code. Creates a temp project with a triad of agent notes, a
scenario and a schema canvas, seeds one agent's real Qdrant store with a
record written in the topic's words, starts a real loopback OpenAI-compatible
HTTP server, points the engine config at it, and drives the existing
``POST /api/discourse/experiments/run`` route through the real FastAPI app.
Then it reads the run's log and memory sidecar from disk and prints one JSON
summary::

    {"ok": true, "turns": 6, "callouts": 6, "sidecar_rows": 6,
     "retrieved_rows": ..., "log_path": "...", ...}

Every call is real where it matters: the provider transport is a loopback
socket, the store is local Qdrant, and the embedder is the real MiniLM. Only
the provider's reply text is a stand-in (as in the loopback tests).

Run with the repo's venv::

    venv/bin/python scripts/prove_experiment_memory.py [--keep]

Exits non-zero when the run fails or the file's counts disagree.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tests.deliberation_stub import LoopbackServer  # noqa: E402

DECISION = "Decide the fate of the harbour."
AGENTS = (("alpha", "Alpha"), ("beta", "Beta"), ("gamma", "Gamma"))


def _agent_note(path: Path, agent_id: str, label: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        f"type: agent-workflow-node\nagent_id: {agent_id}\ntitle: {label}\n"
        "model: default\ntemperature: 0.3\n"
        "---\n\n"
        f"{body}\n",
        encoding="utf-8",
    )


def _canvas(path: Path, refs: list[str], edges: list[tuple[int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "nodes": [
            {"id": f"n{index}", "type": "file", "file": ref,
             "x": 0, "y": 0, "width": 300, "height": 200}
            for index, ref in enumerate(refs, start=1)
        ],
        "edges": [
            {"id": f"e{index}", "fromNode": f"n{source}",
             "toNode": f"n{target}"}
            for index, (source, target) in enumerate(edges, start=1)
        ],
    }), encoding="utf-8")


def _seed_vault(vault: Path) -> None:
    cast = vault / "04_Workflows" / "cast"
    for agent_id, label in AGENTS:
        _agent_note(cast / f"{agent_id}.md", agent_id, label,
                    f"You are {label}, a deliberator.")
    _canvas(
        vault / "EXPERIMENTS" / "Schemas" / "triad.canvas",
        [f"04_Workflows/cast/{agent_id}.md" for agent_id, _ in AGENTS],
        [(1, 2), (2, 3), (3, 1)],
    )
    scenario = vault / "EXPERIMENTS" / "Senarios" / "Harbour.md"
    scenario.parent.mkdir(parents=True, exist_ok=True)
    scenario.write_text(
        "---\n"
        "type: experiment-topic\n"
        "title: Harbour\n"
        "---\n\n"
        "# Harbour\n\n"
        "## Experiment topic\n\n"
        f"{DECISION}\n",
        encoding="utf-8",
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="prove_experiment_memory",
        description="Run one real experiment lap and audit its memory sidecar.")
    parser.add_argument("--keep", action="store_true",
                        help="keep the temp project root for inspection")
    args = parser.parse_args(argv)

    root = Path(tempfile.mkdtemp(prefix="talos-experiment-proof-"))
    vault = (root / "data" / "users" / "alice" / "projects" / "proof"
             / "Verse" / "02.research_vault")
    _seed_vault(vault)

    try:
        with LoopbackServer() as stub:
            stub.state.active_reply = lambda prompt, n: f"Proof reply {n}."

            # Import after the stub listens: importing the app pins the engine
            # paths and loads the repo .env, so the overrides below must land
            # on the live config object, not on os.environ before import.
            import app as app_module  # noqa: F401 — binds talos_src
            from src.config import config as engine_config

            engine_config.project_root = root
            engine_config.llm_provider = "deepseek"
            engine_config.llm_api_key = "loopback-key"
            engine_config.llm_base_url = stub.base_url
            engine_config.llm_model = "deepseek-chat"

            from fastapi.testclient import TestClient

            from talos_src.core.experiment.logbook import read_memory_sidecar
            from talos_src.core.rag.schemas import MemoryChunk
            from talos_src.core.rag.vector_store import (
                agent_store_path,
                get_store,
                reset_stores,
            )

            get_store(agent_store_path("alice", "alpha")).replace_agent(
                "alpha",
                [MemoryChunk(
                    chunk_id="alpha-harbour-01", agent_id="alpha",
                    topic="Harbour", stance="for",
                    text=DECISION, metadata={})])

            client = TestClient(app_module.app)
            response = client.post(
                "/api/discourse/experiments/run",
                json={"user_id": "alice", "project_id": "proof",
                      "scenario": "Harbour", "schema": "triad"})
            events = [json.loads(line)
                      for line in response.text.splitlines() if line]
            final = events[-1]

            log = vault / str(final.get("log_path") or "")
            raw = log.read_text(encoding="utf-8") if log.is_file() else ""
            rows = read_memory_sidecar(log) if log.is_file() else []
            turns = [event for event in events
                     if event.get("type") == "turn"]

            summary = {
                "ok": bool(final.get("ok")),
                "status": final.get("status"),
                "turns": len(turns),
                "callouts": raw.count("Memory · automatic"),
                "sidecar_rows": len(rows),
                "retrieved_rows": sum(
                    1 for row in rows
                    if (row.get("trace") or {}).get("reason") == "retrieved"),
                "log_path": str(log),
                "root": str(root),
            }

            problems = []
            if not summary["ok"]:
                problems.append(
                    f"run failed: {final.get('error') or 'no error text'}")
            if summary["turns"] != 2 * len(AGENTS):
                problems.append(
                    f"expected {2 * len(AGENTS)} turn events, "
                    f"got {summary['turns']}")
            if summary["sidecar_rows"] != 2 * len(AGENTS):
                problems.append(
                    f"expected {2 * len(AGENTS)} sidecar rows, "
                    f"got {summary['sidecar_rows']}")
            if summary["callouts"] != summary["sidecar_rows"]:
                problems.append(
                    "callouts in the log do not match sidecar rows")
            if summary["retrieved_rows"] == 0:
                problems.append(
                    "the seeded store never produced a retrieved trace")

            summary["checks"] = {
                "ok": not problems,
                "problems": problems,
            }
            print(json.dumps(summary, indent=2))

            reset_stores()
            return 0 if not problems else 1
    finally:
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
