#!/usr/bin/env python3
"""Real browser E2E for the deliberation provenance and spatial-canvas UI.

Not product code. Builds nothing: it expects ``dist/`` to contain the app and
the proof pages (``cd frontend && npm run build``). It creates a temp
``TALOS_PROJECT_ROOT`` with a real scheme, persona notes, an Obsidian canvas
and real embedded persona archives, starts the real app against the repo's
loopback OpenAI-compatible server, and drives headless Chrome over CDP.

Run with the repo's venv::

    venv/bin/python frontend/scripts/verify_deliberation_provenance.py

Prints one JSON object ``{ok, checks, screenshots}`` and exits non-zero on a
failed check.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import websockets

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from prove_memory_ui import (  # noqa: E402
    CDP, free_port, page_ws_url, port_free, tcp_reachable, wait_ready,
)
from tests.deliberation_stub import LoopbackServer, LoopbackState  # noqa: E402

SHOTS = REPO / "artifacts" / "deliberation-provenance-proof"
APP_PORT = 7872
CHROME_FLAGS = [
    "--headless=new", "--no-sandbox", "--disable-gpu",
    "--disable-dev-shm-usage", "--window-size=1280,1400",
]
VAULT_REL = Path("data/users/proof/projects/proof/Verse/02.research_vault")
SCHEME_REL = "04_Workflows/parliamentary_deliberation/deliberation_scheme1.md"

SCHEME_MD = """| Turn | Persona | Dialectical Move | Target Concept | Primary Ontology Link |
| --- | --- | --- | --- | --- |
| 1 | Habermas | Initial Stance | Legitimacy | ibis:Position |
| 2 | Wittgenstein | Lateral Reframe | Language Games | ibis:reframes |
"""

HABERMAS_NOTE = """---
type: agent-workflow-node
agent_id: "Habermas"
title: "Jürgen Habermas"
pipeline: "deliberation"
model: "test-model"
temperature: 0.7
seed: 42
top_p: 0.8
max_tokens: 120
---
You are Jürgen Habermas. Defend communicative action and validity claims.
"""

WITTGENSTEIN_NOTE = """---
type: agent-workflow-node
agent_id: "Wittgenstein"
title: "Ludwig Wittgenstein"
pipeline: "deliberation"
model: "test-model"
temperature: 0.3
---
You are Ludwig Wittgenstein. Reframe the dispute as a language game.
"""

CANVAS = {
    "nodes": [
        {"id": "grp-debate", "type": "group", "label": "Party Debate",
         "x": 0, "y": 0, "width": 1100, "height": 600},
        {"id": "n-habermas", "type": "file",
         "file": "04_Workflows/parliamentary_deliberation/Habermas.md",
         "x": 40, "y": 80, "width": 300, "height": 200},
        {"id": "n-wittgenstein", "type": "file",
         "file": "04_Workflows/parliamentary_deliberation/Wittgenstein.md",
         "x": 600, "y": 80, "width": 300, "height": 200},
        {"id": "n-note", "type": "text", "text": "Spatial proof note",
         "x": 40, "y": 380, "width": 860, "height": 140},
        # A second card for the same persona: one agent, one cell.
        {"id": "n-habermas-2", "type": "file",
         "file": "04_Workflows/parliamentary_deliberation/Habermas.md",
         "x": 40, "y": 700, "width": 300, "height": 200},
        {"id": "n-spacer", "type": "text", "text": "Spacer below the fold",
         "x": 40, "y": 1200, "width": 300, "height": 100},
    ],
    "edges": [
        {"id": "e-1", "fromNode": "n-habermas", "toNode": "n-wittgenstein",
         "fromSide": "right", "toSide": "left", "label": "respondsTo"},
    ],
}


# ── Project fixture ─────────────────────────────────────────────────────────

def bind_backend() -> None:
    """Load this repo's ``src/`` as ``talos_src`` and bind the engine roots.

    Mirrors ``scripts/rag_ingest.py``: the name ``src`` on ``sys.path`` belongs
    to the vendored Digital_Humanities engine, so the studio backend is only
    ever imported under its alias.
    """
    if "talos_src" in sys.modules:
        return
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "talos_src", REPO / "src" / "__init__.py",
        submodule_search_locations=[str(REPO / "src")])
    module = importlib.util.module_from_spec(spec)
    sys.modules["talos_src"] = module
    spec.loader.exec_module(module)
    from talos_src import paths
    paths.bind_engine_paths()


def seed_project(root: Path) -> None:
    """Write the vault and seed the real embedded persona archives."""
    vault = root / VAULT_REL
    scheme_dir = vault / "04_Workflows" / "parliamentary_deliberation"
    scheme_dir.mkdir(parents=True, exist_ok=True)
    (vault / SCHEME_REL).write_text(SCHEME_MD, encoding="utf-8")
    (scheme_dir / "Habermas.md").write_text(HABERMAS_NOTE, encoding="utf-8")
    (scheme_dir / "Wittgenstein.md").write_text(
        WITTGENSTEIN_NOTE, encoding="utf-8")
    (scheme_dir / "party_debate.canvas").write_text(
        json.dumps(CANVAS, indent=2), encoding="utf-8")

    os.environ["TALOS_PROJECT_ROOT"] = str(root)
    os.environ["TALOS_RAG_ENABLED"] = "true"
    os.environ.setdefault("TALOS_RAG_MIN_SCORE", "0.0")
    os.environ.setdefault("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")

    bind_backend()
    from src.config import config as dh_config
    from talos_src.core.rag.schemas import MemoryChunk
    from talos_src.core.rag.vector_store import agent_store_path, get_store

    dh_config.project_root = root
    get_store(agent_store_path("proof", "Habermas")).replace_agent(
        "Habermas", [MemoryChunk(
            chunk_id="Habermas-001", agent_id="Habermas",
            topic="Legitimacy", stance="support",
            text="Legitimacy requires communicative power.",
            metadata={"sitting_date": "2024-01-01"})])
    get_store(agent_store_path("proof", "Wittgenstein")).replace_agent(
        "Wittgenstein", [MemoryChunk(
            chunk_id="Wittgenstein-001", agent_id="Wittgenstein",
            topic="Language Games", stance="reframe",
            text="Meaning is use in a language game.",
            metadata={"sitting_date": "2024-01-01"})])
    # Embedded Qdrant locks its directory: the app process must be able to
    # open these stores, so the harness closes its handles before it starts.
    from talos_src.core.rag.vector_store import reset_stores
    reset_stores()


def write_apopsis_fixture(root: Path, run_dir: str) -> None:
    """Write a real receipt/scores pair into a finished run's folder."""
    folder = root / VAULT_REL / run_dir
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "apopsis_receipt.json").write_text(json.dumps({
        "version": "apopsis-client-v0",
        "run_id": "proof-run",
        "transport": "http",
        "import_id": "import-proof",
        "positions": {
            "1": "urn:apopsis:position:proof:001",
            "2": "urn:apopsis:position:proof:002",
        },
        "status": "scored",
        "warnings": [],
    }), encoding="utf-8")
    (folder / "scores.json").write_text(json.dumps({
        "scores": [
            {"turn_index": 1, "acceptance": 0.72, "quality": 0.0},
            {"turn_index": 2, "acceptance": 0.5},
        ],
        # An unmatched row for a turn that does exist must never overwrite
        # that turn's matched score on the card.
        "unmatched": [{"turn_index": 1, "acceptance": 0.9, "quality": 0.9}],
    }), encoding="utf-8")


# ── App lifecycle ───────────────────────────────────────────────────────────

def start_app(root: Path, base_url: str, log_path: Path, port: int):
    """Start the real app on loopback with the proof provider."""
    env = os.environ.copy()
    env.update({
        "TALOS_PROJECT_ROOT": str(root),
        "PYTHONPATH": str(REPO),
        "LLM_PROVIDER": "deepseek",
        "LLM_API_KEY": "loopback-key",
        "LLM_BASE_URL": base_url,
        "LLM_MODEL": "test-model",
        "TALOS_RAG_ENABLED": "true",
        "TALOS_RAG_MIN_SCORE": "0.0",
        "TALOS_RAG_MIN_TOKEN_CAPITAL": "0",
    })
    log = log_path.open("wb")
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
    return process, log


def start_chrome(profile: Path, debug_port: int, url: str):
    return subprocess.Popen([
        shutil.which("google-chrome") or "chromium",
        *CHROME_FLAGS,
        f"--remote-debugging-port={debug_port}",
        f"--user-data-dir={profile}",
        url,
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def http_json(base: str, path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def read_manifest(base: str, run_dir: str) -> dict:
    rel_path = f"Verse/02.research_vault/{run_dir}/run.json"
    query = urllib.parse.urlencode({
        "user_id": "proof", "project_id": "proof", "rel_path": rel_path})
    response = http_json(base, f"/api/files/read?{query}")
    if not response.get("ok"):
        raise RuntimeError(f"run.json read failed: {response}")
    return json.loads(response["content"])


# ── CDP helpers ─────────────────────────────────────────────────────────────

async def fill(cdp: CDP, selector: str, value: str) -> None:
    script = (
        "(() => { const el = document.querySelector(" + json.dumps(selector)
        + "); if (!el) return false;"
        "const proto = el instanceof HTMLTextAreaElement"
        " ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;"
        "const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;"
        "setter.call(el, " + json.dumps(value) + ");"
        "el.dispatchEvent(new Event('input', {bubbles: true}));"
        "return true; })()")
    if not await cdp.evaluate(script):
        raise RuntimeError(f"{selector} is not in the page")


async def ensure_visible(cdp: CDP, selector: str) -> None:
    await cdp.evaluate(
        "document.querySelector(" + json.dumps(selector)
        + ")?.scrollIntoView({block: 'center'})")


async def open_deliberation_settings(cdp: CDP) -> None:
    """Reopen the setup column after a run collapsed it for the live view."""
    if await cdp.evaluate(
            "document.querySelector('#deliberation-settings-toggle') !== null"):
        await cdp.click("#deliberation-settings-toggle")
        await cdp.wait_for(
            "document.querySelector('#deliberation-topic') !== null",
            timeout=30)


async def duplicate_ids(cdp: CDP) -> list[str]:
    return await cdp.evaluate(
        "(() => { const ids = [...document.querySelectorAll("
        "'#workflow-spatial-view [id], #deliberation-monitor [id], "
        "[data-inline-chat-cell] [id]')].map(el => el.id);"
        "const seen = new Set(); const dup = [];"
        "for (const id of ids) { if (seen.has(id)) dup.push(id);"
        "seen.add(id); } return dup; })()")


async def evaluate_async(cdp: CDP, expression: str):
    """Evaluate an expression that returns a Promise and await it."""
    result = await cdp.call("Runtime.evaluate", {
        "expression": expression, "returnByValue": True,
        "awaitPromise": True})
    if "exceptionDetails" in result:
        raise RuntimeError(
            f"JS exception in {expression[:80]!r}: "
            f"{result['exceptionDetails']}")
    return result.get("result", {}).get("value")


# ── Proof steps ─────────────────────────────────────────────────────────────

async def run_fixture(cdp: CDP, base: str, checks: list[str]) -> None:
    await cdp.call("Page.navigate", {"url": f"{base}/proof/turn-fixture.html"})
    await cdp.wait_for("document.querySelector('#turn-fixture-new') !== null",
                       timeout=60)
    verified = await cdp.evaluate(
        "document.querySelector('[data-evidence-id=\"evidence-7\"]')"
        "?.innerText ?? ''")
    if "evidence-7" not in verified:
        raise RuntimeError(f"verified evidence chip missing: {verified!r}")
    if not await cdp.evaluate(
            "document.querySelector('[data-rejected-evidence-id=\"evidence-9\"]')"
            " !== null"):
        raise RuntimeError("rejected evidence chip missing")
    if not await cdp.evaluate(
            "document.querySelector('[data-retrieval-chunk=\"Habermas-001\"]')"
            " !== null"):
        raise RuntimeError("retrieval chunk chip missing")
    if not await cdp.evaluate(
            "document.querySelector('#turn-fixture-old "
            "[data-evidence-row]') === null"):
        raise RuntimeError("an old envelope rendered an evidence row")
    checks.append(
        "evidence and retrieval chips render; an old envelope stays empty")
    await cdp.screenshot(SHOTS / "01-evidence-chips.png")


async def run_provenance(
    cdp: CDP, base: str, root: Path, run_dir: str, payload: dict,
    checks: list[str],
) -> None:
    await cdp.click("#deliberation-tab-provenance")
    state = await cdp.evaluate(
        "document.querySelector('#deliberation-memory-state')?.innerText")
    if state != "Memory on":
        raise RuntimeError(f"provenance memory state is {state!r}")
    digest = await cdp.evaluate(
        "document.querySelector('#deliberation-digest')?.dataset.digest")
    truncated = await cdp.evaluate(
        "document.querySelector('#deliberation-digest')?.innerText")
    if not digest or len(truncated) != 16 or not digest.startswith(truncated):
        raise RuntimeError(
            f"digest badge is inconsistent: {digest!r} / {truncated!r}")
    if digest != payload["memory"]["snapshot_digest"]:
        raise RuntimeError("the UI digest differs from run.json")
    if not await cdp.evaluate(
            "/^[0-9a-f]{64}$/.test(document.querySelector("
            "'#deliberation-roster-Habermas')?.dataset.promptSha256 ?? '')"):
        raise RuntimeError("the Habermas prompt hash is not a full sha256")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-roster-Habermas')"
            "?.innerText.includes('seed 42')"):
        raise RuntimeError("the Habermas seed is not shown")
    if await cdp.evaluate(
            "document.querySelector('#deliberation-roster-Habermas')"
            "?.innerText.includes('not set')"):
        raise RuntimeError("the Habermas generation parameters report not set")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-roster-Wittgenstein')"
            "?.innerText.includes('seed not set')"):
        raise RuntimeError("the Wittgenstein null seed is not shown as not set")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-turn-1 "
            "[data-retrieval-chunk=\"Habermas-001\"]') !== null"):
        raise RuntimeError("turn 1 is missing its Habermas-001 chunk")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-turn-2 "
            "[data-retrieval-chunk=\"Wittgenstein-001\"]') !== null"):
        raise RuntimeError("turn 2 is missing its Wittgenstein-001 chunk")
    checks.append(
        "provenance shows digest, per-agent hashes/params and per-turn chunk ids")
    await cdp.screenshot(SHOTS / "05-provenance.png")

    # ── reader states: pending, malformed, valid ───────────────────────────
    missing = await evaluate_async(
        cdp,
        "window.__talosReadManifest('proof', 'proof', "
        "'04_Workflows/parliamentary_deliberation/runs/does-not-exist')")
    if missing.get("state") != "pending":
        raise RuntimeError(f"a missing manifest is not pending: {missing}")
    broken_dir = (root / VAULT_REL / "04_Workflows"
                  / "parliamentary_deliberation" / "runs" / "broken")
    broken_dir.mkdir(parents=True)
    (broken_dir / "run.json").write_text("{not json", encoding="utf-8")
    bad = await evaluate_async(
        cdp,
        "window.__talosReadManifest('proof', 'proof', "
        "'04_Workflows/parliamentary_deliberation/runs/broken')")
    if bad.get("state") != "error":
        raise RuntimeError(f"a malformed manifest is not an error: {bad}")
    ok = await evaluate_async(
        cdp,
        "window.__talosReadManifest('proof', 'proof', "
        + json.dumps(run_dir) + ")")
    if ok.get("state") != "ok" or (
            ok["manifest"]["memory"]["snapshot_digest"] != digest):
        raise RuntimeError(f"the valid manifest read is wrong: {ok}")

    # A syntactically valid JSON object with the wrong nested shapes must be
    # refused, not handed to the panel where `digest.slice` would crash it.
    shape_dir = (root / VAULT_REL / "04_Workflows"
                 / "parliamentary_deliberation" / "runs" / "shape")
    shape_dir.mkdir(parents=True)
    (shape_dir / "run.json").write_text(json.dumps({
        "run_id": "shape-1",
        "memory": {"enabled": True, "snapshot_digest": 123,
                   "retrievals": "nope"},
    }), encoding="utf-8")
    shape = await evaluate_async(
        cdp,
        "window.__talosReadManifest('proof', 'proof', "
        "'04_Workflows/parliamentary_deliberation/runs/shape')")
    if shape.get("state") != "error":
        raise RuntimeError(
            f"a malformed nested manifest is not an error: {shape}")
    checks.append(
        "manifest reader distinguishes pending, malformed and valid files")

    if await cdp.evaluate(
            "document.querySelector('#deliberation-turn-1 "
            "[data-retrieval-chunk=\"Wittgenstein-001\"]') !== null"):
        raise RuntimeError(
            "turn 1 leaked the observer's chunk as an active retrieval")
    # A closed <details> hides its list from innerText; textContent sees it.
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-turn-1 "
            "[data-observer-retrievals]')?.textContent.includes('Wittgenstein')"):
        raise RuntimeError("turn 1 lost its collapsed observer retrieval")
    checks.append(
        "observer traces stay private and collapsed under the turn")


async def run_stale_manifest(cdp: CDP, base: str,
                             checks: list[str]) -> None:
    """Force a previous run's delayed manifest read to race the next run."""
    await cdp.evaluate("window.__talosSlowReads = true")
    await open_deliberation_settings(cdp)
    await cdp.click("#deliberation-memory-enabled")  # current on -> off
    await cdp.wait_for(
        "document.querySelector('#deliberation-preview-memory')"
        "?.innerText === 'Memory off'", timeout=60)
    await cdp.click("#deliberation-start")
    await cdp.wait_for(
        "document.querySelector('#deliberation-status')"
        "?.innerText === 'completed'", timeout=90)
    old_dir = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor').dataset.runDir")
    old_payload = read_manifest(base, old_dir)
    old_digest = old_payload["memory"]["snapshot_digest"]

    # Record every digest the panel shows while the next run starts.
    await cdp.evaluate(
        "window.__talosDigestLog = [];"
        "window.__talosDigestTimer = setInterval(() => {"
        "const el = document.querySelector('#deliberation-digest');"
        "const d = el && el.dataset.digest;"
        "if (d) window.__talosDigestLog.push(d); }, 50);")
    await open_deliberation_settings(cdp)
    await cdp.click("#deliberation-memory-enabled")  # off -> on
    await cdp.wait_for(
        "document.querySelector('#deliberation-preview-memory')"
        "?.innerText === 'Memory on'", timeout=60)
    previous = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor').dataset.runId")
    await cdp.click("#deliberation-start")
    await cdp.wait_for(
        "(() => { const el = document.querySelector('#deliberation-monitor');"
        f" return el?.dataset.runId && el.dataset.runId !== "
        f"{json.dumps(previous)}; }})()", timeout=30)
    # Ignore the one-paint transition at the click itself; the ownership
    # guard protects against a read from the previous run arriving after this
    # one is current, which is what the interval now records.
    await cdp.evaluate("window.__talosDigestLog = [];")
    await asyncio.sleep(2.5)
    stale_seen = await cdp.evaluate(
        "(window.__talosDigestLog || []).includes("
        + json.dumps(old_digest) + ")")
    await cdp.evaluate(
        "clearInterval(window.__talosDigestTimer);"
        "window.__talosSlowReads = false;")
    if stale_seen:
        raise RuntimeError(
            "a previous run's digest appeared while the next run was live")
    await cdp.wait_for(
        "document.querySelector('#deliberation-status')"
        "?.innerText === 'completed'", timeout=90)
    checks.append(
        "a delayed manifest from the previous run never becomes current")


async def run_deliberation_flow(
    cdp: CDP, base: str, state: LoopbackState, root: Path, checks: list[str]
) -> None:
    await cdp.call("Page.navigate", {
        "url": f"{base}/proof/workflow-proof.html?user=proof&project=proof"})
    await cdp.wait_for(
        "document.querySelector('#workflow-deliberation-toggle') !== null",
        timeout=60)
    await cdp.click("#workflow-deliberation-toggle")
    await cdp.wait_for("document.querySelector('#deliberation-monitor') !== null")
    # The monitor's default is the real vault's duet scheme; this temp vault
    # carries the test scheme, so select it before previewing.
    await fill(cdp, "#deliberation-scheme", SCHEME_REL)
    if await cdp.evaluate(
            "document.querySelector('#deliberation-open-schemas') === null"):
        raise RuntimeError("the scheme row lost its system-explorer button")
    checks.append("the scheme row exposes a system-explorer button")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-memory-enabled').checked"):
        raise RuntimeError("the memory toggle did not default to on")
    # This proof predates live scoring; its fallback panel is the read-only
    # Apopsis surface, so turn the live stream off explicitly. The live view
    # has its own proof (verify_apopsis_live.py).
    if await cdp.evaluate(
            "document.querySelector('#deliberation-apopsis-live-toggle')"
            "?.checked === true"):
        await cdp.click("#deliberation-apopsis-live-toggle")
        await cdp.wait_for(
            "document.querySelector('#deliberation-apopsis-live-toggle')"
            ".checked === false", timeout=30)
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-start').disabled"):
        raise RuntimeError("Start is enabled with a blank topic")

    await fill(cdp, "#deliberation-topic", "Legitimacy?")
    await cdp.wait_for(
        "document.querySelector('#deliberation-preview-memory')"
        "?.innerText === 'Memory on'", timeout=60)
    await cdp.wait_for(
        "document.querySelector('#deliberation-start').disabled === false")

    await cdp.click("#deliberation-memory-enabled")
    await cdp.wait_for(
        "document.querySelector('#deliberation-preview-memory')"
        "?.innerText === 'Memory off'", timeout=60)
    await cdp.click("#deliberation-start")
    await cdp.wait_for(
        "document.querySelector('#deliberation-status')"
        "?.innerText === 'completed'", timeout=90)
    off_run_dir = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor').dataset.runDir")
    if not off_run_dir:
        raise RuntimeError("the monitor did not expose data-run-dir")
    off_payload = read_manifest(base, off_run_dir)
    if off_payload["memory"]["enabled"] is not False:
        raise RuntimeError(f"memory-off run recorded {off_payload['memory']}")
    if not off_payload["memory"]["retrievals"]:
        raise RuntimeError("a disabled run recorded no per-turn traces")
    if not all(row["reason"] == "disabled"
               and row["retrieved_chunk_ids"] == []
               for row in off_payload["memory"]["retrievals"]):
        raise RuntimeError(f"disabled traces are not clean: {off_payload['memory']}")
    await cdp.screenshot(SHOTS / "02-memory-off.png")
    off_state = await cdp.evaluate(
        "document.querySelector('#deliberation-memory-state')"
        "?.innerText ?? null")
    if off_state != "Memory off":
        raise RuntimeError(
            f"memory-off provenance state is {off_state!r}")
    provenance_text = await cdp.evaluate(
        "document.querySelector('#deliberation-provenance')"
        "?.innerText ?? ''")
    if "no store opened" not in provenance_text.lower():
        raise RuntimeError(
            f"memory-off provenance does not explain the ablation: "
            f"{provenance_text[:400]!r}")
    if await cdp.evaluate(
            "document.querySelector('[data-retrieval-chunk]') !== null"):
        raise RuntimeError("the memory-off run rendered retrieval chunks")
    if await cdp.evaluate(
            "document.querySelector('#deliberation-provenance-error') !== null"):
        raise RuntimeError("provenance surfaced a transient read as an error")
    checks.append(
        "memory-off run completes and run.json records disabled traces")

    # ── memory-on run ──────────────────────────────────────────────────────
    await open_deliberation_settings(cdp)
    first_run_id = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor').dataset.runId")
    await cdp.click("#deliberation-memory-enabled")
    await cdp.wait_for(
        "document.querySelector('#deliberation-preview-memory')"
        "?.innerText === 'Memory on'", timeout=60)
    await cdp.click("#deliberation-start")
    await cdp.wait_for(
        "(() => { const el = document.querySelector('#deliberation-monitor');"
        f" return el?.dataset.runId && el.dataset.runId !== "
        f"{json.dumps(first_run_id)}; }})()", timeout=60)
    await cdp.wait_for(
        "document.querySelector('#deliberation-status')"
        "?.innerText === 'completed'", timeout=90)
    on_run_dir = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor').dataset.runDir")
    on_payload = read_manifest(base, on_run_dir)
    if on_payload["memory"]["enabled"] is not True:
        raise RuntimeError(f"memory-on run recorded {on_payload['memory']}")
    chunk_lists = [row["retrieved_chunk_ids"]
                   for row in on_payload["memory"]["retrievals"]
                   if row["reason"] == "retrieved"]
    if ["Habermas-001"] not in chunk_lists:
        raise RuntimeError(f"turn 1 did not retrieve Habermas-001: {chunk_lists}")
    if ["Wittgenstein-001"] not in chunk_lists:
        raise RuntimeError(
            f"turn 2 did not retrieve Wittgenstein-001: {chunk_lists}")
    off_digest = off_payload["memory"]["snapshot_digest"]
    on_digest = on_payload["memory"]["snapshot_digest"]
    if off_digest == on_digest:
        raise RuntimeError("the two runs share a memory snapshot digest")
    await cdp.screenshot(SHOTS / "03-memory-on.png")
    checks.append(
        "memory-on run retrieves each persona's archive and changes the digest")
    await run_provenance(cdp, base, root, on_run_dir, on_payload, checks)

    # A completed run's Apopsis files are written by the CLI/campaign; write a
    # real pair and reload the monitor's panel, then assert the scores reach
    # both the panel and the per-turn chips.
    write_apopsis_fixture(root, on_run_dir)
    await cdp.click("#deliberation-tab-apopsis")
    await ensure_visible(cdp, "#apopsis-reload")
    await cdp.click("#apopsis-reload")
    await cdp.wait_for(
        "document.querySelector('#apopsis-status')"
        "?.innerText === 'Scored'", timeout=60)
    if await cdp.evaluate(
            "document.querySelector('#apopsis-scored-turns')?.innerText") \
            != "2 / 2":
        raise RuntimeError("the monitor's Apopsis scored-turn count is wrong")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-turn-1 "
            "[data-apopsis-acceptance=\"0.72\"]') !== null"):
        raise RuntimeError("turn 1 has no Apopsis acceptance chip")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-turn-1 "
            "[data-apopsis-quality=\"0.0\"]') !== null"):
        raise RuntimeError("turn 1 lost its real 0.0 quality chip")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-turn-2 "
            "[data-apopsis-quality=\"—\"]') !== null"):
        raise RuntimeError("turn 2's missing quality is not an em dash chip")
    if await cdp.evaluate(
            "document.querySelector('[data-apopsis-acceptance=\"0.90\"]')"
            " !== null"):
        raise RuntimeError("an unmatched score leaked onto a turn card")
    if await cdp.evaluate(
            "document.querySelector('#apopsis-unmatched')?.innerText") != "1":
        raise RuntimeError("the monitor's unmatched count is wrong")
    if not await cdp.evaluate(
            "document.querySelector('#apopsis-unmatched-list')"
            "?.textContent.includes('Turn 1')"):
        raise RuntimeError("the monitor lost its unmatched list")
    if await cdp.evaluate(
            "document.querySelector('#apopsis-quality-mean')?.innerText") \
            != "0.0":
        raise RuntimeError("a measured zero mean is not 0.0")
    if await cdp.evaluate(
            "document.querySelectorAll('#apopsis-score-table tbody tr')"
            ".length") != 2:
        raise RuntimeError("the monitor's Apopsis table does not join 2 turns")
    checks.append(
        "the monitor joins real Apopsis scores to its turns and cards")
    await cdp.screenshot(SHOTS / "08-apopsis-joined.png")
    await run_stale_manifest(cdp, base, checks)

    # ── negative: blank topic ──────────────────────────────────────────────
    await open_deliberation_settings(cdp)
    await fill(cdp, "#deliberation-topic", "")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-start').disabled"):
        raise RuntimeError("Start stays enabled with a blank topic")
    checks.append("Start is inert without a topic")

    # ── negative: missing scheme ───────────────────────────────────────────
    await fill(cdp, "#deliberation-topic", "Legitimacy?")
    await fill(cdp, "#deliberation-scheme",
               "04_Workflows/parliamentary_deliberation/missing.md")
    await cdp.wait_for(
        "(document.querySelector('#deliberation-preview-error')"
        "?.innerText ?? '').toLowerCase().includes('scheme')", timeout=60)
    checks.append("a missing scheme is refused by the server, not guessed")
    await cdp.screenshot(SHOTS / "04-refused-preview.png")

    # Start on the refused configuration: the server's reason must replace the
    # fake progress, and no turn/digest may appear.
    await cdp.click("#deliberation-start")
    await cdp.wait_for(
        "document.querySelector('#deliberation-status')"
        "?.innerText === 'rejected'", timeout=30)
    reason = await cdp.evaluate(
        "document.querySelector('#deliberation-run-error')"
        "?.innerText ?? ''")
    if "scheme" not in reason.lower():
        raise RuntimeError(f"the refusal reason is missing: {reason!r}")
    if await cdp.evaluate(
            "document.querySelector('#deliberation-turn-1') !== null"):
        raise RuntimeError("a refused run rendered a turn")
    if await cdp.evaluate(
            "document.querySelector('#deliberation-digest') !== null"):
        raise RuntimeError("a refused run rendered a provenance digest")
    checks.append("a refused run shows the server reason and no turns or digest")

    # ── negative: stop a live run ──────────────────────────────────────────
    await open_deliberation_settings(cdp)
    await fill(cdp, "#deliberation-scheme", SCHEME_REL)
    state.active_delay = 1.5
    await cdp.click("#deliberation-start")
    await cdp.wait_for(
        "(() => { const el = document.querySelector('#deliberation-monitor');"
        " return !!el?.dataset.runId; })()", timeout=60)
    await cdp.wait_for(
        "document.querySelector('#deliberation-status')"
        "?.innerText === 'running'", timeout=30)
    await cdp.click("#deliberation-stop")
    await cdp.wait_for(
        "document.querySelector('#deliberation-status')"
        "?.innerText === 'stopped'", timeout=60)
    stopped_dir = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor').dataset.runDir")
    stopped_payload = read_manifest(base, stopped_dir)
    if stopped_payload.get("status") != "stopped":
        raise RuntimeError(
            f"stopped run.json says {stopped_payload.get('status')!r}")
    state.active_delay = 0.0
    checks.append("Stop settles a live run on stopped and run.json agrees")


async def run_spatial(
    cdp: CDP, base: str, state: LoopbackState, checks: list[str]
) -> None:
    # The experiment console owns the monitor now; close it before using the
    # spatial canvas so the overlay does not cover the stage.
    if await cdp.evaluate(
            "document.querySelector('#experiment-console') !== null"):
        await cdp.click("#experiment-close")
        await cdp.wait_for(
            "document.querySelector('#deliberation-monitor') === null")
    # Inline chat must come from the real provider; return plain text, not the
    # deliberation JSON, and make each reply name the question it answered.
    state.active_reply = lambda prompt, n: f"Reply to {prompt.strip()}"
    await ensure_visible(cdp, "#workflow-view-spatial")
    await cdp.click("#workflow-view-spatial")
    await cdp.wait_for(
        "document.querySelector('#spatial-interrogate-Habermas') !== null",
        timeout=60)
    # The group label is uppercased by CSS, so compare case-insensitively.
    if not await cdp.evaluate(
            "document.querySelector('[data-node-type=\"group\"]')"
            "?.innerText.toLowerCase().includes('party debate')"):
        raise RuntimeError("the group container is missing its label")
    if not await cdp.evaluate(
            "document.querySelectorAll('[data-spatial-edge]').length >= 1"):
        raise RuntimeError("the canvas rendered no edges")
    # SVG elements have no innerText in Chrome; the edge <g> carries the label
    # in its textContent.
    if not await cdp.evaluate(
            "document.querySelector('[data-spatial-edge]')"
            "?.textContent.includes('respondsTo')"):
        raise RuntimeError("the edge label is missing")
    duplicates = await duplicate_ids(cdp)
    if duplicates:
        raise RuntimeError(
            f"duplicate DOM ids on the spatial view: {duplicates}")
    checks.append("no duplicate DOM ids before opening any cell")

    # ── one persona, two cards: one cell ───────────────────────────────────
    await ensure_visible(cdp, "#spatial-interrogate-Habermas-n-habermas-2")
    await cdp.click("#spatial-interrogate-Habermas-n-habermas-2")
    await cdp.wait_for(
        "document.querySelectorAll('[data-inline-chat-cell]').length === 1")
    if await cdp.evaluate(
            "document.querySelectorAll('#spatial-inline-cell-Habermas')"
            ".length") != 1:
        raise RuntimeError("a second card mounted a second cell")
    await cdp.click("#spatial-inline-minimize-Habermas")
    await cdp.wait_for(
        "document.querySelectorAll('[data-inline-chat-cell]').length === 0")
    checks.append("one cell per persona even with two cards for one agent")

    # ── two personas side by side ──────────────────────────────────────────
    await ensure_visible(cdp, "#spatial-interrogate-Wittgenstein")
    await cdp.click("#spatial-interrogate-Wittgenstein")
    await ensure_visible(cdp, "#spatial-interrogate-Habermas")
    await cdp.click("#spatial-interrogate-Habermas")
    await cdp.wait_for(
        "document.querySelectorAll('[data-inline-chat-cell]').length === 2")
    if not await cdp.evaluate(
            "document.querySelectorAll('#workflow-spatial-view "
            "[data-node-type]').length >= 3"):
        raise RuntimeError("opening cells hid the canvas cards")
    overlap = await cdp.evaluate(
        "(() => { const r = [...document.querySelectorAll("
        "'[data-inline-chat-cell]')].map(el => el.getBoundingClientRect());"
        "if (r.length < 2) return true;"
        "return !(r[0].right <= r[1].left || r[1].right <= r[0].left"
        " || r[0].bottom <= r[1].top || r[1].bottom <= r[0].top); })()")
    if overlap:
        raise RuntimeError("the two open cells overlap")
    checks.append(
        "expanded cells stay side by side without covering each other")
    duplicates = await duplicate_ids(cdp)
    if duplicates:
        raise RuntimeError(f"duplicate DOM ids on open cells: {duplicates}")
    checks.append("no duplicate DOM ids across the canvas, monitor and cells")

    await fill(cdp, "#spatial-inline-chat-Habermas-input", "question-alpha")
    await cdp.wait_for(
        "!document.querySelector('#spatial-inline-chat-Habermas-send')"
        ".disabled")
    await ensure_visible(cdp, "#spatial-inline-chat-Habermas-send")
    await cdp.click("#spatial-inline-chat-Habermas-send")
    await cdp.wait_for(
        "document.querySelector('#spatial-inline-chat-Habermas')"
        "?.innerText.includes('Reply to question-alpha')", timeout=60)
    await fill(cdp, "#spatial-inline-chat-Wittgenstein-input", "question-beta")
    await cdp.wait_for(
        "!document.querySelector('#spatial-inline-chat-Wittgenstein-send')"
        ".disabled")
    await ensure_visible(cdp, "#spatial-inline-chat-Wittgenstein-send")
    await cdp.click("#spatial-inline-chat-Wittgenstein-send")
    await cdp.wait_for(
        "document.querySelector('#spatial-inline-chat-Wittgenstein')"
        "?.innerText.includes('Reply to question-beta')", timeout=60)
    if await cdp.evaluate(
            "document.querySelector('#spatial-inline-chat-Habermas')"
            "?.innerText.includes('question-beta')"):
        raise RuntimeError("the Habermas cell contains the Wittgenstein question")
    if await cdp.evaluate(
            "document.querySelector('#spatial-inline-chat-Wittgenstein')"
            "?.innerText.includes('question-alpha')"):
        raise RuntimeError("the Wittgenstein cell contains the Habermas question")
    checks.append(
        "two inline cells keep isolated transcripts while the canvas stays visible")
    await cdp.screenshot(SHOTS / "06-inline-cells.png")

    await cdp.click("#spatial-inline-minimize-Habermas")
    await cdp.wait_for(
        "document.querySelectorAll('[data-inline-chat-cell]').length === 1")
    if await cdp.evaluate(
            "document.querySelector('[data-inline-chat-cell]')"
            "?.dataset.agentId") != "Wittgenstein":
        raise RuntimeError("the wrong cell survived the minimize")
    checks.append("minimizing one cell leaves the other mounted")

    # ── zoom: buttons, clamps, ctrl+wheel and the mid-drag guard ──────────
    await ensure_visible(cdp, "#spatial-zoom-in")
    width = await cdp.evaluate(
        "document.querySelector('#spatial-node-n-habermas')"
        "?.getBoundingClientRect().width")
    await cdp.click("#spatial-zoom-in")
    await cdp.wait_for(
        "document.querySelector('#spatial-zoom-label')"
        "?.innerText === '125%'")
    grown = await cdp.evaluate(
        "document.querySelector('#spatial-node-n-habermas')"
        "?.getBoundingClientRect().width")
    if not grown or not width or grown <= width:
        raise RuntimeError(f"zoom did not grow the card: {width} -> {grown}")
    await cdp.screenshot(SHOTS / "07-zoomed-canvas.png")
    await cdp.click("#spatial-zoom-reset")
    await cdp.wait_for(
        "document.querySelector('#spatial-zoom-label')"
        "?.innerText === '100%'")
    await cdp.click("#spatial-zoom-out")
    await cdp.wait_for(
        "document.querySelector('#spatial-zoom-label')"
        "?.innerText === '75%'")
    await cdp.click("#spatial-zoom-reset")
    for _ in range(5):
        await cdp.click("#spatial-zoom-out")
    await cdp.wait_for(
        "document.querySelector('#spatial-zoom-label')"
        "?.innerText === '50%'")
    await cdp.click("#spatial-zoom-out")
    await cdp.wait_for(
        "document.querySelector('#spatial-zoom-label')"
        "?.innerText === '50%'")
    await cdp.click("#spatial-zoom-reset")
    checks.append("zoom controls change, clamp at 50%, and reset to fit")

    viewport = await cdp.evaluate(
        "(() => { const r = document.querySelector('#workflow-spatial-view')"
        ".getBoundingClientRect();"
        "return {x: r.left + r.width / 2, y: r.top + 120}; })()")
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseWheel", "x": viewport["x"], "y": viewport["y"],
        "deltaX": 0, "deltaY": -120, "modifiers": 2})
    await cdp.wait_for(
        "document.querySelector('#spatial-zoom-label')"
        "?.innerText === '125%'")
    await cdp.click("#spatial-zoom-reset")
    checks.append("ctrl+wheel zooms the canvas")

    card = await cdp.evaluate(
        "(() => { const r = document.querySelector('#spatial-node-n-habermas')"
        ".getBoundingClientRect();"
        "return {x: r.left + 24, y: r.top + 24}; })()")
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseMoved", "x": card["x"], "y": card["y"]})
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mousePressed", "x": card["x"], "y": card["y"],
        "button": "left", "buttons": 1, "clickCount": 1})
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseMoved", "x": card["x"] + 30, "y": card["y"] + 30,
        "button": "left", "buttons": 1})
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseWheel", "x": card["x"], "y": card["y"],
        "deltaX": 0, "deltaY": -120, "modifiers": 2})
    await asyncio.sleep(0.2)
    label = await cdp.evaluate(
        "document.querySelector('#spatial-zoom-label')?.innerText")
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseReleased", "x": card["x"] + 30, "y": card["y"] + 30,
        "button": "left", "buttons": 0, "clickCount": 1})
    if label != "100%":
        raise RuntimeError(f"zoom changed during a card drag: {label}")
    checks.append("ctrl+wheel is ignored while a card drag is active")

    # ── pan ────────────────────────────────────────────────────────────────
    await cdp.click("#spatial-zoom-in")
    await cdp.click("#spatial-zoom-in")
    box = await cdp.evaluate(
        "(() => { const r = document.querySelector('#workflow-spatial-view')"
        ".getBoundingClientRect();"
        "return {x: r.left + 80, y: r.top + 120}; })()")
    before = await cdp.evaluate(
        "document.querySelector('#workflow-spatial-view').scrollTop")
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseMoved", "x": box["x"], "y": box["y"],
        "button": "middle", "buttons": 4})
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mousePressed", "x": box["x"], "y": box["y"],
        "button": "middle", "buttons": 4, "clickCount": 1})
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseMoved", "x": box["x"], "y": box["y"] - 180,
        "button": "middle", "buttons": 4})
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseReleased", "x": box["x"], "y": box["y"] - 180,
        "button": "middle", "buttons": 0, "clickCount": 1})
    after = await cdp.evaluate(
        "document.querySelector('#workflow-spatial-view').scrollTop")
    if not after > before:
        raise RuntimeError(f"the pan did not scroll: {before} -> {after}")
    checks.append("middle-button drag pans the spatial viewport")

    # ── vault folder reveal buttons ───────────────────────────────────────
    await ensure_visible(cdp, "#experiment-open")
    await cdp.click("#experiment-open")
    await cdp.wait_for(
        "document.querySelector('#experiment-open-scenarios') !== null",
        timeout=30)
    if await cdp.evaluate(
            "document.querySelector('#experiment-open-schemas') === null"):
        raise RuntimeError("the schema selector lost its explorer button")
    checks.append(
        "the experiment setup exposes system-explorer buttons for schemas "
        "and scenarios")
    await cdp.click("#experiment-close")
    await cdp.wait_for(
        "document.querySelector('#experiment-open-scenarios') === null",
        timeout=30)

    # ── unmount ownership: a live run must be cancelled, not orphaned ──────
    await cdp.click("#spatial-zoom-reset")
    state.active_delay = 2.0
    await ensure_visible(cdp, "#workflow-deliberation-toggle")
    await cdp.click("#workflow-deliberation-toggle")
    await cdp.wait_for(
        "document.querySelector('#deliberation-monitor') !== null")
    await cdp.wait_for(
        "document.querySelector('#deliberation-start').disabled === false",
        timeout=30)
    previous = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor').dataset.runId")
    await cdp.click("#deliberation-start")
    await cdp.wait_for(
        "(() => { const el = document.querySelector('#deliberation-monitor');"
        f" return el?.dataset.runId && el.dataset.runId !== "
        f"{json.dumps(previous)}; }})()", timeout=30)
    run_dir = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor').dataset.runDir")
    await cdp.evaluate("window.__talosUnmountStudio()")
    await cdp.wait_for(
        "document.querySelector('#proof-unmounted') !== null", timeout=20)
    status = ""
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        status = read_manifest(base, run_dir).get("status") or ""
        if status in ("completed", "stopped", "failed"):
            break
        await asyncio.sleep(0.3)
    state.active_delay = 0.0
    if status != "stopped":
        raise RuntimeError(
            f"unmounting the studio left the run {status!r}")
    checks.append("unmounting the studio cancels its live run")


# ── Driver ──────────────────────────────────────────────────────────────────

async def drive(
    port: int, profile: Path, state: LoopbackState, root: Path,
    checks: list[str],
) -> None:
    debug_port = free_port()
    chrome = start_chrome(
        profile, debug_port, f"http://127.0.0.1:{port}/proof/turn-fixture.html")
    try:
        async with websockets.connect(
                page_ws_url(debug_port), max_size=None) as ws:
            cdp = CDP(ws)
            try:
                await run_fixture(cdp, f"http://127.0.0.1:{port}", checks)
                await run_deliberation_flow(
                    cdp, f"http://127.0.0.1:{port}", state, root, checks)
                await run_spatial(
                    cdp, f"http://127.0.0.1:{port}", state, checks)
            except Exception as exc:
                await cdp.screenshot(SHOTS / "99-failure.png")
                text = await cdp.evaluate("document.body.innerText") or ""
                raise RuntimeError(
                    f"proof failed: {exc}\n--- page text ---\n{text[:4000]}"
                ) from None
    finally:
        chrome.terminate()
        try:
            chrome.wait(timeout=10)
        except subprocess.TimeoutExpired:
            chrome.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="",
                        help="temp project root (default: mkdtemp)")
    parser.add_argument("--keep", action="store_true",
                        help="keep the temp root and Chrome profile")
    parser.add_argument("--port", type=int, default=APP_PORT,
                        help=f"app port (default {APP_PORT}; free port fallback)")
    args = parser.parse_args()

    root = Path(args.root) if args.root else Path(
        tempfile.mkdtemp(prefix="talos-deliberation-proof-"))
    root.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    for stale in SHOTS.glob("*.png"):
        stale.unlink()
    profile = Path(tempfile.mkdtemp(prefix="talos-deliberation-chrome-"))
    log_path = root / "uvicorn.log"
    checks: list[str] = []
    screenshots: list[str] = []
    app = None
    log = None
    state = LoopbackState()
    try:
        if args.port != APP_PORT:
            port = args.port
            if not port_free(port):
                raise RuntimeError(f"port {port} is occupied")
        elif port_free(APP_PORT):
            port = APP_PORT
        else:
            port = free_port()
        seed_project(root)
        with LoopbackServer(state) as loopback:
            if tcp_reachable(loopback.base_url) != "reachable":
                raise RuntimeError(
                    f"loopback {loopback.base_url} is not accepting")
            app, log = start_app(root, loopback.base_url, log_path, port)
            wait_ready(app, f"http://127.0.0.1:{port}", log_path)
            asyncio.run(drive(port, profile, state, root, checks))
        screenshots = sorted(str(p) for p in SHOTS.glob("*.png"))
        print(json.dumps({"ok": True, "port": port, "root": str(root),
                          "checks": checks,
                          "screenshots": screenshots,
                          "provider_calls": state.active_calls}))
        return 0
    except Exception as exc:  # noqa: BLE001 — the harness reports, never traces
        print(json.dumps({"ok": False, "error": str(exc), "checks": checks,
                          "screenshots": screenshots,
                          "provider_calls": state.active_calls}))
        if log_path.exists():
            print(log_path.read_text(errors="replace")[-4000:],
                  file=sys.stderr)
        return 2
    finally:
        if app is not None:
            app.terminate()
            try:
                app.wait(timeout=10)
            except subprocess.TimeoutExpired:
                app.kill()
        if log is not None:
            log.close()
        if not args.keep:
            shutil.rmtree(profile, ignore_errors=True)
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
