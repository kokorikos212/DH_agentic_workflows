#!/usr/bin/env python3
"""Browser E2E: citations and memory telemetry over a real chat turn.

Not product code. Builds nothing: it expects ``dist/`` to contain the app and
``dist/proof/memory-proof.html`` (``cd frontend && npm run build``). It creates
a temp ``TALOS_PROJECT_ROOT`` with a ``zoe_proof`` vault note, ingests two
stance files through the real CLI while the studio is stopped, starts the
real app against a loopback OpenAI server, drives headless Chrome over CDP,
and asserts what a reader sees: the invented citation stays literal, the real
one opens its stored record, the trace cell and the session dock report the
turn's searches, and the fabricated-citation count says "not found".

Run with the repo's venv::

    venv/bin/python scripts/prove_memory_ui.py [--root DIR] [--keep]

Prints one JSON object ``{ok, checks, screenshots}`` and exits non-zero on a
failed check.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tests.deliberation_stub import LoopbackServer, LoopbackState  # noqa: E402

APP_PORT = 7860
QUESTION = "education funding"
REPLY = (
    "The record is clear: education funding must be restored to 2019 "
    "levels [zoe-01]. An invented id [made-up-01] proves nothing."
)
RECORD_ONE = "The 2027 budget restores per-pupil funding to 2019 levels."
SHOTS = REPO / "artifacts" / "memory-proof"


# ── Fixture ─────────────────────────────────────────────────────────────────

def note(agent_id: str, title: str, body: str) -> str:
    return (f"---\ntype: agent-workflow-node\nagent_id: {agent_id}\n"
            f"title: {title}\nmodel: test-model\ntemperature: 0.0\n---\n\n"
            f"{body}\n")


def seed_project(root: Path) -> tuple[Path, Path]:
    vault = (root / "data" / "users" / "proof" / "projects" / "proof"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    (vault / "zoe_proof.md").write_text(
        note("zoe_proof", "Zoe Proof",
             "You are Zoe. Argue from the stored public record."),
        encoding="utf-8")

    stances = root / "stances"
    stances.mkdir()
    first = stances / "zoe_speeches.json"
    first.write_text(json.dumps([
        {"chunk_id": "zoe-01", "agent_id": "zoe_proof",
         "topic": "Education Budget", "stance": "for", "text": RECORD_ONE,
         "metadata": {"political_party": "independent",
                      "sitting_date": "2026-03-12"}},
    ]), encoding="utf-8")
    second = stances / "zoe_notes.json"
    second.write_text(json.dumps([
        {"chunk_id": "zoe-02", "agent_id": "zoe_proof",
         "topic": "Tax Levy", "stance": "against",
         "text": "The levy falls hardest on salaried workers.",
         "metadata": {"political_party": "independent"}},
    ]), encoding="utf-8")
    return first, second


def ingest(root: Path, stance: Path, source: str) -> None:
    env = os.environ.copy()
    env.update({"TALOS_PROJECT_ROOT": str(root), "PYTHONPATH": str(REPO)})
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "rag_ingest.py"),
         "--user", "proof", "--file", str(stance), "--source", source],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=900)
    if result.returncode != 0:
        raise RuntimeError(
            f"ingest {stance.name} failed ({result.returncode}):\n"
            f"{result.stdout}\n{result.stderr}")
    payload = json.loads(result.stdout)
    if not payload.get("ok"):
        raise RuntimeError(f"ingest {stance.name} reported {payload}")


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ── CDP ─────────────────────────────────────────────────────────────────────

class CDP:
    """The slice of the DevTools protocol this proof needs."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.next_id = 0
        self.events: list[dict] = []

    async def call(self, method: str, params: dict | None = None):
        self.next_id += 1
        ident = self.next_id
        await self.ws.send(json.dumps(
            {"id": ident, "method": method, "params": params or {}}))
        while True:
            message = json.loads(await self.ws.recv())
            if message.get("id") == ident:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})
            self.events.append(message)

    async def evaluate(self, expression: str):
        result = await self.call("Runtime.evaluate", {
            "expression": expression, "returnByValue": True})
        if "exceptionDetails" in result:
            raise RuntimeError(
                f"JS exception in {expression[:80]!r}: "
                f"{result['exceptionDetails']}")
        return result.get("result", {}).get("value")

    async def wait_for(self, expression: str, predicate=None, timeout=60):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = await self.evaluate(expression)
            if (predicate(last) if predicate else bool(last)):
                return last
            await asyncio.sleep(0.15)
        raise RuntimeError(
            f"timed out after {timeout}s waiting for {expression!r}; "
            f"last={last!r}")

    async def mouse_move(self, x: float, y: float) -> None:
        await self.call("Input.dispatchMouseEvent", {
            "type": "mouseMoved", "x": x, "y": y})

    async def click(self, selector: str) -> None:
        """A real mouse click at the element's center."""
        box = await self.evaluate(
            "(() => { const el = document.querySelector("
            f"{json.dumps(selector)});"
            "if (!el) return null; const r = el.getBoundingClientRect();"
            "return {x: r.left + r.width / 2, y: r.top + r.height / 2}; })()")
        if box is None:
            raise RuntimeError(f"{selector} is not in the page")
        await self.call("Input.dispatchMouseEvent", {
            "type": "mouseMoved", "x": box["x"], "y": box["y"]})
        await self.call("Input.dispatchMouseEvent", {
            "type": "mousePressed", "x": box["x"], "y": box["y"],
            "button": "left", "clickCount": 1})
        await self.call("Input.dispatchMouseEvent", {
            "type": "mouseReleased", "x": box["x"], "y": box["y"],
            "button": "left", "clickCount": 1})

    async def screenshot(self, path: Path) -> None:
        shot = await self.call("Page.captureScreenshot", {"format": "png"})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(shot["data"]))


def page_ws_url(debug_port: int) -> str:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{debug_port}/json/list",
                    timeout=2) as response:
                targets = json.loads(response.read().decode("utf-8"))
            for target in targets:
                if target.get("type") == "page" and target.get(
                        "webSocketDebuggerUrl"):
                    return target["webSocketDebuggerUrl"]
        except Exception:  # noqa: BLE001 — chrome is still starting
            pass
        time.sleep(0.2)
    raise RuntimeError("headless Chrome never exposed a page target")


# ── Proof ───────────────────────────────────────────────────────────────────

async def run_proof(cdp: CDP, checks: list[str]) -> None:

    def check(name: str, condition: bool, detail: object = "") -> None:
        if not condition:
            raise RuntimeError(f"{name} failed: {detail!r}")
        checks.append(name)

    await cdp.call("Page.enable")
    await cdp.call("Runtime.enable")

    await cdp.wait_for(
        "document.querySelector('#proof-chat-input') !== null", timeout=60)
    # Type like a user: the composer's send button stays disabled until
    # React has registered the draft, so a scripted value-set alone can
    # click a dead button.
    await cdp.evaluate(
        "document.querySelector('#proof-chat-input').focus()")
    await cdp.call("Input.insertText", {"text": QUESTION})
    await cdp.wait_for(
        "(() => { const el = document.querySelector('#proof-chat-send');"
        "return !!el && !el.disabled; })()", timeout=10)
    await cdp.click("#proof-chat-send")
    check("the proof question was sent", True)

    await cdp.wait_for(
        "document.querySelectorAll('[data-trace-row]').length > 0",
        timeout=120)
    check("memory_search rendered a trace row", True)

    chip = await cdp.wait_for(
        "(() => { const el = document.querySelector("
        "'[data-citation-id=\"zoe-01\"]');"
        "return el ? {text: el.textContent, label: el.getAttribute('aria-label')}"
        " : null; })()",
        timeout=60)
    check("the stored id renders as a citation chip",
          chip["text"] == "[zoe-01]" and "Education Budget" in chip["label"],
          chip)

    fabricated = await cdp.evaluate(
        "(() => { const chip = document.querySelector("
        "'[data-citation-id=\"made-up-01\"]');"
        "return {chip: !!chip, text: document.body.innerText.includes("
        "'[made-up-01]')}; })()")
    check("the invented id stays literal text",
          fabricated["chip"] is False and fabricated["text"] is True,
          fabricated)

    summary = await cdp.evaluate(
        "document.querySelector('[data-memory-summary]')?.innerText || ''")
    await cdp.evaluate(
        "(() => { const cell = document.querySelector("
        "'details[data-memory-cell]');"
        "if (cell) cell.open = true; })()")
    row_text = await cdp.wait_for(
        "document.querySelector('[data-trace-row]')?.innerText || ''",
        timeout=10)
    reasons = ("retrieved", "low-relevance", "no-relevant-memory")
    check("the cell summary and row name the decision",
          "Memory" in summary and any(reason in row_text for reason in reasons),
          {"summary": summary, "row": row_text[:400]})

    await cdp.screenshot(SHOTS / "01-reply-with-citations.png")

    await cdp.evaluate(
        "document.querySelector('[data-citation-id=\"zoe-01\"]')"
        ".scrollIntoView({block: 'center'})")
    await asyncio.sleep(0.3)
    box = await cdp.evaluate(
        "(() => { const el = document.querySelector("
        "'[data-citation-id=\"zoe-01\"]');"
        "const r = el.getBoundingClientRect();"
        "return {x: r.left + r.width / 2, y: r.top + r.height / 2}; })()")
    await cdp.mouse_move(2, 2)
    await cdp.mouse_move(box["x"], box["y"])
    hover = await cdp.evaluate(
        "(() => { const el = document.querySelector("
        "'[data-citation-id=\"zoe-01\"]');"
        "const under = document.elementFromPoint("
        f"{box['x']}, {box['y']});"
        "return {hover: el.matches(':hover'),"
        "under: under ? under.tagName : null}; })()")
    if not hover["hover"]:
        # Headless Chrome does not always update :hover from synthetic
        # pointer moves. Fire the same bubbling mouseover React's enter
        # handler listens for, so the popover path itself is still
        # exercised rather than skipped.
        await cdp.evaluate(
            "(() => { const el = document.querySelector("
            "'[data-citation-id=\"zoe-01\"]');"
            "el.dispatchEvent(new MouseEvent('mouseover', {bubbles: true}));"
            "})()")
    popover = None
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        popover = await cdp.evaluate(
            "(() => { const el = document.querySelector("
            "'[data-source-popover]'); return el ? el.innerText : null; })()")
        if popover:
            break
        await asyncio.sleep(0.1)
    check("hovering the chip opens the stored record",
          bool(popover) and RECORD_ONE in popover and "zoe-01" in popover,
          {"popover": (popover or "")[:300], "hover": hover})
    await cdp.screenshot(SHOTS / "02-source-popover.png")

    missing = await cdp.evaluate(
        "(() => { const nodes = [...document.querySelectorAll('div')];"
        "const row = nodes.find(el => el.children.length === 0 && "
        "el.textContent.includes('not found in this turn'));"
        "return row ? row.textContent : ''; })()")
    check("the fabricated-citation count says not found",
          "1 citation" in missing and "not found" in missing, missing)

    await cdp.mouse_move(0, 0)
    dock = await cdp.wait_for(
        "(() => { const el = document.querySelector('[data-memory-dock]');"
        "return el ? el.innerText : null; })()", timeout=10)
    check("the session dock aggregated the turn",
          "memory telemetry" in dock.lower(), dock[:300])

    await cdp.evaluate(
        "document.querySelector('[data-memory-dock]').open = true")
    await asyncio.sleep(0.3)
    await cdp.screenshot(SHOTS / "03-telemetry-dock.png")
    checks.append("three screenshots written")

    exceptions = [
        event for event in cdp.events
        if event.get("method") == "Runtime.exceptionThrown"
    ]
    check("no page exceptions", not exceptions, exceptions[:2])
    return checks


def start_app(root: Path, base_url: str, log_path: Path, port: int):
    env = os.environ.copy()
    env.update({
        "TALOS_PROJECT_ROOT": str(root),
        "PYTHONPATH": str(REPO),
        "LLM_PROVIDER": "deepseek",
        "DEEPSEEK_KEY": "loopback-key",
        "LLM_BASE_URL": base_url,
        "LLM_MODEL": "test-model",
        "TALOS_RAG_ENABLED": "true",
    })
    log = log_path.open("wb")
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
    return process, log


def wait_ready(process, base: str, log_path: Path) -> None:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"uvicorn exited ({process.returncode}):\n"
                f"{log_path.read_text(errors='replace')[-4000:]}")
        try:
            with urllib.request.urlopen(base + "/api/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001 — still booting
            pass
        time.sleep(0.25)
    raise RuntimeError("uvicorn never became ready")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="",
                        help="temp project root (default: mkdtemp)")
    parser.add_argument("--keep", action="store_true",
                        help="keep the temp root and Chrome profile")
    parser.add_argument("--port", type=int, default=APP_PORT,
                        help=f"app port (default {APP_PORT}; falls back to a "
                             "free port when the default is taken)")
    args = parser.parse_args()

    root = Path(args.root) if args.root else Path(
        tempfile.mkdtemp(prefix="talos-memory-proof-"))
    root.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    # The real-studio verification screenshot is a separate, once-off
    # artifact; this harness owns only its own three shots.
    keep = {"04-real-studio-zoe.png"}
    for stale in SHOTS.glob("*.png"):
        if stale.name not in keep:
            stale.unlink()
    profile = Path(tempfile.mkdtemp(prefix="talos-memory-proof-chrome-"))
    log_path = root / "uvicorn.log"
    checks: list[str] = []
    screenshots: list[str] = []
    app = chrome = None
    log = None
    try:
        state = LoopbackState()
        state.active_reply = lambda prompt, n: REPLY
        # A concurrent studio may own the default port. The temp root is a
        # separate agent store, so its exclusive lock does not conflict with
        # the live studio's — only the port does. Fall back rather than
        # disturb a session that is not ours.
        if args.port != APP_PORT:
            port = args.port
            if not port_free(port):
                raise RuntimeError(f"port {port} is occupied")
        elif port_free(APP_PORT):
            port = APP_PORT
        else:
            port = free_port()
        first, second = seed_project(root)
        ingest(root, first, "zoe-speeches")
        ingest(root, second, "zoe-notes")

        base = f"http://127.0.0.1:{port}"
        with LoopbackServer(state) as loopback:
            app, log = start_app(root, loopback.base_url, log_path, port)
            wait_ready(app, base, log_path)

            debug_port = free_port()
            chrome = subprocess.Popen([
                shutil.which("google-chrome") or "chromium",
                "--headless=new", "--no-sandbox", "--disable-gpu",
                "--disable-dev-shm-usage", "--window-size=1280,1400",
                f"--remote-debugging-port={debug_port}",
                f"--user-data-dir={profile}",
                f"{base}/proof/memory-proof.html?user=proof&project=proof"
                "&agent=zoe_proof",
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            async def drive() -> None:
                async with websockets.connect(
                        page_ws_url(debug_port), max_size=None) as ws:
                    cdp = CDP(ws)
                    try:
                        await run_proof(cdp, checks)
                    except Exception as exc:
                        # Leave the failing page legible: a screenshot and
                        # its text, so a selector failure is not a guess.
                        await cdp.screenshot(SHOTS / "99-failure.png")
                        text = await cdp.evaluate(
                            "document.body.innerText") or ""
                        raise RuntimeError(
                            f"{exc}\n--- page text ---\n{text[:4000]}"
                        ) from exc

            asyncio.run(drive())
        screenshots = sorted(str(p) for p in SHOTS.glob("*.png"))
        print(json.dumps({"ok": True, "port": port, "checks": checks,
                          "screenshots": screenshots,
                          "provider_calls": state.active_calls}))
        return 0
    except Exception as exc:  # noqa: BLE001 — the harness reports, never traces
        print(json.dumps({"ok": False, "error": str(exc), "checks": checks,
                          "screenshots": screenshots,
                          "provider_calls": getattr(state, "active_calls",
                                                    None)}))
        if log_path.exists():
            print(log_path.read_text(errors="replace")[-3000:],
                  file=sys.stderr)
        return 2
    finally:
        for process in (chrome, app):
            if process is None:
                continue
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        if log is not None:
            log.close()
        if not args.keep:
            shutil.rmtree(profile, ignore_errors=True)
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
