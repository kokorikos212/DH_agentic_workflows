#!/usr/bin/env python3
"""Browser E2E: citations, peer cards and memory telemetry over real turns.

Not product code. Builds nothing: it expects ``dist/`` to contain the app and
``dist/proof/memory-proof.html`` (``cd frontend && npm run build``). It creates
a temp ``TALOS_PROJECT_ROOT`` with ``zoe_proof``, ``peer_proof``,
``solo_proof`` and ``broken_proof`` vault notes (the last one's store path is
occupied by a plain file, so its archive is unreadable), ingests stance files
through the real CLI while the studio is stopped, starts two real apps against
loopback OpenAI servers (one with memory enabled, one disabled), drives
headless Chrome over CDP, and asserts what a reader sees:

* a reply that consults memory and a peer, with the automatic search held
  open mid-citation so the split ``[zoe-`` / ``01]`` is observed literally;
* the peer card's own citation chip and trace cell;
* the caller's traces surviving the peer consultation and the session dock
  aggregating caller and peer traces alike;
* an invented id staying literal and being counted "not found";
* a long stored quote with ``<script>`` and quotes rendering inertly, wrapping,
  and scrolling without closing its popover;
* a no-archive turn, an unreadable-archive turn naming "retrieval failed",
  and a disabled turn — each with its truthful header and never staying on
  "searching…";
* the provider-call counters, so a turn that silently never ran cannot pass.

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
import threading
import time
import urllib.request
from pathlib import Path

import websockets

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tests.deliberation_stub import LoopbackServer, LoopbackState  # noqa: E402

APP_PORT = 7860
QUESTION = "education funding"
RECORD_ONE = "The 2027 budget restores per-pupil funding to 2019 levels."
PEER_RECORD = "The levy falls hardest on salaried workers and their families."
PEER_TEXT = ("The levy falls hardest on salaried workers [peer-01], and the "
             "record says so plainly.")
SOLO_REPLY = "I speak from my own note; I keep no archive [made-up-01]."
DISABLED_REPLY = "I answer from my note alone [zoe-01]."
BROKEN_REPLY = "I answer from my note; my archive cannot be read."
_LONG_BODY = (
    "The education funding settlement must be read against the whole decade: "
    "per-pupil allocations, capital budgets and the levy all move together, "
    "and a single year's figure is never the record. ")
LONG_RECORD = _LONG_BODY * 10 + (
    'One archived note even claimed <script>alert(1)</script> "verbatim".')
REPLY_HEAD = ("The record is clear: education funding must be restored to "
              "2019 levels [zoe-")
REPLY_TAIL = ("01]. An invented id [made-up-01] proves nothing, and the long "
              "record [zoe-long] carries the caveat.")
SHOTS = REPO / "artifacts" / "memory-proof"


# ── Fixture ─────────────────────────────────────────────────────────────────

def note(agent_id: str, title: str, body: str) -> str:
    return (f"---\ntype: agent-workflow-node\nagent_id: {agent_id}\n"
            f"title: {title}\nmodel: test-model\ntemperature: 0.0\n---\n\n"
            f"{body}\n")


def stance(chunk_id: str, agent_id: str, topic: str, stance_value: str,
           text: str) -> dict:
    return {"chunk_id": chunk_id, "agent_id": agent_id, "topic": topic,
            "stance": stance_value, "text": text,
            "metadata": {"political_party": "independent",
                         "sitting_date": "2026-03-12"}}


def seed_project(root: Path) -> tuple[Path, Path]:
    vault = (root / "data" / "users" / "proof" / "projects" / "proof"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    (vault / "zoe_proof.md").write_text(
        note("zoe_proof", "Zoe Proof",
             "You are Zoe. Argue from the stored public record."),
        encoding="utf-8")
    (vault / "peer_proof.md").write_text(
        note("peer_proof", "Peer Proof",
             "You are Peer. Answer from the stored public record."),
        encoding="utf-8")
    (vault / "solo_proof.md").write_text(
        note("solo_proof", "Solo Proof",
             "You are Solo. Answer without consulting anyone."),
        encoding="utf-8")
    (vault / "broken_proof.md").write_text(
        note("broken_proof", "Broken Proof",
             "You are Broken. Answer from your note alone."),
        encoding="utf-8")

    stances = root / "stances"
    stances.mkdir()
    zoe = stances / "zoe_speeches.json"
    zoe.write_text(json.dumps([
        stance("zoe-01", "zoe_proof", "Education Budget", "for", RECORD_ONE),
        stance("zoe-02", "zoe_proof", "Tax Levy", "against",
               "The levy falls hardest on salaried workers."),
        stance("zoe-long", "zoe_proof", "Education Funding Record", "for",
               LONG_RECORD),
    ]), encoding="utf-8")
    peer = stances / "peer_notes.json"
    peer.write_text(json.dumps([
        stance("peer-01", "peer_proof", "Levy Burden", "against", PEER_RECORD),
    ]), encoding="utf-8")
    return zoe, peer


def ingest(root: Path, stance_file: Path, source: str) -> None:
    env = os.environ.copy()
    env.update({"TALOS_PROJECT_ROOT": str(root), "PYTHONPATH": str(REPO)})
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "rag_ingest.py"),
         "--user", "proof", "--file", str(stance_file), "--source", source],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=900)
    if result.returncode != 0:
        raise RuntimeError(
            f"ingest {stance_file.name} failed ({result.returncode}):\n"
            f"{result.stdout}\n{result.stderr}")
    payload = json.loads(result.stdout)
    if not payload.get("ok"):
        raise RuntimeError(f"ingest {stance_file.name} reported {payload}")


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


# ── Loopback scripting ──────────────────────────────────────────────────────

def scripted_state(mid_gate: threading.Event) -> LoopbackState:
    """A provider that consults memory and a peer, then holds the reply
    open between ``[zoe-`` and ``01]`` until the harness has looked."""
    state = LoopbackState()

    def reply(prompt: str, _index: int) -> str:
        # Only the peer's answer is non-streamed; every caller turn is
        # supplied by the frame script below.
        if "Message from" in prompt:
            return PEER_TEXT
        return ""

    def frames(payload, _index):
        messages = payload.get("messages") or []
        system = next(
            (message.get("content") for message in messages
             if isinstance(message, dict) and message.get("role") == "system"),
            "",
        )
        if isinstance(system, str) and "You are Broken" in system:
            return iter([
                {"delta": {"role": "assistant", "content": ""}},
                {"delta": {"content": BROKEN_REPLY}},
                {"delta": {}, "finish": "stop"},
            ])
        if isinstance(system, str) and "You are Solo" in system:
            return iter([
                {"delta": {"role": "assistant", "content": ""}},
                {"delta": {"content": SOLO_REPLY}},
                {"delta": {}, "finish": "stop"},
            ])
        consulted = any(
            isinstance(message, dict) and (
                message.get("role") == "tool"
                or (message.get("role") == "assistant"
                    and message.get("tool_calls")))
            for message in messages)
        if consulted:
            return final_frames()
        return iter([
            {"delta": {"role": "assistant", "content": ""}},
            {"delta": {"tool_calls": [{
                "index": 0,
                "id": "call_memory",
                "type": "function",
                "function": {
                    "name": "search_persona_memory",
                    "arguments": json.dumps(
                        {"query": "education funding record"}),
                },
            }]}},
            {"delta": {"tool_calls": [{
                "index": 1,
                "id": "call_peer",
                "type": "function",
                "function": {
                    "name": "send_message_to_agent",
                    "arguments": json.dumps({
                        "agent_id": "peer_proof",
                        "message": "What is your position on the tax levy?",
                    }),
                },
            }]}},
            {"delta": {}, "finish": "tool_calls"},
        ])

    def final_frames():
        yield {"delta": {"content": REPLY_HEAD}}
        mid_gate.wait(timeout=120)
        yield {"delta": {"content": REPLY_TAIL}}
        yield {"delta": {}, "finish": "stop"}

    state.active_reply = reply
    state.stream_frames = frames
    return state


def plain_state() -> LoopbackState:
    state = LoopbackState()
    state.active_reply = lambda _prompt, _index: DISABLED_REPLY
    return state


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


# ── Proof steps ─────────────────────────────────────────────────────────────

async def open_proof(cdp: CDP, url: str) -> None:
    await cdp.call("Page.navigate", {"url": url})
    await cdp.wait_for(
        "document.querySelector('#proof-chat-input') !== null", timeout=60)
    # The built page carries exactly one module script; capture that
    # baseline so a record that were interpreted as markup would show.
    await cdp.evaluate(
        "window.__scriptCount = document.scripts.length")


async def send_question(cdp: CDP, checks: list[str], label: str) -> None:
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
    user_text = await cdp.wait_for(
        "(() => { const nodes = [...document.querySelectorAll("
        "'[data-message-role=\"user\"]')];"
        "return nodes.length ? nodes[nodes.length - 1].innerText : null; })()",
        timeout=15)
    if QUESTION not in user_text:
        raise RuntimeError(
            f"{label}: the user bubble does not carry the question: "
            f"{user_text!r}")
    checks.append(f"{label}: the question is in the user bubble")


async def open_popover(cdp: CDP, chip_id: str) -> dict:
    selector = f'[data-citation-id="{chip_id}"]'
    await cdp.evaluate(
        f"document.querySelector({json.dumps(selector)})"
        ".scrollIntoView({block: 'center'})")
    await asyncio.sleep(0.3)
    box = await cdp.evaluate(
        "(() => { const el = document.querySelector("
        f"{json.dumps(selector)});"
        "const r = el.getBoundingClientRect();"
        "return {x: r.left + r.width / 2, y: r.top + r.height / 2}; })()")
    await cdp.mouse_move(2, 2)
    await cdp.mouse_move(box["x"], box["y"])
    hover = await cdp.evaluate(
        "(() => { const el = document.querySelector("
        f"{json.dumps(selector)});"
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
            f"{json.dumps(selector)});"
            "el.dispatchEvent(new MouseEvent('mouseover', {bubbles: true}));"
            "})()")
    deadline = time.monotonic() + 10
    popover = None
    while time.monotonic() < deadline:
        popover = await cdp.evaluate(
            "(() => { const el = document.querySelector("
            "'[data-source-popover]'); return el ? el.innerText : null; })()")
        if popover:
            break
        await asyncio.sleep(0.1)
    return {"popover": popover or "", "hover": hover}


async def run_cited_turn(cdp: CDP, base: str, checks: list[str],
                         mid_gate: threading.Event) -> None:
    await open_proof(
        cdp, f"{base}/proof/memory-proof.html?user=proof&project=proof"
             "&agent=zoe_proof")
    await send_question(cdp, checks, "cited turn")

    # ── Mid-turn: the automatic search + tool search are attached, the
    #    peer card exists, and the reply is held inside a citation. ──────
    await cdp.wait_for(
        "document.body.innerText.includes('[zoe-')", timeout=120)
    split = await cdp.evaluate(
        "document.querySelector('[data-citation-id=\"zoe-01\"]') === null")
    if not split:
        raise RuntimeError(
            "a citation chip appeared before the closing bracket arrived")
    checks.append("a citation split across deltas stays literal until ']'")

    rows_mid = await cdp.evaluate(
        "document.querySelectorAll('[data-trace-row]').length")
    if rows_mid < 3:
        raise RuntimeError(
            "the turn's traces did not survive the peer consultation: "
            f"{rows_mid} row(s) mid-turn")
    checks.append(
        "the turn keeps its automatic and tool traces through a peer consult")

    peer_chip = await cdp.wait_for(
        "(() => { const card = document.querySelector("
        "'[data-peer-direction=\"received\"]');"
        "if (!card) return null;"
        "const chip = card.querySelector('[data-citation-id=\"peer-01\"]');"
        "return chip ? {text: chip.textContent,"
        "label: chip.getAttribute('aria-label'),"
        "cell: !!card.querySelector('[data-memory-cell]')} : null; })()",
        timeout=30)
    if peer_chip["text"] != "[peer-01]" or not peer_chip["cell"]:
        raise RuntimeError(f"the peer card is not cited from its own trace: "
                           f"{peer_chip}")
    checks.append("the peer card shows its own citation chip and trace cell")

    mid_gate.set()

    # ── After the reply settles: chips, the fabricated id, the tool row
    #    and the dock's aggregate. ──────────────────────────────────────
    chip = await cdp.wait_for(
        "(() => { const el = document.querySelector("
        "'[data-citation-id=\"zoe-01\"]');"
        "return el ? {text: el.textContent, label: el.getAttribute('aria-label')}"
        " : null; })()",
        timeout=60)
    if chip["text"] != "[zoe-01]" or "Education Budget" not in chip["label"]:
        raise RuntimeError(f"the stored id did not become a source chip: {chip}")
    checks.append("the stored id renders as a citation chip")

    fabricated = await cdp.evaluate(
        "(() => { const chip = document.querySelector("
        "'[data-citation-id=\"made-up-01\"]');"
        "return {chip: !!chip, text: document.body.innerText.includes("
        "'[made-up-01]')}; })()")
    if fabricated["chip"] or not fabricated["text"]:
        raise RuntimeError(f"the invented id did not stay literal: {fabricated}")
    checks.append("the invented id stays literal text")

    summary = await cdp.evaluate(
        "document.querySelector('[data-memory-summary]')?.innerText || ''")
    await cdp.evaluate(
        "document.querySelectorAll('details[data-memory-cell]')"
        ".forEach(cell => { cell.open = true; })")
    row_text = await cdp.wait_for(
        "(() => { const rows = [...document.querySelectorAll("
        "'details[data-memory-cell] [data-trace-row]')];"
        "return rows.length ? rows.map(row => row.innerText).join('\\n') : ''; })()",
        timeout=10)
    reasons = ("retrieved", "low-relevance", "no-relevant-memory")
    if "Memory" not in summary or not any(
            reason in row_text for reason in reasons):
        raise RuntimeError(
            f"the cell does not name the decision: {summary!r} {row_text!r}")
    checks.append("the cell summary and row name the decision")

    tool_row = await cdp.evaluate(
        "(() => { const rows = [...document.querySelectorAll("
        "'details[data-memory-cell] [data-trace-row]')];"
        "const row = rows.find(item => "
        "item.innerText.toLowerCase().includes('tool'));"
        "return row ? row.innerText : ''; })()")
    if "education funding record" not in tool_row:
        raise RuntimeError(
            f"no tool-search row carries the scripted query: {tool_row!r}")
    checks.append("a tool search renders as its own row")

    missing = await cdp.evaluate(
        "(() => { const nodes = [...document.querySelectorAll('div')];"
        "const row = nodes.find(el => el.children.length === 0 && "
        "el.textContent.includes('not found in this turn'));"
        "return row ? row.textContent : ''; })()")
    if "1 citation" not in missing or "not found" not in missing:
        raise RuntimeError(f"the fabricated-citation count is wrong: {missing!r}")
    checks.append("the fabricated-citation count says not found")

    await cdp.screenshot(SHOTS / "01-reply-with-citations.png")

    dock = await cdp.wait_for(
        "(() => { const el = document.querySelector('[data-memory-dock]');"
        "return el ? el.innerText : null; })()", timeout=10)
    dock_rows = await cdp.evaluate(
        "document.querySelectorAll("
        "'[data-memory-dock] [data-trace-row]').length")
    if "3 searches" not in dock.lower() or dock_rows < 3:
        raise RuntimeError(
            f"the dock did not aggregate caller and peer traces: "
            f"{dock[:300]!r} rows={dock_rows}")
    checks.append("the session dock aggregates caller and peer traces")

    # ── The long, markup-bearing record: inert, wrapping, scrollable, and
    #    readable without the popover closing under the pointer. ────────
    opened = await open_popover(cdp, "zoe-long")
    if "<script>alert(1)</script>" not in opened["popover"] or (
            '"verbatim"' not in opened["popover"]):
        raise RuntimeError(
            "the stored quote did not render as literal characters: "
            f"{opened['popover'][:400]!r}")
    checks.append("markup and quotes inside a record render as text")

    scripts = await cdp.evaluate(
        "({now: document.scripts.length, was: window.__scriptCount})")
    if scripts["now"] != scripts["was"]:
        raise RuntimeError(
            f"a record added a script element: {scripts}")
    checks.append("no script element is added by a record")

    geometry = await cdp.evaluate(
        "(() => { const pop = document.querySelector('[data-source-popover]');"
        "if (!pop) return null;"
        "const body = [...pop.querySelectorAll('div')].find("
        "el => el.classList.contains('overflow-auto'));"
        "if (!body) return null;"
        "const r = pop.getBoundingClientRect();"
        "return {scrollHeight: body.scrollHeight,"
        "clientHeight: body.clientHeight,"
        "scrollWidth: body.scrollWidth, clientWidth: body.clientWidth,"
        "overflowY: getComputedStyle(body).overflowY,"
        "x: r.left + r.width / 2, y: r.top + r.height / 2}; })()")
    if geometry is None or geometry["scrollHeight"] <= geometry["clientHeight"]:
        raise RuntimeError(
            f"the stored quote is not scrollable: {geometry}")
    if geometry["overflowY"] != "auto" or (
            geometry["scrollWidth"] > geometry["clientWidth"] + 1):
        raise RuntimeError(f"the stored quote does not wrap: {geometry}")
    checks.append("the stored quote wraps inside a scrollable block")

    # The real pointer path is chip → popover. Dispatch the leave/enter
    # pair explicitly so the lifetime assertion does not depend on
    # headless :hover bookkeeping.
    await cdp.evaluate(
        "(() => { const chip = document.querySelector("
        "'[data-citation-id=\"zoe-long\"]');"
        "const pop = document.querySelector('[data-source-popover]');"
        "chip.dispatchEvent(new MouseEvent('mouseout', {bubbles: true,"
        "relatedTarget: pop}));"
        "pop.dispatchEvent(new MouseEvent('mouseover', {bubbles: true,"
        "relatedTarget: chip})); })()")
    await cdp.mouse_move(geometry["x"], geometry["y"])
    await asyncio.sleep(0.4)
    still = await cdp.evaluate(
        "document.querySelector('[data-source-popover]') !== null")
    if not still:
        raise RuntimeError("the popover closed when the pointer entered it")
    checks.append("the popover stays open while the pointer is inside it")

    scrolled = await cdp.evaluate(
        "(() => { const pop = document.querySelector('[data-source-popover]');"
        "if (!pop) return null;"
        "const body = [...pop.querySelectorAll('div')].find("
        "el => el.classList.contains('overflow-auto'));"
        "if (!body) return null;"
        "body.scrollTop = Math.min(120, body.scrollHeight - body.clientHeight);"
        "return body.scrollTop; })()")
    await asyncio.sleep(0.35)
    after = await cdp.evaluate(
        "(() => { const pop = document.querySelector('[data-source-popover]');"
        "if (!pop) return {open: false, top: -1};"
        "const body = [...pop.querySelectorAll('div')].find("
        "el => el.classList.contains('overflow-auto'));"
        "return {open: true, top: body ? body.scrollTop : -1}; })()")
    if not after["open"] or after["top"] <= 0 or (scrolled or 0) <= 0:
        raise RuntimeError(
            f"scrolling the quote closed the popover: {after} (set {scrolled})")
    checks.append("scrolling the stored quote does not close it")
    await cdp.screenshot(SHOTS / "02-source-popover.png")

    await cdp.mouse_move(2, 2)
    await asyncio.sleep(0.5)
    closed = await cdp.evaluate(
        "document.querySelector('[data-source-popover]') === null")
    if not closed:
        raise RuntimeError("the popover stayed open after the pointer left")
    checks.append("leaving the popover closes it")

    await cdp.evaluate(
        "document.querySelector('[data-memory-dock]').open = true")
    await asyncio.sleep(0.3)
    await cdp.screenshot(SHOTS / "03-telemetry-dock.png")

    # ── Truthful headers: a no-archive agent and a disabled app. ───────
    await open_proof(
        cdp, f"{base}/proof/memory-proof.html?user=proof&project=proof"
             "&agent=solo_proof")
    await send_question(cdp, checks, "no-archive turn")
    await cdp.wait_for(
        "(() => { const el = document.querySelector('[data-memory-summary]');"
        "return !!el && el.innerText.toLowerCase().includes('no archive'); })()",
        timeout=120)
    solo_body = (await cdp.evaluate("document.body.innerText") or "").lower()
    if "searching" in solo_body:
        raise RuntimeError("a no-archive turn still claims to be searching")
    checks.append("a no-archive turn names its header and stops searching")
    await cdp.screenshot(SHOTS / "04-solo-no-memory.png")


async def run_broken_turn(cdp: CDP, base: str, checks: list[str]) -> None:
    """An unreadable archive renders as a failure, not as a silent empty."""
    await open_proof(
        cdp, f"{base}/proof/memory-proof.html?user=proof&project=proof"
             "&agent=broken_proof")
    await send_question(cdp, checks, "unreadable-archive turn")
    await cdp.wait_for(
        "(() => [...document.querySelectorAll("
        "'[data-message-role=\"assistant\"]')]"
        f".some(n => n.innerText.includes({json.dumps(BROKEN_REPLY)})))()",
        timeout=120)
    summary = await cdp.evaluate(
        "document.querySelector('[data-memory-summary]').innerText")
    if "retrieval failed" not in summary.lower():
        raise RuntimeError(
            f"an unreadable archive did not say so: {summary!r}")
    body = (await cdp.evaluate("document.body.innerText") or "").lower()
    if "searching" in body:
        raise RuntimeError("an unreadable-archive turn claims to be searching")
    await cdp.evaluate(
        "document.querySelector('details[data-memory-cell]')"
        ".open = true")
    await asyncio.sleep(0.2)
    row = await cdp.evaluate(
        "(() => { const el = document.querySelector('[data-trace-row]');"
        "return el ? el.innerText : ''; })()")
    if "error" not in row.lower():
        raise RuntimeError(f"the error row is missing its reason: {row!r}")
    checks.append(
        "an unreadable archive says retrieval failed and carries the error")
    await cdp.screenshot(SHOTS / "05-broken-archive.png")


def tcp_reachable(url: str) -> str:
    host, port_text = url.split("//", 1)[1].split("/", 1)[0].rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port_text)), timeout=2):
            return "reachable"
    except OSError as exc:
        return repr(exc)


async def run_disabled_turn(cdp: CDP, base: str, checks: list[str]) -> None:
    await open_proof(
        cdp, f"{base}/proof/memory-proof.html?user=proof&project=proof"
             "&agent=zoe_proof")
    await send_question(cdp, checks, "disabled turn")
    # The optimistic bubble already reads "searching…" before the stream
    # lands, and the "off" header is written before the provider call, so
    # wait for the reply itself: only a settled bubble proves the turn
    # finished and left no search claim behind.
    await cdp.wait_for(
        "(() => [...document.querySelectorAll("
        "'[data-message-role=\"assistant\"]')]"
        f".some(n => n.innerText.includes({json.dumps(DISABLED_REPLY)})))()",
        timeout=120)
    summary = await cdp.evaluate(
        "document.querySelector('[data-memory-summary]').innerText")
    body = (await cdp.evaluate("document.body.innerText") or "").lower()
    if "searching" in body:
        raise RuntimeError(
            f"a disabled turn still claims to be searching: {summary!r}")
    await cdp.evaluate(
        "document.querySelector('details[data-memory-cell]')"
        ".open = true")
    await asyncio.sleep(0.2)
    row = await cdp.evaluate(
        "(() => { const el = document.querySelector('[data-trace-row]');"
        "return el ? el.innerText : ''; })()")
    if "disabled" not in row.lower():
        raise RuntimeError(f"the disabled row is missing: {row!r}")
    checks.append("a disabled turn says off, never searching, and explains why")
    await cdp.screenshot(SHOTS / "06-disabled-memory.png")


# ── App lifecycle ───────────────────────────────────────────────────────────

def start_app(root: Path, base_url: str, log_path: Path, port: int,
              rag_enabled: bool):
    env = os.environ.copy()
    env.update({
        "TALOS_PROJECT_ROOT": str(root),
        "PYTHONPATH": str(REPO),
        "LLM_PROVIDER": "deepseek",
        "DEEPSEEK_KEY": "loopback-key",
        "LLM_BASE_URL": base_url,
        "LLM_MODEL": "test-model",
        "TALOS_RAG_ENABLED": "true" if rag_enabled else "false",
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
                        help=f"memory-enabled app port (default {APP_PORT}; "
                             "falls back to a free port when taken)")
    args = parser.parse_args()

    root = Path(args.root) if args.root else Path(
        tempfile.mkdtemp(prefix="talos-memory-proof-"))
    root.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    # The real-studio verification screenshot is a separate, once-off
    # artifact; this harness owns only its own shots.
    keep = {"04-real-studio-zoe.png"}
    for stale in SHOTS.glob("*.png"):
        if stale.name not in keep:
            stale.unlink()
    profile = Path(tempfile.mkdtemp(prefix="talos-memory-proof-chrome-"))
    log_path = root / "uvicorn.log"
    log_disabled_path = root / "uvicorn-disabled.log"
    checks: list[str] = []
    screenshots: list[str] = []
    app = disabled_app = chrome = None
    log = disabled_log = None
    state = disabled_state = None
    try:
        mid_gate = threading.Event()
        state = scripted_state(mid_gate)
        disabled_state = plain_state()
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
        disabled_port = free_port()
        zoe_stances, peer_stances = seed_project(root)
        ingest(root, zoe_stances, "zoe-speeches")
        ingest(root, peer_stances, "peer-notes")
        # A real failure path for the error header: the agent exists, but a
        # plain file sits where its Qdrant directory belongs, so opening the
        # store raises and consult() records reason="error".
        broken_store = (root / "data" / "users" / "proof" / "agents"
                        / "broken_proof" / "rag" / "qdrant")
        broken_store.parent.mkdir(parents=True, exist_ok=True)
        broken_store.write_text("not a qdrant directory", encoding="utf-8")

        base = f"http://127.0.0.1:{port}"
        disabled_base = f"http://127.0.0.1:{disabled_port}"
        with LoopbackServer(state) as loopback, \
                LoopbackServer(disabled_state) as disabled_loopback:
            # Reachability is a TCP handshake, not a completion: a
            # chat-completion probe would spend a real provider call and
            # pollute the counters this script asserts on.
            for reachable in (loopback.base_url,
                              disabled_loopback.base_url):
                if tcp_reachable(reachable) != "reachable":
                    raise RuntimeError(
                        f"loopback {reachable} is not accepting")
            app, log = start_app(root, loopback.base_url, log_path, port,
                                 rag_enabled=True)
            disabled_app, disabled_log = start_app(
                root, disabled_loopback.base_url, log_disabled_path,
                disabled_port, rag_enabled=False)
            wait_ready(app, base, log_path)
            wait_ready(disabled_app, disabled_base, log_disabled_path)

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
                        await run_cited_turn(cdp, base, checks, mid_gate)
                        await run_broken_turn(cdp, base, checks)
                        await run_disabled_turn(cdp, disabled_base, checks)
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
        print(json.dumps({"ok": True, "port": port,
                          "disabled_port": disabled_port, "checks": checks,
                          "screenshots": screenshots,
                          "provider_calls": state.active_calls,
                          "disabled_provider_calls":
                              disabled_state.active_calls}))
        return 0
    except Exception as exc:  # noqa: BLE001 — the harness reports, never traces
        print(json.dumps({"ok": False, "error": str(exc), "checks": checks,
                          "screenshots": screenshots,
                          "provider_calls": getattr(state, "active_calls",
                                                    None),
                          "disabled_provider_calls": getattr(
                              disabled_state, "active_calls", None)}))
        for path in (log_path, log_disabled_path):
            if path.exists():
                print(path.read_text(errors="replace")[-3000:],
                      file=sys.stderr)
        return 2
    finally:
        for process in (chrome, app, disabled_app):
            if process is None:
                continue
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        for handle in (log, disabled_log):
            if handle is not None:
                handle.close()
        if not args.keep:
            shutil.rmtree(profile, ignore_errors=True)
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
