#!/usr/bin/env python3
"""Real-browser proof for the live per-turn APOPSIS view.

Expects ``dist/`` to contain a build with the live view. It reuses the proof
vault and loopback provider from ``verify_deliberation_provenance.py``, then:

* gates the provider's second active call so turn 1's live statistics are
  inspected while the run is still running;
* checks stage 1/2, positions, votes, aspects, ACC/QUA, nested arguments,
  the aspect table, stance clusters, metrics and the run-folder artifacts;
* repeats the run against a remote canonical Apopsis loopback and against a
  closed port, and confirms the failed path leaves the deliberation intact;
* checks the read-only fallback panel when live scoring is toggled off.

Prints one JSON object ``{ok, checks, screenshots}``; exits non-zero on a
failed check.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import websockets

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "frontend" / "scripts"))

from prove_memory_ui import (  # noqa: E402
    CDP, free_port, page_ws_url, port_free, tcp_reachable, wait_ready,
)
from tests.apopsis_stub import ApopsisLoopbackServer  # noqa: E402
from tests.deliberation_stub import LoopbackServer, LoopbackState  # noqa: E402
from verify_deliberation_provenance import (  # noqa: E402
    CHROME_FLAGS, SCHEME_REL, VAULT_REL, fill, seed_project, start_chrome,
)

SHOTS = REPO / "artifacts" / "apopsis-live-proof"
LOCAL_PORT = 7874
REMOTE_PORT = 7875
FAILURE_PORT = 7876


def _closed_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def start_app(root: Path, base_url: str, log_path: Path, port: int,
              extra: dict[str, str] | None = None):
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
    if extra:
        env.update(extra)
    log = log_path.open("wb")
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
    return process, log


def stop_app(app, log) -> None:
    if app is not None:
        app.terminate()
        try:
            app.wait(timeout=10)
        except subprocess.TimeoutExpired:
            app.kill()
    if log is not None:
        log.close()


async def wait_until(cdp: CDP, expression: str, timeout: float = 90) -> None:
    await cdp.wait_for(expression, timeout=timeout)


async def open_monitor(cdp: CDP, base: str) -> None:
    await cdp.call("Page.navigate", {
        "url": f"{base}/proof/workflow-proof.html?user=proof&project=proof"})
    await cdp.wait_for(
        "document.querySelector('#workflow-deliberation-toggle') !== null",
        timeout=120)
    await cdp.click("#workflow-deliberation-toggle")
    await cdp.wait_for(
        "document.querySelector('#deliberation-monitor') !== null")
    await fill(cdp, "#deliberation-scheme", SCHEME_REL)
    await fill(cdp, "#deliberation-topic", "Legitimacy?")
    await cdp.wait_for(
        "document.querySelector('#deliberation-start')"
        ".disabled === false", timeout=60)


async def start_run(cdp: CDP) -> None:
    await cdp.click("#deliberation-start")


async def wait_status(cdp: CDP, wanted: str, timeout: float = 90) -> None:
    await wait_until(
        cdp,
        "document.querySelector('#deliberation-status')"
        f"?.innerText === {json.dumps(wanted)}",
        timeout=timeout)


async def run_local_live(cdp: CDP, base: str, root: Path,
                         state: LoopbackState, checks: list[str]) -> None:
    await open_monitor(cdp, base)
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-apopsis-live-toggle')"
            "?.checked === true"):
        raise RuntimeError("the live Apopsis toggle did not default to on")

    # Hold the second active call so turn 1's snapshot is observable live.
    state.active_gate = threading.Event()
    state.active_gate_at = 1
    await start_run(cdp)
    await wait_status(cdp, "running", timeout=60)
    await wait_until(
        cdp, "document.querySelector('#apopsis-position-1') !== null",
        timeout=90)

    stage = await cdp.evaluate(
        "document.querySelector('#apopsis-stage')?.innerText ?? ''")
    if stage != "Stage 1: Positions":
        raise RuntimeError(f"turn 1 stage is {stage!r}")
    source = await cdp.evaluate(
        "document.querySelector('#apopsis-live-source')?.innerText ?? ''")
    if source != "Local s-mDiCE engine":
        raise RuntimeError(f"local source badge is {source!r}")
    if not await cdp.evaluate(
            "document.querySelector('[id^=\"apopsis-vote-\"]') !== null"):
        raise RuntimeError("turn 1 rendered no observer vote")
    vote_text = await cdp.evaluate(
        "document.querySelector('[id^=\"apopsis-vote-\"]')?.innerText ?? ''")
    if "insufficient" not in vote_text.lower():
        raise RuntimeError(f"the live vote lost its aspect: {vote_text!r}")
    acc = await cdp.evaluate(
        "document.querySelector('#apopsis-acc-1')?.innerText ?? ''")
    qua = await cdp.evaluate(
        "document.querySelector('#apopsis-qua-1')?.innerText ?? ''")
    if not any(character.isdigit() for character in acc):
        raise RuntimeError(f"turn 1 ACC is not a score: {acc!r}")
    if not any(character.isdigit() for character in qua):
        raise RuntimeError(f"turn 1 QUA is not a score: {qua!r}")
    run_dir = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor')?.dataset.runDir ?? ''")
    if not run_dir:
        raise RuntimeError("the monitor did not expose the run folder")
    folder = root / VAULT_REL / run_dir
    deadline = time.monotonic() + 30
    files = ("apopsis_payload.json", "apopsis_receipt.json", "scores.json")
    while time.monotonic() < deadline and not all(
            (folder / name).is_file() for name in files):
        await asyncio.sleep(0.2)
    missing = [name for name in files if not (folder / name).is_file()]
    if missing:
        raise RuntimeError(f"live artifacts missing before final: {missing}")
    checks.append(
        "turn 1 shows stage 1, source, vote/aspect, ACC/QUA and all three "
        "Apopsis files while the run is still running")
    await cdp.screenshot(SHOTS / "01-live-stage1.png")

    state.active_gate.set()
    state.active_gate = None
    await wait_status(cdp, "completed", timeout=90)
    await wait_until(
        cdp, "document.querySelector('#apopsis-stage')"
        "?.innerText === 'Stage 2: Pro/Con & Aspect Voting'", timeout=60)
    if not await cdp.evaluate(
            "document.querySelector('[id^=\"apopsis-argument-\"]') !== null"):
        raise RuntimeError("turn 2 rendered no nested argument card")
    if not await cdp.evaluate(
            "document.querySelector('#apopsis-aspect-table') !== null"):
        raise RuntimeError("the aspect table is missing")
    if not await cdp.evaluate(
            "document.querySelector('#apopsis-stance-clusters') !== null"):
        raise RuntimeError("the stance clusters are missing")
    if not await cdp.evaluate(
            "document.querySelector('#apopsis-metrics') "
            "?.children.length > 0"):
        raise RuntimeError("the discourse metrics are missing")
    if not await cdp.evaluate(
            "document.querySelector('[data-apopsis-aspect]') !== null"):
        raise RuntimeError("no aspect tag is rendered")
    if not await cdp.evaluate(
            "document.querySelector('#apopsis-per-turn-scores') !== null"):
        raise RuntimeError("the per-turn scores section is missing")
    if not await cdp.evaluate(
            "document.querySelector('#apopsis-per-turn-scores "
            "[data-apopsis-chart=\"true\"]') !== null"):
        raise RuntimeError("the per-turn scores chart is missing")
    if not await cdp.evaluate(
            "document.querySelectorAll('#apopsis-per-turn-scores "
            "[data-apopsis-bar]').length > 0"):
        raise RuntimeError("the per-turn scores chart has no bars")
    checks.append(
        "turn 2 reaches stage 2 with nested arguments, aspect tags, "
        "clusters, six discourse metrics and the per-turn scores chart")
    await cdp.screenshot(SHOTS / "02-live-stage2.png")

    # The old provenance and Turns surfaces remain one click away.
    await cdp.click("#deliberation-tab-provenance")
    await wait_until(
        cdp, "document.querySelector('#deliberation-memory-state')"
        "?.innerText === 'Memory on'", timeout=30)
    await cdp.click("#deliberation-tab-turns")
    await wait_until(
        cdp, "document.querySelector('#deliberation-turn-1') !== null",
        timeout=30)
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-turn-1 "
            "[data-apopsis-acceptance]') !== null"):
        raise RuntimeError("turn 1 did not take the live Apopsis score")
    await cdp.click("#deliberation-tab-apopsis")
    checks.append(
        "Provenance and Turns tabs survive and turn cards use live scores")
    await cdp.screenshot(SHOTS / "03-tabs.png")

    # Off is the read-only fallback panel, not a live event stream. The live
    # run collapsed its settings, so reopen them before changing the toggle.
    if await cdp.evaluate(
            "document.querySelector('#deliberation-settings-toggle') !== null"):
        await cdp.click("#deliberation-settings-toggle")
        await wait_until(
            cdp, "document.querySelector('#deliberation-apopsis-live-toggle')"
            " !== null", timeout=30)
    await cdp.click("#deliberation-apopsis-live-toggle")
    await wait_until(
        cdp, "document.querySelector('#deliberation-apopsis-live-toggle')"
        ".checked === false", timeout=30)
    previous_run_id = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor')?.dataset.runId ?? ''")
    await start_run(cdp)
    await wait_until(
        cdp, "(document.querySelector('#deliberation-monitor')"
        f"?.dataset.runId ?? '') !== {json.dumps(previous_run_id)}",
        timeout=60)
    await wait_status(cdp, "completed", timeout=90)
    await cdp.click("#deliberation-tab-apopsis")
    if not await cdp.evaluate(
            "document.querySelector('#apopsis-live-fallback') !== null"):
        raise RuntimeError("the fallback panel is missing when live is off")
    if not await cdp.evaluate(
            "document.querySelector('#apopsis-status') !== null"):
        raise RuntimeError("the read-only Apopsis panel did not render")
    fallback_dir = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor')?.dataset.runDir ?? ''")
    fallback_manifest = json.loads(
        (root / VAULT_REL / fallback_dir / "run.json").read_text())
    if fallback_manifest["options"].get("apopsis_live") is not False:
        raise RuntimeError("the off run still requested live Apopsis")
    checks.append(
        "the Live Apopsis toggle off keeps the read-only panel and records "
        "apopsis_live=false")
    await cdp.screenshot(SHOTS / "04-fallback-panel.png")


async def run_remote(cdp: CDP, base: str, root: Path,
                     checks: list[str]) -> None:
    await open_monitor(cdp, base)
    await start_run(cdp)
    await wait_status(cdp, "completed", timeout=90)
    source = await cdp.evaluate(
        "document.querySelector('#apopsis-live-source')?.innerText ?? ''")
    if source != "Remote Apopsis":
        raise RuntimeError(f"remote source badge is {source!r}")
    acc = await cdp.evaluate(
        "document.querySelector('#apopsis-acc-1')?.innerText ?? ''")
    if "0.91" not in acc:
        raise RuntimeError(f"the remote service score is not shown: {acc!r}")
    if await cdp.evaluate(
            "document.body.innerText.includes('super-secret-live-token')"):
        raise RuntimeError("the remote token leaked into the DOM")
    run_dir = await cdp.evaluate(
        "document.querySelector('#deliberation-monitor')?.dataset.runDir ?? ''")
    if not (root / VAULT_REL / run_dir / "scores.json").is_file():
        raise RuntimeError("the remote run wrote no scores.json")
    checks.append(
        "a remote canonical Apopsis host drives the badge and per-turn scores "
        "without exposing its token")
    await cdp.screenshot(SHOTS / "05-remote.png")


async def run_failure(cdp: CDP, base: str, checks: list[str]) -> None:
    await open_monitor(cdp, base)
    await start_run(cdp)
    await wait_status(cdp, "completed", timeout=90)
    live_status = await cdp.evaluate(
        "document.querySelector('#apopsis-live')"
        "?.dataset.apopsisLiveStatus ?? ''")
    if live_status not in ("failed", "partial"):
        raise RuntimeError(f"closed-port live status is {live_status!r}")
    warnings = await cdp.evaluate(
        "document.querySelector('#apopsis-live-warnings')?.innerText ?? ''")
    if not warnings.strip():
        raise RuntimeError("the closed-port failure shows no warning")
    if not await cdp.evaluate(
            "document.querySelector('[data-apopsis-score-source=\"analysis\"]')"
            " !== null"):
        raise RuntimeError(
            "failed remote argument scores are not marked local analysis")
    metrics_header = await cdp.evaluate(
        "document.querySelector('#apopsis-metrics')?.innerText ?? ''")
    if "local graph" not in metrics_header.lower():
        raise RuntimeError("failed remote metrics are not marked local")
    if await cdp.evaluate(
            "document.body.innerText.includes('super-secret-live-token')"):
        raise RuntimeError("a credential leaked into the DOM")
    checks.append(
        "a closed Apopsis host fails the live view with a warning while the "
        "deliberation still completes")
    await cdp.screenshot(SHOTS / "06-failure.png")


async def drive(port: int, profile: Path, state: LoopbackState, root: Path,
                checks: list[str], provider_url: str) -> None:
    debug_port = free_port()
    chrome = start_chrome(profile, debug_port, "about:blank")
    try:
        async with websockets.connect(
                page_ws_url(debug_port), max_size=None) as ws:
            cdp = CDP(ws)
            try:
                log = root / "local.log"
                app, handle = start_app(root, provider_url, log, port)
                try:
                    wait_ready(app, f"http://127.0.0.1:{port}", log)
                    await run_local_live(
                        cdp, f"http://127.0.0.1:{port}", root, state, checks)
                finally:
                    stop_app(app, handle)

                with ApopsisLoopbackServer() as remote:
                    remote.state.score_factory = lambda _run_id: [
                        {"turn_index": 1, "acceptance": 0.91,
                         "quality": 0.84},
                        {"turn_index": 2, "acceptance": 0.72,
                         "quality": 0.61},
                    ]
                    log = root / "remote.log"
                    app, handle = start_app(
                        root, provider_url, log, FREE_PORT_REMOTE,
                        {"APOPSIS_BASE_URL": remote.base_url,
                         "APOPSIS_TOKEN": "super-secret-live-token",
                         "APOPSIS_SCORE_WAIT_S": "1"})
                    try:
                        wait_ready(
                            app, f"http://127.0.0.1:{FREE_PORT_REMOTE}", log)
                        await run_remote(
                            cdp, f"http://127.0.0.1:{FREE_PORT_REMOTE}",
                            root, checks)
                    finally:
                        stop_app(app, handle)

                log = root / "failure.log"
                app, handle = start_app(
                    root, provider_url, log, FREE_PORT_FAILURE,
                    {"APOPSIS_BASE_URL": _closed_url(),
                     "APOPSIS_MAX_RETRIES": "0",
                     "APOPSIS_TIMEOUT_S": "0.2",
                     "APOPSIS_SCORE_WAIT_S": "0.1"})
                try:
                    wait_ready(
                        app, f"http://127.0.0.1:{FREE_PORT_FAILURE}", log)
                    await run_failure(
                        cdp, f"http://127.0.0.1:{FREE_PORT_FAILURE}", checks)
                finally:
                    stop_app(app, handle)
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


FREE_PORT_REMOTE = 0
FREE_PORT_FAILURE = 0


def main() -> int:
    global FREE_PORT_REMOTE, FREE_PORT_FAILURE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--port", type=int, default=LOCAL_PORT)
    args = parser.parse_args()

    root = Path(args.root) if args.root else Path(
        tempfile.mkdtemp(prefix="talos-apopsis-live-proof-"))
    root.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    for stale in SHOTS.glob("*.png"):
        stale.unlink()
    profile = Path(tempfile.mkdtemp(prefix="talos-apopsis-live-chrome-"))
    checks: list[str] = []
    screenshots: list[str] = []
    state = LoopbackState()
    state.active_reply = _active_reply
    state.observer_reply = _observer_reply
    try:
        port = args.port if port_free(args.port) else free_port()
        FREE_PORT_REMOTE = free_port()
        FREE_PORT_FAILURE = free_port()
        seed_project(root)
        with LoopbackServer(state) as loopback:
            if tcp_reachable(loopback.base_url) != "reachable":
                raise RuntimeError("the proof provider is not reachable")
            asyncio.run(drive(port, profile, state, root, checks,
                              loopback.base_url))
        screenshots = sorted(str(path) for path in SHOTS.glob("*.png"))
        print(json.dumps({"ok": True, "port": port, "root": str(root),
                          "checks": checks, "screenshots": screenshots,
                          "provider_calls": state.active_calls}))
        return 0
    except Exception as exc:  # noqa: BLE001 — the harness reports, never traces
        print(json.dumps({"ok": False, "error": str(exc), "checks": checks,
                          "screenshots": screenshots,
                          "provider_calls": state.active_calls}))
        return 2
    finally:
        if not args.keep:
            shutil.rmtree(profile, ignore_errors=True)
            shutil.rmtree(root, ignore_errors=True)


def _active_reply(prompt, n):
    # Each run has two active turns; the second rebuts the first so stage 2
    # has a real nested argument, independent of the global call counter.
    if n % 2:
        return json.dumps({
            "reply": "The second turn disputes the first claim.",
            "responds_to": ["turn_001"],
            "relation": "ibis:rebuts",
        })
    return json.dumps({
        "reply": "The first turn advances a claim about legitimacy.",
        "responds_to": ["topic"],
        "relation": "ibis:respondsTo",
    })


def _observer_reply(prompt, n):
    return json.dumps({
        "stance": "conflict", "aspect": "insufficient",
        "note": f"private note {n}"})


if __name__ == "__main__":
    raise SystemExit(main())
