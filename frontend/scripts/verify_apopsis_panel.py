#!/usr/bin/env python3
"""Real browser E2E for the Apopsis panel against real run files.

Expects ``dist/`` to contain ``proof/apopsis-panel.html`` (``cd frontend &&
npm run build``). It writes real receipt/scores fixtures into a temp project
vault, starts the real FastAPI app, and drives headless Chrome over CDP.

Cases: no receipt, submitted, partial, scored, missing quality, a real 0.0
score, a malformed receipt, dark and light themes, and a credential scan.

Run with the repo's venv::

    venv/bin/python frontend/scripts/verify_apopsis_panel.py

Prints one JSON object ``{ok, checks, screenshots}`` and exits non-zero on a
failed check.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import websockets

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from verify_deliberation_provenance import (  # noqa: E402
    CDP, ensure_visible, free_port, page_ws_url, port_free, start_app,
    start_chrome, wait_ready,
)

SHOTS = REPO / "artifacts" / "apopsis-proof"
APP_PORT = 7873
VAULT = Path("data/users/proof/projects/proof/Verse/02.research_vault")

SCORED = {
    "scores": [
        {"turn_index": 1, "acceptance": 0.72, "quality": 0.61},
        {"turn_index": 2, "acceptance": 0.58, "quality": 0.49},
        {"turn_index": 3, "acceptance": 0.66, "quality": 0.55},
        {"turn_index": 4, "acceptance": 0.61, "quality": 0.52},
    ],
    "unmatched": [],
}
PARTIAL_SCORES = {
    "scores": [
        {"turn_index": 1, "acceptance": 0.5, "quality": 0.4},
        {"turn_index": 2, "acceptance": 0.6},
    ],
    "unmatched": [{"turn_index": 99, "acceptance": 0.3}],
}
MISSING_QUALITY = {
    "scores": [
        {"turn_index": 1, "acceptance": 0.7},
        {"turn_index": 2, "acceptance": 0.8},
        {"turn_index": 3, "acceptance": 0.9},
        {"turn_index": 4, "acceptance": 0.6},
    ],
    "unmatched": [],
}
ZERO = {
    "scores": [
        {"turn_index": 1, "acceptance": 0.0, "quality": 0.0},
        {"turn_index": 2, "acceptance": 0.5, "quality": 0.4},
        {"turn_index": 3, "acceptance": 0.6, "quality": 0.5},
        {"turn_index": 4, "acceptance": 0.7, "quality": 0.6},
    ],
    "unmatched": [],
}


def receipt(case: str, status: str, *, warnings=None) -> dict:
    return {
        "version": "apopsis-client-v0",
        "run_id": f"fixture-{case}",
        "base_url": "http://user:supersecret@127.0.0.1:9",
        "transport": "http",
        "idempotency_key": "a" * 64,
        "payload_sha256": "b" * 64,
        "import_id": f"import-{case}",
        "positions": {
            str(index): f"urn:apopsis:position:fixture:{index:03d}"
            for index in range(1, 5)
        },
        "status": status,
        "last_scores_sha256": "c" * 64 if status == "scored" else "",
        "warnings": warnings or [],
    }


def write_run(root: Path, name: str, *, receipt_data=None, scores=None,
              payload: bool = True, metrics: bool = True,
              raw_receipt: str | None = None,
              raw_scores: str | None = None) -> None:
    run_dir = root / VAULT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if payload:
        (run_dir / "apopsis_payload.json").write_text(json.dumps({
            "version": "apopsis-payload-v0",
            "run_id": f"fixture-{name}",
            "issue": {"label": "The third memorandum"},
        }), encoding="utf-8")
    if metrics:
        (run_dir / "conversation_metrics.ttl").write_text(
            "@prefix ex: <http://example.org/> .\nex:run ex:metric 1 .\n",
            encoding="utf-8")
    if raw_receipt is not None:
        (run_dir / "apopsis_receipt.json").write_text(
            raw_receipt, encoding="utf-8")
    elif receipt_data is not None:
        (run_dir / "apopsis_receipt.json").write_text(
            json.dumps(receipt_data, indent=2), encoding="utf-8")
    if raw_scores is not None:
        (run_dir / "scores.json").write_text(raw_scores, encoding="utf-8")
    elif scores is not None:
        (run_dir / "scores.json").write_text(
            json.dumps(scores, indent=2), encoding="utf-8")


def seed_cases(root: Path) -> None:
    write_run(root, "absent")
    write_run(root, "submitted",
              receipt_data=receipt("submitted", "submitted"))
    write_run(root, "partial",
              receipt_data=receipt(
                  "partial", "partial",
                  warnings=["servlet: sequence stopped after position 2"]),
              scores=PARTIAL_SCORES)
    write_run(root, "scored",
              receipt_data=receipt("scored", "scored"),
              scores=SCORED)
    write_run(root, "missing-quality",
              receipt_data=receipt("missing", "scored"),
              scores=MISSING_QUALITY)
    write_run(root, "zero",
              receipt_data=receipt("zero", "scored"),
              scores=ZERO)
    write_run(root, "malformed",
              raw_receipt="{not json", scores=SCORED)
    write_run(root, "malformed-scores",
              receipt_data=receipt("malformed-scores", "scored"),
              raw_scores="{not json")
    write_run(root, "malformed-nested",
              raw_receipt=json.dumps({
                  **receipt("malformed-nested", "scored"),
                  "positions": {"1": 5},
              }))
    write_run(root, "malformed-warnings",
              raw_receipt=json.dumps({
                  **receipt("malformed-warnings", "scored"),
                  "warnings": "not a list",
              }))


# ── Driver ──────────────────────────────────────────────────────────────────

async def open_case(cdp: CDP, base: str, case: str,
                    theme: str = "dark") -> None:
    await cdp.call("Page.navigate", {"url": (
        f"{base}/proof/apopsis-panel.html?user=proof&project=proof"
        f"&run={case}&turns=4&theme={theme}")})
    await cdp.wait_for(
        "document.querySelector('#deliberation-apopsis-panel') !== null",
        timeout=60)
    await cdp.wait_for(
        "document.querySelector('#deliberation-apopsis-panel')"
        "?.dataset.apopsisState !== 'loading'", timeout=60)


async def text(cdp: CDP, selector: str) -> str:
    return await cdp.evaluate(
        "document.querySelector(" + json.dumps(selector)
        + ")?.innerText ?? ''")


async def svg_text(cdp: CDP, selector: str) -> str:
    # SVG elements have no innerText in Chrome.
    return await cdp.evaluate(
        "document.querySelector(" + json.dumps(selector)
        + ")?.textContent ?? ''")


async def run_cases(cdp: CDP, base: str, checks: list[str]) -> None:
    # ── no receipt ─────────────────────────────────────────────────────────
    await open_case(cdp, base, "absent")
    if await text(cdp, "#apopsis-status") != "Not submitted":
        raise RuntimeError("absent receipt did not render Not submitted")
    if await cdp.evaluate(
            "document.querySelectorAll('[data-apopsis-number]').length") != 0:
        raise RuntimeError("a not-submitted run rendered numbers")
    if await cdp.evaluate(
            "document.querySelector('#apopsis-score-table') !== null"):
        raise RuntimeError("a not-submitted run rendered the score table")
    if await cdp.evaluate(
            "document.querySelector('[data-apopsis-artifact=\"payload\"]')"
            "?.dataset.exists") != "true":
        raise RuntimeError("the existing payload artifact is not detected")
    if await cdp.evaluate(
            "document.querySelector('[data-apopsis-artifact=\"receipt\"]')"
            "?.dataset.exists") != "false":
        raise RuntimeError("a missing receipt is reported as present")
    checks.append("no receipt shows Not submitted with no numbers")
    await cdp.screenshot(SHOTS / "01-absent.png")

    # ── submitted, no scores ───────────────────────────────────────────────
    await open_case(cdp, base, "submitted")
    if await text(cdp, "#apopsis-status") != "Submitted":
        raise RuntimeError("submitted receipt did not render Submitted")
    if await text(cdp, "#apopsis-acceptance-mean") != "—":
        raise RuntimeError("submitted run invented an acceptance mean")
    if await text(cdp, "#apopsis-scored-turns") != "— / 4":
        raise RuntimeError("submitted run invented a scored-turn count")
    if await cdp.evaluate(
            "document.querySelector('#deliberation-apopsis-panel')"
            "?.dataset.apopsisStatus") != "submitted":
        raise RuntimeError("a submitted run is presented as scored")
    if await text(
            cdp, '[data-apopsis-cell="acceptance"][data-turn="1"]') != "—":
        raise RuntimeError("submitted table invented an acceptance value")
    if await text(
            cdp, '[data-apopsis-cell="quality"][data-turn="1"]') != "—":
        raise RuntimeError("submitted table invented a quality value")
    if await cdp.evaluate(
            "document.querySelectorAll('[data-apopsis-bar]').length") != 0:
        raise RuntimeError("submitted run drew score bars")
    if await cdp.evaluate(
            "document.querySelector('#apopsis-chart-empty') === null"):
        raise RuntimeError("submitted run lost its no-scores message")
    checks.append("submitted run shows em dashes, never zeros or Scored")
    await cdp.screenshot(SHOTS / "02-submitted.png")

    # ── partial ────────────────────────────────────────────────────────────
    await open_case(cdp, base, "partial")
    if await text(cdp, "#apopsis-status") != "Partial":
        raise RuntimeError("partial receipt did not render Partial")
    if await text(cdp, "#apopsis-scored-turns") != "2 / 4":
        raise RuntimeError("partial run scored-turn count is wrong")
    if not await cdp.evaluate(
            "document.querySelector('#deliberation-apopsis-panel')?.innerText"
            ".toLowerCase().includes('partial')"):
        raise RuntimeError("partial run lacks its warning")
    if await cdp.evaluate(
            "document.querySelector('#apopsis-status')?.innerText"
            " === 'Scored'"):
        raise RuntimeError("a partial receipt is presented as scored")
    warnings = await cdp.evaluate(
        "[...document.querySelectorAll('[data-apopsis-warning]')]"
        ".map(el => el.innerText)")
    if not any("partial" in warning.lower() for warning in warnings):
        raise RuntimeError(f"partial warning missing: {warnings}")
    checks.append("partial is visibly distinct from scored and warns")
    await cdp.screenshot(SHOTS / "03-partial.png")

    # ── scored ─────────────────────────────────────────────────────────────
    await open_case(cdp, base, "scored")
    if await text(cdp, "#apopsis-status") != "Scored":
        raise RuntimeError("scored receipt did not render Scored")
    if await text(cdp, "#apopsis-import-id") != "import-scored":
        raise RuntimeError("the import id is missing")
    if await text(cdp, "#apopsis-scored-turns") != "4 / 4":
        raise RuntimeError("the scored-turn count is wrong")
    if await text(cdp, "#apopsis-acceptance-mean") != "0.642":
        raise RuntimeError(
            f"acceptance mean is {await text(cdp, '#apopsis-acceptance-mean')}")
    if await text(cdp, "#apopsis-quality-mean") != "0.542":
        raise RuntimeError(
            f"quality mean is {await text(cdp, '#apopsis-quality-mean')}")
    if await text(cdp, "#apopsis-unmatched") != "0":
        raise RuntimeError("the unmatched count is wrong")
    if await text(cdp, '[data-apopsis-cell="acceptance"][data-turn="1"]') \
            != "0.72":
        raise RuntimeError("turn 1 acceptance cell is wrong")
    if await cdp.evaluate(
            "document.querySelectorAll('[data-apopsis-bar]').length") != 8:
        raise RuntimeError("the chart did not draw two bars per turn")
    if await svg_text(
            cdp, '[data-apopsis-bar-label="acceptance"][data-turn="1"]') \
            != "0.72":
        raise RuntimeError("the chart lost its direct labels")
    rows = await cdp.evaluate(
        "document.querySelectorAll('#apopsis-score-table tbody tr').length")
    if rows != 4:
        raise RuntimeError(f"the table has {rows} rows")
    checks.append("scored run shows status, id, means, per-turn values and table")
    await cdp.screenshot(SHOTS / "04-scored-dark.png")

    # ── light theme + colours ──────────────────────────────────────────────
    await open_case(cdp, base, "scored", theme="light")
    light_fill = await cdp.evaluate(
        "getComputedStyle(document.querySelector("
        "'[data-apopsis-bar=\"acceptance\"][data-turn=\"1\"]')).fill")
    light_surface = await cdp.evaluate(
        "getComputedStyle(document.querySelector('#deliberation-apopsis-panel'))"
        ".backgroundColor")
    if light_fill != "rgb(42, 120, 214)":
        raise RuntimeError(f"light series colour is {light_fill!r}")
    if light_surface != "rgb(252, 252, 251)":
        raise RuntimeError(f"light surface is {light_surface!r}")
    checks.append("light theme uses the validated light palette")
    await cdp.screenshot(SHOTS / "05-scored-light.png")

    await open_case(cdp, base, "scored", theme="dark")
    dark_fill = await cdp.evaluate(
        "getComputedStyle(document.querySelector("
        "'[data-apopsis-bar=\"acceptance\"][data-turn=\"1\"]')).fill")
    if dark_fill != "rgb(57, 135, 229)":
        raise RuntimeError(f"dark series colour is {dark_fill!r}")
    checks.append("dark theme uses the validated dark palette")

    # ── missing quality ────────────────────────────────────────────────────
    await open_case(cdp, base, "missing-quality")
    if await text(cdp, '[data-apopsis-cell="quality"][data-turn="1"]') != "—":
        raise RuntimeError("missing quality is not an em dash")
    if await cdp.evaluate(
            "document.querySelector('[data-apopsis-bar=\"quality\"]"
            "[data-turn=\"1\"]') !== null"):
        raise RuntimeError("missing quality drew a zero bar")
    if await svg_text(
            cdp, '[data-apopsis-bar-label="quality"][data-turn="1"]') \
            != "—":
        raise RuntimeError("missing quality has no em-dash label")
    if await text(cdp, "#apopsis-quality-mean") != "—":
        raise RuntimeError("missing quality produced a mean")
    if await text(cdp, "#apopsis-acceptance-mean") != "0.750":
        raise RuntimeError("the acceptance-only mean is wrong")
    checks.append("missing quality is an em dash, never zero")
    await cdp.screenshot(SHOTS / "06-missing-quality.png")

    # ── a real 0.0 ─────────────────────────────────────────────────────────
    await open_case(cdp, base, "zero")
    if await text(cdp, '[data-apopsis-cell="acceptance"][data-turn="1"]') \
            != "0.0":
        raise RuntimeError("a real 0.0 acceptance is not 0.0")
    if await text(cdp, '[data-apopsis-cell="quality"][data-turn="1"]') \
            != "0.0":
        raise RuntimeError("a real 0.0 quality is not 0.0")
    if await svg_text(
            cdp, '[data-apopsis-bar-label="acceptance"][data-turn="1"]') \
            != "0.0":
        raise RuntimeError("a real 0.0 bar lost its label")
    checks.append("a real 0.0 renders as 0.0, not em dash")
    await cdp.screenshot(SHOTS / "07-zero.png")

    # ── malformed receipt ──────────────────────────────────────────────────
    await open_case(cdp, base, "malformed")
    if await cdp.evaluate(
            "document.querySelector('#apopsis-error') === null"):
        raise RuntimeError("a malformed receipt did not render an error")
    checks.append("a malformed receipt is an error state, not a crash")

    for case in ("malformed-scores", "malformed-nested",
                 "malformed-warnings"):
        await open_case(cdp, base, case)
        if await cdp.evaluate(
                "document.querySelector('#apopsis-error') === null"):
            raise RuntimeError(f"{case} did not render an error state")
        if await cdp.evaluate(
                "document.querySelector('#apopsis-score-table') !== null"):
            raise RuntimeError(f"{case} rendered a score table")
    checks.append(
        "malformed scores and nested receipt fields are error states")

    # ── credentials and keyboard ───────────────────────────────────────────
    await open_case(cdp, base, "scored")
    body = await cdp.evaluate("document.body.innerText") or ""
    html = await cdp.evaluate("document.documentElement.outerHTML") or ""
    lowered = (body + "\n" + html).lower()
    if "supersecret" in lowered:
        raise RuntimeError("the receipt credential leaked into the DOM")
    if "authorization" in lowered or "password" in lowered:
        raise RuntimeError("a credential word leaked into the DOM")
    await cdp.evaluate(
        "document.querySelector('#apopsis-reload')?.focus()")
    if await cdp.evaluate("document.activeElement?.id") != "apopsis-reload":
        raise RuntimeError("the reload control is not keyboard focusable")
    checks.append("no receipt credential reaches the DOM; controls focus")


async def drive(port: int, profile: Path, checks: list[str]) -> None:
    debug_port = free_port()
    chrome = start_chrome(
        profile, debug_port,
        f"http://127.0.0.1:{port}/proof/apopsis-panel.html"
        "?user=proof&project=proof&run=absent&turns=4")
    try:
        async with websockets.connect(
                page_ws_url(debug_port), max_size=None) as ws:
            cdp = CDP(ws)
            try:
                await run_cases(cdp, f"http://127.0.0.1:{port}", checks)
            except Exception as exc:
                await cdp.screenshot(SHOTS / "99-failure.png")
                page = await cdp.evaluate("document.body.innerText") or ""
                raise RuntimeError(
                    f"apopsis proof failed: {exc}\n--- page text ---\n"
                    f"{page[:3000]}") from None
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
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--port", type=int, default=APP_PORT)
    args = parser.parse_args()

    root = Path(args.root) if args.root else Path(
        tempfile.mkdtemp(prefix="talos-apopsis-proof-"))
    root.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    for stale in SHOTS.glob("*.png"):
        stale.unlink()
    profile = Path(tempfile.mkdtemp(prefix="talos-apopsis-chrome-"))
    log_path = root / "uvicorn.log"
    checks: list[str] = []
    screenshots: list[str] = []
    app = None
    log = None
    try:
        if args.port != APP_PORT:
            port = args.port
            if not port_free(port):
                raise RuntimeError(f"port {port} is occupied")
        elif port_free(APP_PORT):
            port = APP_PORT
        else:
            port = free_port()
        seed_cases(root)
        app, log = start_app(root, "http://127.0.0.1:1", log_path, port)
        wait_ready(app, f"http://127.0.0.1:{port}", log_path)
        asyncio.run(drive(port, profile, checks))
        screenshots = sorted(str(p) for p in SHOTS.glob("*.png"))
        print(json.dumps({"ok": True, "port": port, "root": str(root),
                          "checks": checks, "screenshots": screenshots}))
        return 0
    except Exception as exc:  # noqa: BLE001 — the harness reports, never traces
        print(json.dumps({"ok": False, "error": str(exc),
                          "checks": checks, "screenshots": screenshots}))
        if log_path.exists():
            print(log_path.read_text(errors="replace")[-3000:],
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
