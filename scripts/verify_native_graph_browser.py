"""Browser E2E: the native Obsidian graph canvas replaces both Vis.js viewers.

Not product code. Serves the built SPA through the real app, seeds a temp
``TALOS_PROJECT_ROOT`` with a workflow vault, and drives headless Chrome over
CDP: Screen 3's discourse canvas and the Workflow Studio's RDF view must both
be one native SVG component with a hand-rolled force layout, without an
iframe, and with working drag, zoom, fit, selection, search dimming and
freeze/resume.

Reuses the CDP and stack helpers the earlier browser proofs use
(``/tmp/talos_canvas_chat_browser.py`` and ``/tmp/talos_spatial_browser.py``).
Run with the repo's venv: ``venv/bin/python scripts/verify_native_graph_browser.py``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, "/tmp")
import talos_canvas_chat_browser as h  # noqa: E402  (CDP + stack helpers)

SHOT = Path("/tmp/talos-native-graph.png")
SHOT_WORKFLOW = Path("/tmp/talos-native-graph-workflow.png")
PROJECT = "thesis"
VAULT = Path("Verse") / "02.research_vault" / "04_Workflows"

GRAPH_STATE_JS = """
(() => {
  const svg = document.querySelector('#talos-obsidian-graph');
  if (!svg) return null;
  const groups = [...svg.querySelectorAll('[data-node-id]')];
  const edges = [...svg.querySelectorAll('[data-edge-type]')];
  return {
    zoom: Number(svg.getAttribute('data-zoom')),
    nodes: groups.map(group => ({
      id: group.getAttribute('data-node-id'),
      label: group.getAttribute('data-label'),
      pos: group.getAttribute('data-pos'),
      dimmed: group.getAttribute('data-dimmed'),
    })),
    edges: edges.length,
    iframe: !!document.querySelector('#talos-vis-iframe'),
    workflowIframe: !!document.querySelector('#workflow-vis-iframe'),
  };
})()
"""

# Pick a node the pointer can actually reach: scroll the canvas to the middle
# of the viewport, then keep the first node whose marker centre hit-tests back
# to its own group (the inspector HUD and toolbars occlude parts of the pane).
PICK_NODE_JS = """
(avoid) => {
  const svg = document.querySelector('#talos-obsidian-graph');
  if (!svg) return null;
  const groups = [...svg.querySelectorAll('[data-node-id]')];
  for (const group of groups) {
    const shape = group.querySelector('circle, rect');
    if (!shape) continue;
    const rect = shape.getBoundingClientRect();
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    if (x < 2 || y < 2 || x > window.innerWidth - 2
        || y > window.innerHeight - 2) continue;
    const hit = document.elementFromPoint(x, y);
    const owner = hit && hit.closest('[data-node-id]');
    if (!owner || owner !== group) continue;
    const id = group.getAttribute('data-node-id');
    if (avoid && avoid.includes(id)) continue;
    return {id, label: group.getAttribute('data-label'), x, y,
            pos: group.getAttribute('data-pos')};
  }
  return null;
}
"""

FIT_INSIDE_JS = """
(() => {
  const svg = document.querySelector('#talos-obsidian-graph');
  if (!svg) return null;
  const box = svg.getBoundingClientRect();
  const shapes = [...svg.querySelectorAll('[data-node-id] circle, [data-node-id] rect')];
  if (!shapes.length) return [];
  return shapes.map(shape => {
    const rect = shape.getBoundingClientRect();
    return rect.left >= box.left - 2 && rect.top >= box.top - 2
      && rect.right <= box.right + 2 && rect.bottom <= box.bottom + 2;
  });
})()
"""


# ── Fixture ─────────────────────────────────────────────────────────────────

def agent_note(agent_id: str, title: str, model: str, body: str,
               outputs: list[str]) -> str:
    lines = [
        "---",
        "type: agent-workflow-node",
        f"agent_id: {agent_id}",
        "pipeline: native_graph_demo",
        f"title: {title}",
        f"model: {model}",
    ]
    if outputs:
        lines.append("outputs:")
        for target in outputs:
            lines.append(f'  - "[[{target}]]"')
    lines += ["---", "", body, ""]
    return "\n".join(lines)


def seed_account(root: Path, username: str) -> None:
    """Give one account the project and its workflow vault.

    The shared workspace has changed which profile ``Quick Demo`` signs in
    before, so seed both the owner and the demo account: whichever the UI
    picks must find the same project and notes.
    """
    vault = root / "data" / "users" / username / "projects" / PROJECT / VAULT
    vault.mkdir(parents=True)
    (vault / "alpha_agent.md").write_text(
        agent_note(
            "alpha_agent", "Alpha Analyst", "alpha-model",
            "You are the Alpha analyst. Read the record and state a claim.",
            ["beta_agent"],
        ),
        encoding="utf-8",
    )
    (vault / "beta_agent.md").write_text(
        agent_note(
            "beta_agent", "Beta Synthesizer", "beta-model",
            "You are the Beta synthesizer. Weigh the claims and answer.",
            [],
        ),
        encoding="utf-8",
    )
    (root / "data" / "users" / username / ".credentials.json").write_text(
        json.dumps({
            "username": username,
            "password": hashlib.sha256(b"demo1234").hexdigest(),
        }),
        encoding="utf-8",
    )


def setup_project() -> Path:
    root = Path(tempfile.mkdtemp(prefix="talos-native-graph-"))
    for username in ("Panos", "researcher_alpha"):
        seed_account(root, username)
    return root


def start_stack(root: Path, api_port: int, debug_port: int,
                profile: Path, log_path: Path):
    env = os.environ.copy()
    env.update({
        "TALOS_PROJECT_ROOT": str(root),
        "PYTHONPATH": str(REPO),
    })
    log = log_path.open("wb")
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
         "--port", str(api_port), "--log-level", "warning"],
        cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    chrome = subprocess.Popen([
        shutil.which("google-chrome") or "chromium",
        "--headless=new", "--no-sandbox", "--disable-gpu",
        "--disable-dev-shm-usage", "--window-size=1440,1200",
        f"--remote-debugging-port={debug_port}",
        f"--user-data-dir={profile}", "about:blank",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return api, chrome, log


# ── Interaction helpers ─────────────────────────────────────────────────────

async def graph_state(cdp):
    return await cdp.evaluate(GRAPH_STATE_JS)


async def wait_graph(cdp, min_nodes: int = 1, min_edges: int = 1,
                     timeout: int = 30):
    await h.wait_for_value(
        cdp,
        "(() => { const svg = document.querySelector('#talos-obsidian-graph');"
        "return svg ? {nodes: svg.querySelectorAll('[data-node-id]').length,"
        " edges: svg.querySelectorAll('[data-edge-type]').length} : null; })()",
        lambda value: bool(value
                           and value["nodes"] >= min_nodes
                           and value["edges"] >= min_edges),
        timeout,
    )


async def wait_stable(cdp, timeout: int = 30):
    """Wait until no node's data-pos changes across a 400 ms window."""
    deadline = time.monotonic() + timeout
    previous = None
    last = None
    while time.monotonic() < deadline:
        last = await graph_state(cdp)
        positions = tuple(node["pos"] for node in last["nodes"]) if last else None
        if positions and positions == previous:
            return last
        previous = positions
        await asyncio.sleep(0.4)
    raise RuntimeError(f"graph never stabilized; last={last!r}")


async def scroll_graph_into_view(cdp) -> None:
    await cdp.evaluate(
        "document.querySelector('#talos-obsidian-graph')"
        ".scrollIntoView({block: 'center'}); true")
    await asyncio.sleep(0.35)


async def pick_node(cdp, avoid: list[str] | None = None):
    await scroll_graph_into_view(cdp)
    node = await cdp.evaluate(
        "(%s)(%s)" % (PICK_NODE_JS, json.dumps(avoid or [])))
    if node is None:
        raise RuntimeError(f"no clickable node found (avoiding {avoid!r})")
    return node


async def click_point(cdp, x: float, y: float) -> None:
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseMoved", "x": x, "y": y})
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mousePressed", "x": x, "y": y,
        "button": "left", "buttons": 1, "clickCount": 1})
    await asyncio.sleep(0.05)
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseReleased", "x": x, "y": y,
        "button": "left", "buttons": 0, "clickCount": 1})
    await asyncio.sleep(0.3)


async def press_and_move(cdp, x: float, y: float, dx: float, dy: float,
                         steps: int = 6) -> None:
    """Press on a node and move the pointer, leaving the button held."""
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseMoved", "x": x, "y": y})
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mousePressed", "x": x, "y": y,
        "button": "left", "buttons": 1, "clickCount": 1})
    for step in range(1, steps + 1):
        await cdp.call("Input.dispatchMouseEvent", {
            "type": "mouseMoved",
            "x": x + dx * step / steps,
            "y": y + dy * step / steps,
            "button": "left", "buttons": 1,
        })
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.15)


async def release_point(cdp, x: float, y: float) -> None:
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseReleased", "x": x, "y": y,
        "button": "left", "buttons": 0, "clickCount": 1})
    await asyncio.sleep(0.3)


async def wheel_point(cdp, x: float, y: float, delta_y: float = -240.0) -> None:
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseWheel", "x": x, "y": y,
        "deltaX": 0, "deltaY": delta_y})


async def set_input(cdp, selector: str, value: str) -> None:
    await h.wait_for(
        cdp, f"document.querySelector({json.dumps(selector)}) !== null")
    await cdp.evaluate(
        "(() => { const el = document.querySelector(%s);"
        "const setter = Object.getOwnPropertyDescriptor("
        "HTMLInputElement.prototype, 'value').set;"
        "setter.call(el, %s);"
        "el.dispatchEvent(new Event('input', {bubbles: true}));"
        "el.focus(); return el.value; })()"
        % (json.dumps(selector), json.dumps(value))
    )


async def inspector_text(cdp) -> str:
    return await cdp.evaluate(
        "document.querySelector('#talos-node-inspector')?.innerText || ''")


# ── Screen 3: the discourse canvas ─────────────────────────────────────────

async def verify_screen_3(cdp) -> None:
    await cdp.evaluate("document.querySelector('#nav-screen-3').click()")
    await h.wait_for(
        cdp, "document.querySelector('#talos-obsidian-graph') !== null", 30)

    # 1. Native SVG, no iframe, real nodes and edges.
    await wait_graph(cdp)
    state = await graph_state(cdp)
    assert not state["iframe"], state
    assert await cdp.evaluate(
        "document.querySelector('#talos-vis-iframe') === null")
    assert len(state["nodes"]) > 0 and state["edges"] > 0, state
    assert await cdp.evaluate(
        "document.querySelector('#talos-obsidian-graph').tagName"
        ".toLowerCase() === 'svg'")
    print(f"screen 3 native graph: {len(state['nodes'])} nodes, "
          f"{state['edges']} edges, zoom={state['zoom']}")

    # 2. Drag causality: freeze the layout first, so only the drag math can
    # move the node, then hold the pointer at the end of the drag and check
    # that the node travelled exactly the pointer delta in graph units.
    await cdp.evaluate("document.querySelector('#obsidian-graph-freeze').click()")
    await h.wait_for_value(
        cdp,
        "document.querySelector('#obsidian-graph-freeze')"
        ".getAttribute('aria-pressed')",
        lambda value: value == "true")
    await wait_stable(cdp)
    node = await pick_node(cdp)
    before_x, before_y = (float(value) for value in node["pos"].split(","))
    zoom = (await graph_state(cdp))["zoom"]
    await press_and_move(cdp, node["x"], node["y"], 80, 40)
    held = next(entry for entry in (await graph_state(cdp))["nodes"]
                if entry["id"] == node["id"])
    held_x, held_y = (float(value) for value in held["pos"].split(","))
    expected_x = before_x + 80 / zoom
    expected_y = before_y + 40 / zoom
    assert abs(held_x - expected_x) <= 0.5, (
        node["id"], node["pos"], held["pos"], expected_x, expected_y)
    assert abs(held_y - expected_y) <= 0.5, (
        node["id"], node["pos"], held["pos"], expected_x, expected_y)
    print(f"drag causality {node['id']}: {node['pos']} + (80,40)/{zoom} "
          f"-> {held['pos']} (expected {expected_x:.2f},{expected_y:.2f})")
    await release_point(cdp, node["x"] + 80, node["y"] + 40)
    await cdp.evaluate("document.querySelector('#obsidian-graph-freeze').click()")
    await h.wait_for_value(
        cdp,
        "document.querySelector('#obsidian-graph-freeze')"
        ".getAttribute('aria-pressed')",
        lambda value: value == "false")
    await wait_stable(cdp)

    # 3. Wheel zoom (anchored at the pointer), then Fit frames every node.
    await cdp.evaluate("document.querySelector('#obsidian-graph-fit').click()")
    await asyncio.sleep(0.3)
    zoom_before = (await graph_state(cdp))["zoom"]
    box = await cdp.evaluate(
        "(() => { const r = document.querySelector('#talos-obsidian-graph')"
        ".getBoundingClientRect(); return {x: r.left + r.width / 2,"
        " y: r.top + r.height / 2}; })()")
    await wheel_point(cdp, box["x"], box["y"])
    zoom_after = await h.wait_for_value(
        cdp,
        "Number(document.querySelector('#talos-obsidian-graph')"
        ".getAttribute('data-zoom'))",
        lambda value: value > zoom_before)
    assert zoom_after > zoom_before, (zoom_before, zoom_after)
    await cdp.evaluate("document.querySelector('#obsidian-graph-fit').click()")
    await asyncio.sleep(0.3)
    inside = await cdp.evaluate(FIT_INSIDE_JS)
    assert inside and all(inside), inside
    print(f"wheel zoom {zoom_before} -> {zoom_after}; fit keeps "
          f"{len(inside)} node markers inside the viewport")

    # 4. A plain click must select without reheating the settled layout:
    # sample all data-pos (settled), click a node without moving, then assert
    # the node itself did not drift. This probe must not use Freeze --
    # startLoop already no-ops while frozen, which would hide the defect.
    await wait_stable(cdp)
    current = await inspector_text(cdp)
    clicked = await pick_node(cdp, avoid=[entry["id"] for entry in
                                          (await graph_state(cdp))["nodes"]
                                          if entry["id"] in current])
    await click_point(cdp, clicked["x"], clicked["y"])
    await h.wait_for(
        cdp, "document.querySelector('#talos-node-inspector') !== null")
    text = await h.wait_for_value(
        cdp,
        "document.querySelector('#talos-node-inspector').innerText",
        lambda value: clicked["id"] in (value or ""))
    assert clicked["id"] in text, (clicked["id"], text[:300])
    await asyncio.sleep(0.4)
    after_click = next(
        entry for entry in (await graph_state(cdp))["nodes"]
        if entry["id"] == clicked["id"])
    assert after_click["pos"] == clicked["pos"], (
        clicked["id"], clicked["pos"], after_click["pos"])
    print(f"plain click {clicked['id']} filled the inspector and kept "
          f"{clicked['pos']}")

    # 5. Search dims every non-matching node; the match stays lit.
    state = await graph_state(cdp)
    match = state["nodes"][0]
    await set_input(cdp, "#obsidian-graph-search", match["label"])
    await h.wait_for(
        cdp,
        "document.querySelector('#talos-obsidian-graph "
        "[data-node-id][data-dimmed=\"true\"]') !== null")
    # The node groups fade to 0.15 over 120 ms; wait for the transition to
    # settle before measuring, so the assertion sees the painted state.
    await h.wait_for_value(
        cdp,
        "(() => { const group = document.querySelector('#talos-obsidian-graph "
        "[data-node-id][data-dimmed=\"true\"]');"
        "return group ? Number(getComputedStyle(group).opacity) : null; })()",
        lambda value: value is not None and value < 0.2)
    dimming = await cdp.evaluate(
        "(() => [...document.querySelectorAll('#talos-obsidian-graph "
        "[data-node-id]')].map(group => ({"
        "id: group.getAttribute('data-node-id'),"
        "label: group.getAttribute('data-label'),"
        "dimmed: group.getAttribute('data-dimmed'),"
        "opacity: getComputedStyle(group).opacity})))()")
    matched = [entry for entry in dimming if entry["label"] == match["label"]]
    assert len(matched) == 1, (match["label"], dimming)
    assert matched[0]["dimmed"] != "true", matched[0]
    assert float(matched[0]["opacity"]) == 1.0, matched[0]
    for entry in dimming:
        if entry is matched[0]:
            continue
        assert entry["dimmed"] == "true", entry
        assert float(entry["opacity"]) < 0.2, entry
    print(f"search '{match['label']}' dimmed "
          f"{len(dimming) - 1} of {len(dimming)} nodes")
    await set_input(cdp, "#obsidian-graph-search", "")

    # 6. Freeze stops the loop; the second click resumes it.
    await h.wait_for(
        cdp, "document.querySelector('#obsidian-graph-freeze') !== null")
    await cdp.evaluate("document.querySelector('#obsidian-graph-freeze').click()")
    await h.wait_for_value(
        cdp,
        "document.querySelector('#obsidian-graph-freeze')"
        ".getAttribute('aria-pressed')",
        lambda value: value == "true")
    frozen_pos = (await graph_state(cdp))["nodes"][0]["pos"]
    await asyncio.sleep(0.4)
    frozen_again = (await graph_state(cdp))["nodes"][0]["pos"]
    assert frozen_again == frozen_pos, (frozen_pos, frozen_again)
    await cdp.evaluate("document.querySelector('#obsidian-graph-freeze').click()")
    await h.wait_for_value(
        cdp,
        "document.querySelector('#obsidian-graph-freeze')"
        ".getAttribute('aria-pressed')",
        lambda value: value == "false")
    resumed = await h.wait_for_value(
        cdp,
        "document.querySelector('#talos-obsidian-graph "
        "[data-node-id]').getAttribute('data-pos')",
        lambda value: bool(value) and value != frozen_pos,
        10)
    assert resumed != frozen_pos, (frozen_pos, resumed)
    print(f"freeze held {frozen_pos}; resume moved it to {resumed}")

    shot = await cdp.call("Page.captureScreenshot", {"format": "png"})
    SHOT.write_bytes(base64.b64decode(shot["data"]))
    print(f"screenshot: {SHOT}")


# ── Screen 4: the Workflow Studio RDF view ─────────────────────────────────

async def verify_screen_4(cdp) -> None:
    await cdp.evaluate("document.querySelector('#nav-screen-4').click()")
    await h.wait_for(
        cdp, "document.querySelector('#screen-4-container') !== null")
    await h.wait_for(
        cdp, "document.querySelector('#talos-obsidian-graph') !== null", 30)
    await wait_graph(cdp, min_nodes=2, min_edges=1, timeout=30)
    assert await cdp.evaluate(
        "document.querySelector('#workflow-vis-iframe') === null")
    await h.wait_for(
        cdp, "document.querySelector('#workflow-view-rdf') !== null")
    await cdp.evaluate("document.querySelector('#workflow-view-rdf').click()")
    await h.wait_for_value(
        cdp,
        "document.querySelector('#workflow-view-rdf')"
        ".getAttribute('aria-pressed')",
        lambda value: value == "true")

    state = await graph_state(cdp)
    ids = {entry["id"] for entry in state["nodes"]}
    assert ids == {"alpha_agent", "beta_agent"}, state
    print(f"workflow canvas: {sorted(ids)}, {state['edges']} edge")

    await wait_stable(cdp)
    current = await cdp.evaluate(
        "document.querySelector('#screen-4-container').innerText")
    avoid = [agent_id for agent_id in ids if agent_id in current]
    target = await pick_node(cdp, avoid=avoid)
    await click_point(cdp, target["x"], target["y"])
    text = await h.wait_for_value(
        cdp,
        "document.querySelector('#screen-4-container').innerText",
        lambda value: target["id"] in (value or ""))
    assert target["id"] in text, (target["id"], text[:400])
    # The inspector, not just the canvas label, carries the selected note.
    assert await cdp.evaluate(
        "(() => { const aside = document.querySelector('#screen-4-container "
        "aside'); return aside ? aside.innerText.includes(%s) : false; })()"
        % json.dumps(target["id"]))
    print(f"click {target['id']} selected its note in the inspector")

    shot = await cdp.call("Page.captureScreenshot", {"format": "png"})
    SHOT_WORKFLOW.write_bytes(base64.b64decode(shot["data"]))
    print(f"screenshot: {SHOT_WORKFLOW}")


async def check_no_page_exceptions(cdp) -> None:
    await cdp.drain(0.5)
    exceptions = [
        event for event in cdp.events
        if event.get("method") == "Runtime.exceptionThrown"
    ]
    assert not exceptions, exceptions[:2]


async def run(cdp, base: str) -> None:
    await cdp.call("Page.enable")
    await cdp.call("Runtime.enable")
    await cdp.call("Page.navigate", {"url": f"{base}/"})

    await h.wait_for(cdp, "document.querySelector('#logging-page') !== null")
    clicked = await cdp.evaluate(
        "(() => { const button = [...document.querySelectorAll('button')]"
        ".find(el => el.textContent.includes('Quick Demo'));"
        "if (!button) return false; button.click(); return true; })()")
    assert clicked, "Quick Demo button not found"
    await h.wait_for(cdp, "document.querySelector('#talos-app') !== null")
    await h.wait_for(cdp, "document.querySelector('#nav-screen-3') !== null")

    await verify_screen_3(cdp)
    await verify_screen_4(cdp)
    await check_no_page_exceptions(cdp)
    print("BROWSER NATIVE GRAPH E2E OK")


async def main_async(ws_url: str, base: str) -> None:
    async with websockets.connect(ws_url, max_size=None) as ws:
        cdp = h.CDP(ws)
        try:
            await run(cdp, base)
        except Exception:
            try:
                shot = await cdp.call("Page.captureScreenshot", {"format": "png"})
                Path("/tmp/talos-native-graph-failure.png").write_bytes(
                    base64.b64decode(shot["data"]))
                print("PAGE TEXT:\n" + (await cdp.evaluate(
                    "document.body.innerText"))[:5000], file=sys.stderr)
            except Exception as exc:  # noqa: BLE001 — best-effort diagnostics
                print(f"failure capture failed: {exc}", file=sys.stderr)
            raise


def main() -> None:
    root = setup_project()
    api_port, debug_port = h.free_port(), h.free_port()
    profile = Path(tempfile.mkdtemp(prefix="talos-native-graph-chrome-"))
    log_path = root / "uvicorn.log"
    api, chrome, log = start_stack(root, api_port, debug_port, profile, log_path)
    base = f"http://127.0.0.1:{api_port}"
    try:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(base + "/", timeout=2) as response:
                    response.read()
                break
            except Exception:
                if api.poll() is not None:
                    raise RuntimeError(
                        f"uvicorn exited: {api.returncode}\n"
                        f"{log_path.read_text(errors='replace')[-4000:]}")
                time.sleep(0.25)
        else:
            raise RuntimeError("uvicorn never became ready")
        ws_url = h.page_websocket_url(f"http://127.0.0.1:{debug_port}", base)
        asyncio.run(main_async(ws_url, base))
    finally:
        chrome.terminate()
        api.terminate()
        for process in (chrome, api):
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        log.close()
        print(f"temp root: {root}")


if __name__ == "__main__":
    main()
