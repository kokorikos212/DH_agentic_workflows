"""The read-only experiment validator CLI, driven end to end.

Every case builds a real temp vault with real Markdown and canvas JSON and
runs ``scripts/validate_experiment.py`` as a subprocess, so the assertions
cover the same path an author takes: bootstrap, the real planner and the
process exit code.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "validate_experiment.py"


def _agent_note(path, agent_id, label, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        f"type: agent-workflow-node\nagent_id: {agent_id}\ntitle: {label}\n"
        "model: default\ntemperature: 0.3\n"
        "---\n\n"
        f"{body}\n", encoding="utf-8")


def _scenario(path, title="Harbour", max_chars=None,
              topic="Decide the fate of the harbour."):
    meta = "type: experiment-topic\n" f"title: {title}\n"
    if max_chars is not None:
        meta += f"max_chars: {max_chars}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\n{meta}---\n\n# {title}\n\n## Experiment topic\n\n"
        f"{topic}\n\n## Run notes\n\nNever send this line.\n",
        encoding="utf-8")


def _canvas(path, refs, edges, extra_nodes=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = [{"id": node_id, "type": "file", "file": ref,
              "x": 0, "y": 0, "width": 300, "height": 200}
             for node_id, ref in refs] + list(extra_nodes)
    path.write_text(json.dumps({"nodes": nodes, "edges": [
        {"id": f"e{i}", "fromNode": s, "toNode": t}
        for i, (s, t) in enumerate(edges, start=1)]}), encoding="utf-8")


def _vault(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    cast = vault / "04_Workflows" / "cast"
    _agent_note(cast / "alpha.md", "alpha", "Alpha", "You are Alpha.")
    _agent_note(cast / "beta.md", "beta", "Beta", "You are Beta.")
    _agent_note(cast / "gamma.md", "gamma", "Gamma", "You are Gamma.")
    _scenario(vault / "EXPERIMENTS" / "Senarios" / "Harbour.md")
    _canvas(vault / "EXPERIMENTS" / "Schemas" / "triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3"), ("n3", "n1")])
    return vault


def _run(vault, scenario="Harbour", schema="triad", as_json=False):
    args = [sys.executable, str(SCRIPT), "--vault", str(vault),
            "--scenario", scenario, "--schema", schema]
    if as_json:
        args.append("--json")
    return subprocess.run(args, capture_output=True, text=True,
                          cwd=str(PROJECT_ROOT))


def test_valid_closed_loop_reports_the_chain(tmp_path):
    result = _run(_vault(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout
    assert "scenario: Harbour (max_chars=600, topic_chars=31)" in result.stdout
    assert "cast: alpha → beta → gamma → alpha" in result.stdout
    assert "closed_loop: true" in result.stdout


def test_valid_open_chain_reports_the_chain(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3")])
    result = _run(vault)
    assert result.returncode == 0, result.stderr
    assert "cast: alpha → beta → gamma" in result.stdout
    assert "closed_loop: false" in result.stdout


def test_json_output_is_machine_readable(tmp_path):
    result = _run(_vault(tmp_path), as_json=True)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["cast"] == ["alpha", "beta", "gamma"]
    assert data["closed_loop"] is True
    assert data["turns"][-1] == {"index": 3, "speaker": "gamma",
                                 "target": "alpha", "closes_loop": True}


def test_closed_loop_opener_follows_canvas_node_order(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md"),
             ("n1", "04_Workflows/cast/alpha.md")],
            [("n2", "n3"), ("n3", "n1"), ("n1", "n2")])
    result = _run(vault)
    assert result.returncode == 0, result.stderr
    assert "cast: beta → gamma → alpha → beta" in result.stdout


def test_text_annotation_without_edges_is_ignored(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3"), ("n3", "n1")],
            extra_nodes=[{"id": "note", "type": "text",
                          "text": "A → B → C → A"}])
    result = _run(vault)
    assert result.returncode == 0, result.stderr
    assert "schema: triad (agents=3, edges=3)" in result.stdout


def test_branch_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n1", "n3")])
    result = _run(vault)
    assert result.returncode == 1
    assert "schema branches at alpha" in result.stderr


def test_disconnected_agent_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2")])
    result = _run(vault)
    assert result.returncode == 1
    assert "schema does not connect: gamma" in result.stderr


def test_duplicate_agent_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/alpha.md"),
             ("n3", "04_Workflows/cast/beta.md")],
            [("n1", "n3"), ("n3", "n1")])
    result = _run(vault)
    assert result.returncode == 1
    assert "agent 'alpha' appears twice" in result.stderr


def test_missing_persona_note_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/missing.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3"), ("n3", "n1")])
    result = _run(vault)
    assert result.returncode == 1
    assert "is missing from the vault" in result.stderr


def test_bad_max_chars_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _scenario(vault / "EXPERIMENTS/Senarios/Harbour.md", max_chars=50)
    result = _run(vault)
    assert result.returncode == 1
    assert "max_chars must be between 100 and 4000" in result.stderr


def test_empty_persona_prompt_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _agent_note(vault / "04_Workflows/cast/alpha.md", "alpha", "Alpha", "")
    result = _run(vault)
    assert result.returncode == 1
    assert "agent 'alpha' has an empty system prompt" in result.stderr


def test_topic_stops_at_the_next_h2(tmp_path):
    vault = _vault(tmp_path)
    _scenario(vault / "EXPERIMENTS/Senarios/Harbour.md", topic="Decide.")
    result = _run(vault, as_json=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["scenario"]["topic_chars"] == 7


def test_file_reference_outside_the_vault_is_refused(tmp_path):
    vault = _vault(tmp_path)
    outside = tmp_path / "outside.md"
    _agent_note(outside, "outside", "Outside", "You are Outside.")
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "../../outside.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3"), ("n3", "n1")])
    result = _run(vault)
    assert result.returncode == 1
    assert "is missing from the vault" in result.stderr


def test_unreadable_canvas_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    (vault / "EXPERIMENTS/Schemas/triad.canvas").write_text("{not json")
    result = _run(vault)
    assert result.returncode == 1
    assert "Could not read canvas" in result.stderr


def test_usage_failure_exits_2():
    result = subprocess.run([sys.executable, str(SCRIPT)],
                            capture_output=True, text=True,
                            cwd=str(PROJECT_ROOT))
    assert result.returncode == 2
    assert "usage:" in result.stderr


def test_json_failure_envelope(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n1", "n3")])
    result = _run(vault, as_json=True)
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert "schema branches at alpha" in payload["error"]


def _tree_hashes(root):
    return {path.relative_to(root).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


def test_validator_is_read_only(tmp_path):
    vault = _vault(tmp_path)
    before = _tree_hashes(vault)
    result = _run(vault)
    assert result.returncode == 0, result.stderr
    assert _tree_hashes(vault) == before
