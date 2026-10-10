"""Proposal staging harness tests (offline)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

import agent.tools  # noqa: F401 — registers all tools incl. propose_feature
import agent.proposal_writer as pw
from agent.registry import registry

# The promote-proposal CLI under test is this repository's scripts/cli.py —
# the copy that actually runs here, and the one ahead of the engine's. It used
# to be reachable as a bare `import cli` only because the sibling
# yt-media-pipeline checkout was on sys.path; scripts/ is not a package, so it
# is loaded by path, the same way app.py loads src/.
_CLI_PATH = Path(__file__).resolve().parent.parent / "scripts" / "cli.py"
_spec = importlib.util.spec_from_file_location("studio_cli", _CLI_PATH)
cli = importlib.util.module_from_spec(_spec)
sys.modules["studio_cli"] = cli
_spec.loader.exec_module(cli)

PASSING_CODE = (
    "def double(x: int) -> int:\n"
    "    \"\"\"Return twice the input.\"\"\"\n"
    "    return x * 2\n"
)
PASSING_TEST = (
    "import sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, str(Path(__file__).parent))\n"
    "from implementation import double\n"
    "\n"
    "def test_double():\n"
    "    assert double(2) == 4\n"
)
FAILING_TEST = (
    "import sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, str(Path(__file__).parent))\n"
    "from implementation import double\n"
    "\n"
    "def test_double_wrong():\n"
    "    assert double(2) == 5\n"
)


@pytest.fixture
def proposals_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(pw, "PROPOSALS_ROOT", tmp_path / "proposals")
    return tmp_path / "proposals"


def test_propose_feature_registered():
    assert "propose_feature" in registry.names()
    entry = {m["name"]: m for m in registry.manifest()}["propose_feature"]
    assert set(entry["input_schema"]["properties"]) == {
        "feature_name", "description", "python_code", "test_code",
    }


def test_propose_feature_passing(proposals_tmp):
    out = registry.invoke("propose_feature", {
        "feature_name": "Double Value",
        "description": "A helper that doubles integers.",
        "python_code": PASSING_CODE,
        "test_code": PASSING_TEST,
    })
    assert "Isolated Test Status: ✅ PASSED" in out

    dirs = [d for d in proposals_tmp.iterdir() if d.is_dir()]
    assert len(dirs) == 1
    proposal = dirs[0]
    assert proposal.name.endswith("_double_value")
    assert (proposal / "implementation.py").exists()
    assert (proposal / "test_proposal.py").exists()
    doc = (proposal / "PROPOSAL.md").read_text(encoding="utf-8")
    assert "🟢 Ready for human review" in doc
    assert "1 passed" in doc


def test_propose_feature_failing(proposals_tmp):
    out = registry.invoke("propose_feature", {
        "feature_name": "Broken Feature",
        "description": "Deliberately failing test.",
        "python_code": PASSING_CODE,
        "test_code": FAILING_TEST,
    })
    assert "Isolated Test Status: ❌ FAILED" in out
    proposal = next(d for d in proposals_tmp.iterdir() if d.is_dir())
    doc = (proposal / "PROPOSAL.md").read_text(encoding="utf-8")
    assert "🔴 Needs fixes before review" in doc
    assert "1 failed" in doc


def test_propose_feature_sanitizes_name(proposals_tmp):
    registry.invoke("propose_feature", {
        "feature_name": "../evil/nasty name",
        "description": "Traversal attempt.",
        "python_code": PASSING_CODE,
        "test_code": PASSING_TEST,
    })
    proposal = next(d for d in proposals_tmp.iterdir() if d.is_dir())
    assert ".." not in proposal.name and "/" not in proposal.name
    assert proposal.resolve().is_relative_to(proposals_tmp.resolve())


def test_cli_list_and_promote(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(cli, "_proposals_root", lambda: tmp_path / "proposals")
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    monkeypatch.setattr(
        cli, "_project_path",
        lambda p: Path(p) if Path(p).is_absolute() else tmp_path / p)
    monkeypatch.setattr(cli.typer, "confirm", lambda prompt: True)

    # Stage a proposal through the tool, then list + promote via CLI.
    monkeypatch.setattr(pw, "PROPOSALS_ROOT", tmp_path / "proposals")
    out = registry.invoke("propose_feature", {
        "feature_name": "cli promotion",
        "description": "Test promote flow.",
        "python_code": PASSING_CODE,
        "test_code": PASSING_TEST,
    })
    assert "PASSED" in out
    folder = next(d.name for d in (tmp_path / "proposals").iterdir())

    target = tmp_path / "core" / "promoted_helper.py"
    cli.promote_proposal(folder, str(target))
    assert target.exists()
    assert "def double" in target.read_text(encoding="utf-8")

    # list-proposals mentions the staged folder.
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli.list_proposals()
    assert folder in buf.getvalue()


def test_cli_promote_rejects_escape(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(cli, "_proposals_root", lambda: tmp_path / "proposals")
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)
    monkeypatch.setattr(
        cli, "_project_path",
        lambda p: Path(p) if Path(p).is_absolute() else tmp_path / p)
    (tmp_path / "proposals" / "some_folder").mkdir(parents=True)
    (tmp_path / "proposals" / "some_folder" / "implementation.py").write_text(
        "x = 1", encoding="utf-8")

    import typer
    with pytest.raises(typer.Exit):
        cli.promote_proposal("some_folder", str(tmp_path / ".." / "outside.py"))
