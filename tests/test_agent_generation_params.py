"""Optional per-persona generation parameters survive the vault parser."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.vault.agents import load_agent  # noqa: E402


def _write_note(vault: Path, *, extra: str = "") -> Path:
    note = vault / "personas" / "seed_agent.md"
    note.parent.mkdir(parents=True)
    note.write_text(
        "---\n"
        "type: agent-workflow-node\n"
        "label: Seed Agent\n"
        'model: "deepseek-chat"\n'
        "temperature: 0.4\n"
        f"{extra}"
        "---\n"
        "You are the seed agent.\n",
        encoding="utf-8")
    return note


def test_optional_generation_params_are_parsed(tmp_path):
    _write_note(tmp_path, extra="seed: 42\ntop_p: 0.9\nmax_tokens: 256\n")

    agent = load_agent(tmp_path, "seed_agent")

    assert agent is not None
    assert agent.seed == 42
    assert agent.top_p == 0.9
    assert agent.max_tokens == 256


def test_quoted_generation_params_are_parsed(tmp_path):
    _write_note(tmp_path, extra='seed: "7"\ntop_p: "0.85"\nmax_tokens: "128"\n')

    agent = load_agent(tmp_path, "seed_agent")

    assert (agent.seed, agent.top_p, agent.max_tokens) == (7, 0.85, 128)


def test_invalid_generation_params_are_ignored(tmp_path):
    _write_note(tmp_path, extra="seed: nope\ntop_p: 2.5\nmax_tokens: -1\n")

    agent = load_agent(tmp_path, "seed_agent")

    assert agent.seed is None
    assert agent.top_p is None
    assert agent.max_tokens is None
