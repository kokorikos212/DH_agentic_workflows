"""Efficiency benchmark: real engine, real loopback provider, real files.

Every test drives ``scripts/benchmark_deliberation.py::main`` against a real
temporary Obsidian vault and, for a run, the real ``LoopbackServer``. The
report is checked against the ``timings.json`` files the engine actually
wrote; nothing here mocks the engine, the provider or the filesystem.

The dry-run test is the safety proof: a benchmark without ``--run`` must not
construct a client, must not reach the provider and must not create a run
folder or a report.
"""

import json
import re
import statistics
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from scripts.benchmark_deliberation import main  # noqa: E402
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_deliberation_engine import (  # noqa: E402
    SCHEME_DIR,
    SCHEME_REL,
    _configure_engine,
    _seed_vault,
)

EXTRA_OBSERVER_BODY = "You are an extra observer."


def _prepare(tmp_path, monkeypatch, *, turns=None):
    """Point the engine at ``tmp_path`` and seed a real research vault."""
    _configure_engine(tmp_path, monkeypatch)
    return _seed_vault(tmp_path, turns=turns)


def _argv(stub=None, *, report=None, out=None, run=False, repeat=1,
          scheme=SCHEME_REL, roster="scheme", accounting="strict",
          topic="Legitimacy?", model=None):
    argv = [
        "--user", "alice", "--project", "thesis", "--topic", topic,
        "--scheme", scheme, "--max-chars", "100", "--repeat", str(repeat),
        "--observer-roster", roster, "--token-accounting", accounting,
    ]
    if run:
        argv.append("--run")
    if report is not None:
        argv.extend(["--json", str(report)])
    if out is not None:
        argv.extend(["--out", str(out)])
    if model is not None:
        argv.extend(["--model", model])
    if stub is not None:
        argv.extend(["--base-url", stub.base_url, "--api-key", "loopback"])
    return argv


def _runs_dir(vault):
    return vault / SCHEME_DIR / "runs"


def _run_folders(vault):
    runs = _runs_dir(vault)
    if not runs.is_dir():
        return []
    return sorted(path for path in runs.iterdir() if path.is_dir())


def _timings_on_disk(vault, run_id):
    path = _runs_dir(vault) / run_id / "timings.json"
    return json.loads(path.read_text(encoding="utf-8"))


# ── the dry run ─────────────────────────────────────────────────────────────

def test_dry_run_makes_no_provider_calls_and_writes_no_run(tmp_path, monkeypatch,
                                                           capsys):
    vault = _prepare(tmp_path, monkeypatch)
    report_path = tmp_path / "report.json"

    with LoopbackServer() as stub:
        code = main(_argv(stub, report=report_path))

    assert code == 0
    assert len(stub.state.requests) == 0
    assert not report_path.exists()
    assert _run_folders(vault) == []
    out = capsys.readouterr().out
    # Eight turns, three observers: 8 * 3 = 24 provider calls in total, of
    # which 16 are passive observer calls. The plan must print the honest
    # pair, not the field's total relabeled as "observer calls".
    observer_calls = re.search(r"observer calls\s*:\s*(\d+)", out)
    provider_calls = re.search(r"provider calls\s*:\s*(\d+)", out)
    assert observer_calls is not None and observer_calls.group(1) == "16"
    assert provider_calls is not None and provider_calls.group(1) == "24"
    assert "24" in out
    assert "dry run" in out.lower()


# ── repeated runs and the aggregate ─────────────────────────────────────────

def test_plan_counts_match_a_completed_run(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)  # the seeded eight-turn, three-speaker vault
    report_path = tmp_path / "report.json"

    with LoopbackServer() as stub:
        code = main(_argv(stub, run=True, report=report_path))

    assert code == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    plan = report["plan"]
    assert plan["turns"] == 8
    assert plan["observer_calls"] == 16
    assert plan["provider_calls"] == 24

    counts = report["runs"][0]["timings"]["counts"]
    assert counts["turns"] == 8
    assert counts["observer_calls"] == 16
    assert counts["provider_calls"] == 24
    # The plan is exact for a completed run, not an upper bound.
    assert plan["observer_calls"] == counts["observer_calls"]
    assert plan["provider_calls"] == counts["provider_calls"]


def test_two_repeats_create_two_runs_and_median_is_the_real_middle(
        tmp_path, monkeypatch):
    vault = _prepare(tmp_path, monkeypatch, turns=2)
    report_path = tmp_path / "report.json"

    with LoopbackServer() as stub:
        code = main(_argv(stub, run=True, repeat=2, model="benchmark-model",
                          report=report_path))

    assert code == 0
    folders = _run_folders(vault)
    assert len(folders) == 2

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert [run["repetition"] for run in report["runs"]] == [1, 2]
    assert {run["run_id"] for run in report["runs"]} == {
        folder.name for folder in folders}
    # --model overrides every note model and is recorded as the effective one.
    assert report["config"]["model_override"] == "benchmark-model"
    assert all(run["effective_models"] == ["benchmark-model"]
               for run in report["runs"])

    durations = []
    for folder in folders:
        timings = _timings_on_disk(vault, folder.name)
        durations.append(timings["duration_ms"])
        row = next(run for run in report["runs"]
                   if run["run_id"] == folder.name)
        # The embedded block is the engine's file, not a re-derived number.
        assert row["timings"] == timings

    aggregate = report["aggregate"]
    assert aggregate["runs"] == 2
    assert aggregate["duration_ms"]["median"] == statistics.median(durations)
    assert aggregate["duration_ms"]["min"] == min(durations)
    assert aggregate["duration_ms"]["max"] == max(durations)
    # Two turns, two observers: one active + one passive call per turn.
    assert aggregate["provider_calls"]["max"] == 4
    assert report["plan"]["turns"] == 2
    assert report["plan"]["observer_calls"] == 2
    assert report["plan"]["provider_calls"] == 4
    for run in report["runs"]:
        assert run["timings"]["counts"]["observer_calls"] == 2
        assert run["timings"]["counts"]["provider_calls"] == 4


def test_vault_roster_calls_the_extra_observer_and_shows_planned_vs_actual(
        tmp_path, monkeypatch):
    vault = _prepare(tmp_path, monkeypatch, turns=2)
    report_path = tmp_path / "report.json"

    with LoopbackServer() as stub:
        code = main(_argv(stub, run=True, roster="vault",
                          report=report_path))

    assert code == 0
    extra_calls = sum(
        1 for payload in stub.state.requests
        if EXTRA_OBSERVER_BODY in json.dumps(payload))
    # ExtraAgent is an observer-only agent, so it observes every turn.
    assert extra_calls == 2

    report = json.loads(report_path.read_text(encoding="utf-8"))
    plan = report["plan"]
    assert "ExtraAgent" in plan["observers"]
    # Two turns, four observers: 2 * 4 = 8 provider calls in total, of which
    # 6 are passive observer calls (the active speaker's slot is skipped).
    assert plan["observer_calls"] == 6
    assert plan["provider_calls"] == 8

    counts = report["runs"][0]["timings"]["counts"]
    assert counts["observer_calls"] == 6
    assert counts["provider_calls"] == 8
    assert report["aggregate"]["provider_calls"]["max"] == 8
    # For a completed run the plan is the truth, not an upper bound.
    assert plan["observer_calls"] == counts["observer_calls"]
    assert plan["provider_calls"] == counts["provider_calls"]


# ── deliberate failures ─────────────────────────────────────────────────────

@pytest.mark.parametrize("case, schema_row, needle", [
    ("missing_scheme", None, "scheme file not found"),
    ("missing_persona", "Plato", "Plato"),
])
def test_negative_cases_exit_non_zero_without_a_report(
        case, schema_row, needle, tmp_path, monkeypatch, capsys):
    vault = _prepare(tmp_path, monkeypatch, turns=2)
    report_path = tmp_path / "report.json"

    if case == "missing_scheme":
        scheme = "04_Workflows/parliamentary_deliberation/missing.md"
    else:
        (vault / SCHEME_DIR / "ghost.md").write_text(
            "| Turn | Persona | Dialectical Move | Target Concept "
            "| Primary Ontology Link |\n"
            "| --- | --- | --- | --- | --- |\n"
            f"| 1 | {schema_row} | Initial Stance | Forms | ibis:Position |\n",
            encoding="utf-8")
        scheme = "04_Workflows/parliamentary_deliberation/ghost.md"

    with LoopbackServer() as stub:
        code = main(_argv(stub, run=True, scheme=scheme, report=report_path))
        assert len(stub.state.requests) == 0

    assert code != 0
    assert not report_path.exists()
    assert _run_folders(vault) == []
    err = capsys.readouterr().err
    assert needle in err
    if case == "missing_persona":
        assert "no agent-workflow-node note" in err


# ── token accounting across runs ────────────────────────────────────────────

def test_token_aggregation_follows_strict_and_partial_policies(
        tmp_path, monkeypatch):
    vault = _prepare(tmp_path, monkeypatch, turns=2)
    strict_path = tmp_path / "strict.json"

    with LoopbackServer() as stub:
        # The first observer call of the first run reports no usage.
        stub.state.omit_usage_for_observer = 0
        assert main(_argv(stub, run=True, repeat=2,
                          report=strict_path)) == 0

        strict = json.loads(strict_path.read_text(encoding="utf-8"))
        first, second = (run["timings"]["tokens"]
                         for run in strict["runs"])
        assert first["complete"] is False
        assert first["total"] is None
        assert second["complete"] is True
        assert second["total"] is not None
        aggregate = strict["aggregate"]["tokens"]
        assert aggregate["prompt"] is None
        assert aggregate["completion"] is None
        assert aggregate["total"] is None
        assert aggregate["tokens_complete"] is False

        # Make the next run's first observer call the one without usage.
        stub.state.omit_usage_for_observer = stub.state.observer_calls
        out_dir = tmp_path / "out"
        assert main(_argv(stub, run=True, repeat=2, accounting="partial",
                          out=out_dir)) == 0

    partial_path = out_dir / "deliberation-benchmark.json"
    assert partial_path.is_file()
    partial = json.loads(partial_path.read_text(encoding="utf-8"))
    tokens = [run["timings"]["tokens"] for run in partial["runs"]]
    assert tokens[0]["complete"] is False
    assert tokens[0]["total"] is not None
    assert tokens[1]["complete"] is True

    aggregate = partial["aggregate"]["tokens"]
    assert aggregate["total"] == sum(item["total"] for item in tokens)
    assert aggregate["prompt"] == sum(item["prompt"] for item in tokens)
    assert aggregate["completion"] == sum(item["completion"] for item in tokens)
    # A sum that includes an incomplete run is never labeled complete.
    assert aggregate["tokens_complete"] is False


# ── content safety ──────────────────────────────────────────────────────────

def test_report_contains_no_prompt_or_reply_text(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch, turns=2)
    report_path = tmp_path / "report.json"

    with LoopbackServer() as stub:
        assert main(_argv(stub, run=True, report=report_path)) == 0

    raw = report_path.read_text(encoding="utf-8")
    for fragment in (
        "You are Jürgen Habermas.",
        "You are Ludwig Wittgenstein.",
        "MODE: ACTIVE SPEAKER",
        "MODE: OBSERVER",
        "Public graph:",
        "Active claim",
        "Private note",
    ):
        assert fragment not in raw

    report = json.loads(raw)
    assert report["runs"][0]["timings"]["counts"]["provider_calls"] == 4
    assert report["runs"][0]["timings"]["counts"]["turns"] == 2
