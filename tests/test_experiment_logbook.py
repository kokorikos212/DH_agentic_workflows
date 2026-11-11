# tests/test_experiment_logbook.py
"""The logbook writes real Markdown files and reads them back."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.logbook import (  # noqa: E402
    CallMetrics,
    Logbook,
    list_logs,
    log_filename,
    parse_log,
    resolve_log_path,
    slug,
)
from talos_src.core.experiment.types import (  # noqa: E402
    ExperimentError,
    ExperimentPlan,
    Scenario,
    SchemaAgent,
    SchemaPlan,
    TurnPlan,
)

STARTED = "2026-11-11T14:22:33Z"


def _plan():
    alpha = SchemaAgent("alpha", "Alpha",
                        "04_Workflows/cast/alpha.md", "default", 0.3,
                        "You are Alpha.")
    beta = SchemaAgent("beta", "Beta",
                       "04_Workflows/cast/beta.md", "default", None,
                       "You are Beta.")
    scenario = Scenario(
        title="Theater Deliberation",
        path="EXPERIMENTS/Senarios/Theater Deliberation.md",
        schema="EXPERIMENTS/Schemas/circle.canvas",
        cast=("alpha", "beta"),
        max_chars=600,
        topic="We are the cast.",
        sha256="s" * 64,
    )
    schema = SchemaPlan(
        name="circle",
        path="EXPERIMENTS/Schemas/circle.canvas",
        sha256="c" * 64,
        agents=(alpha, beta),
        edges=(("alpha", "beta"), ("beta", "alpha")),
    )
    turns = (
        TurnPlan(1, alpha, beta),
        TurnPlan(2, beta, alpha, closes_loop=True),
    )
    return ExperimentPlan(scenario, schema, (alpha, beta), turns, 600, True)


def _metrics(phase="consideration", index=1, agent="alpha", target=None):
    return CallMetrics(
        phase=phase, index=index, agent_id=agent, label=agent.title(),
        target=target, model="deepseek-chat", ms=1200,
        prompt_chars=300, completion_chars=120,
        prompt_tokens=80, completion_tokens=20, total_tokens=100,
        attempts=1, truncated=False,
    )


def test_log_filename_comes_from_file_stems_and_the_run_id():
    plan = _plan()
    assert log_filename(plan.scenario, plan.schema, "run1") == (
        "log(theater-deliberation-circle-run1).md")


def test_shared_title_still_gets_distinct_logs_from_file_stems():
    plan = _plan()
    other = replace(plan.scenario,
                    path="EXPERIMENTS/Senarios/Archive/Theater Two.md")
    assert other.title == plan.scenario.title == "Theater Deliberation"
    assert log_filename(other, plan.schema, "run1") == (
        "log(theater-two-circle-run1).md")
    assert log_filename(other, plan.schema, "run1") != log_filename(
        plan.scenario, plan.schema, "run1")


def test_slug_keeps_unicode_letters_and_hyphenates_the_rest():
    assert slug("Θέατρο — Act 1") == "θέατρο-act-1"


def test_each_run_writes_its_own_log_file(tmp_path):
    plan = _plan()
    first, first_chunk = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    first.end("complete", rows=[_metrics()])
    second, second_chunk = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run2", started_at=STARTED)
    second.end("complete", rows=[_metrics()])

    assert first.path != second.path
    assert first.path.name == "log(theater-deliberation-circle-run1).md"
    assert second.path.name == "log(theater-deliberation-circle-run2).md"
    # Each file gets its own frontmatter and exactly its own run.
    assert first_chunk.startswith("---\ntype: experiment-log")
    assert second_chunk.startswith("---\ntype: experiment-log")
    for path in (first.path, second.path):
        text = path.read_text(encoding="utf-8")
        assert text.count("type: experiment-log") == 1
        assert text.count("## Run ·") == 1


def test_callout_keeps_every_line_quoted(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    chunk = book.consideration(
        index=1, agent=plan.cast[0],
        text="first line\n\n> not an escape\nsecond line",
        metrics=_metrics())
    assert "> [!quote]- Private consideration" in chunk
    assert "> first line\n>\n> > not an escape\n> second line" in chunk


def test_statement_and_metrics_table_are_written(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    book.consideration(index=1, agent=plan.cast[0], text="private",
                       metrics=_metrics())
    chunk = book.statement(turn=plan.turns[0], text="public claim",
                           metrics=_metrics("statement", 1, "alpha", "beta"),
                           attempts=1)
    assert "#### Turn 01 · [[04_Workflows/cast/alpha|Alpha]] → " \
           "[[04_Workflows/cast/beta|Beta]]" in chunk
    end = book.end("complete", rows=[
        _metrics(), _metrics("statement", 1, "alpha", "beta")])
    assert "### Metrics" in end
    assert "| 1 | consideration | alpha | — |" in end
    assert "<!-- run:end run1 · complete -->" in end


def test_parse_log_recovers_runs_turns_and_status(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    book.consideration(index=1, agent=plan.cast[0], text="private",
                       metrics=_metrics())
    book.statement(turn=plan.turns[0], text="public",
                   metrics=_metrics("statement", 1, "alpha", "beta"), attempts=1)
    book.end("complete", rows=[
        _metrics(), _metrics("statement", 1, "alpha", "beta")])
    summary = parse_log(book.path)
    assert summary.path.endswith(
        "EXPERIMENTS/Logs/log(theater-deliberation-circle-run1).md")
    assert summary.title == "log(theater-deliberation-circle-run1)"
    assert summary.scenario == "Theater Deliberation"
    assert summary.runs[0].status == "complete"
    statement = summary.runs[0].turns[1]
    assert statement.agent_id == "alpha"
    assert statement.target == "beta"
    assert statement.ms == 1200


def test_parse_log_marks_a_missing_end_marker_interrupted(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(vault=tmp_path, plan=plan, run_id="run1",
                            started_at=STARTED)
    summary = parse_log(book.path)
    assert summary.runs[0].status == "interrupted"


def test_failed_end_marker_carries_the_error(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    end = book.end("failed", error="provider exploded")
    assert "> [!failure] Run failed" in end
    assert "provider exploded" in end
    assert "<!-- run:end run1 · failed -->" in end


def test_list_logs_newest_first(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1",
        started_at="2026-11-11T10:00:00Z")
    book.end("complete")
    later = replace(plan.scenario, title="Later Topic", path="EXPERIMENTS/Senarios/Later.md")
    later_schema = replace(plan.schema, name="other",
                           path="EXPERIMENTS/Schemas/other.canvas")
    book2, _ = Logbook.begin(
        vault=tmp_path, plan=replace(plan, scenario=later, schema=later_schema),
        run_id="run2", started_at="2026-11-11T12:00:00Z")
    book2.end("failed")
    rows = list_logs(tmp_path)
    assert [row.scenario for row in rows] == ["Later Topic",
                                              "Theater Deliberation"]
    assert rows[0].last_status == "failed"


def test_log_path_resolution_refuses_traversal(tmp_path):
    with pytest.raises(ExperimentError):
        resolve_log_path(tmp_path, "../secret.md")


def test_log_path_resolution_refuses_a_symlink_outside_the_logs_folder(tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("not a log", encoding="utf-8")
    logs = tmp_path / "EXPERIMENTS" / "Logs"
    logs.mkdir(parents=True)
    (logs / "log(escape).md").symlink_to(outside)
    with pytest.raises(ExperimentError, match="not found"):
        resolve_log_path(tmp_path, "log(escape).md")


def test_quoted_scenario_title_keeps_the_log_readable(tmp_path):
    plan = _plan()
    quoted = replace(plan.scenario, title='The "Harbour" Debate')
    plan = replace(plan, scenario=quoted)
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    book.end("complete")

    summary = parse_log(book.path, tmp_path)
    assert summary.scenario == 'The "Harbour" Debate'
    assert summary.runs[0].status == "complete"
    assert [row.path for row in list_logs(tmp_path)] == [summary.path]
