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
    memory_sidecar_path,
    parse_log,
    read_memory_sidecar,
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


AGENT = _plan().schema.agents[0]
TURN = _plan().turns[0]
METRICS = _metrics()
FLOOR_QUERY = ("Public resource allocation, with education funding as the "
               "test case.")


def _chunk(chunk_id, score, stance, topic="Education funding"):
    return {
        "chunk_id": chunk_id,
        "topic": topic,
        "stance": stance,
        "text": f"Stored text for {chunk_id}.",
        "score": score,
        "metadata": {"speaker": stance},
    }


def _trace(reason, *, chunks=(), memory_count=48, elapsed_ms=21,
           query=FLOOR_QUERY, token_capital=None, error=None, used=False):
    """The exact trace dict `rag.trace.trace_for` embeds."""
    return {
        "via": "automatic",
        "query": query,
        "used": used,
        "reason": reason,
        "memory_count": memory_count,
        "elapsed_ms": elapsed_ms,
        "token_capital": token_capital,
        "error": error,
        "chunks": list(chunks),
    }


TRACE_RETRIEVED = _trace("retrieved", used=True, chunks=(
    _chunk("zoe-07-04", 0.41, "Accountability"),
    _chunk("vance-edu-01", 0.61, "Education Budget"),
))
TRACE_REJECTED = _trace(
    "low-relevance", chunks=(_chunk("zoe-07-04", 0.21, "Accountability"),))
TRACE_NONE = _trace("no-memory", memory_count=0)
TRACE_STARVED = _trace("low-token-capital", token_capital=120)


@pytest.fixture
def book(tmp_path):
    book, _ = Logbook.begin(
        vault=tmp_path, plan=_plan(), run_id="run1", started_at=STARTED)
    return book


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


def test_header_prints_the_scenario_topic_before_the_run(tmp_path):
    plan = _plan()
    book, chunk = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    text = book.path.read_text(encoding="utf-8")
    assert "## Scenario topic\n\n> We are the cast." in text
    assert chunk.index("## Scenario topic") < chunk.index("## Run ·")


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


def test_retrieved_callout_lists_records_and_scores(book):
    chunk = book.consideration(index=1, agent=AGENT, text="T",
                               metrics=METRICS, memory=TRACE_RETRIEVED)
    assert "> [!note] Memory · automatic · retrieved · 48 records" in chunk
    assert 'Query: "Public resource allocation' in chunk
    assert "`zoe-07-04` (0.41, Accountability)" in chunk
    assert "`vance-edu-01` (0.61, Education Budget)" in chunk


def test_rejected_callout_says_low_relevance_and_lists_rejects(book):
    chunk = book.statement(turn=TURN, text="T", metrics=METRICS,
                           attempts=1, memory=TRACE_REJECTED)
    assert "low-relevance" in chunk
    assert "`zoe-07-04` (0.21, Accountability)" in chunk
    assert "below the floor" in chunk


def test_no_memory_and_low_capital_callouts_are_truthful(book):
    none = book.consideration(index=1, agent=AGENT, text="T",
                              metrics=METRICS, memory=TRACE_NONE)
    assert "no-memory" in none
    assert "the archive holds 0 records" in none
    starved = book.statement(turn=TURN, text="T", metrics=METRICS,
                             attempts=1, memory=TRACE_STARVED)
    assert "low-token-capital" in starved
    assert "available capital: 120 tokens" in starved


def test_error_callout_carries_the_message(book):
    broken = _trace("error", chunks=(), memory_count=None,
                    error="rag retrieval failed: store unreadable")
    chunk = book.statement(turn=TURN, text="T", metrics=METRICS,
                           attempts=1, memory=broken)
    assert "error · not counted" in chunk
    assert "store unreadable" in chunk


def test_legacy_call_without_memory_omits_the_callout(book):
    chunk = book.consideration(index=1, agent=AGENT, text="T",
                               metrics=METRICS)
    assert "Memory ·" not in chunk
    assert read_memory_sidecar(book.path) == []


def test_sidecar_path_sits_beside_the_log():
    assert memory_sidecar_path(
        Path("EXPERIMENTS/Logs/log(theater-circle-run1).md")
    ) == Path("EXPERIMENTS/Logs/log(theater-circle-run1).memory.jsonl")


def test_sidecar_appends_one_line_per_call(book):
    book.consideration(index=1, agent=AGENT, text="PRIVATE",
                       metrics=METRICS, memory=TRACE_RETRIEVED)
    book.statement(turn=TURN, text="PUBLIC", metrics=METRICS,
                   attempts=1, memory=TRACE_REJECTED)
    rows = read_memory_sidecar(book.path)
    assert [row["phase"] for row in rows] == ["consideration", "statement"]
    assert [row["index"] for row in rows] == [1, 1]
    assert rows[0]["run_id"] == "run1"
    assert rows[0]["agent_id"] == "alpha"
    assert rows[0]["target"] is None
    assert rows[0]["text"] == "PRIVATE"
    assert rows[1]["target"] == "beta"
    assert rows[0]["trace"]["chunks"][0]["text"] == (
        "Stored text for zoe-07-04.")
    assert rows[2:] == []


def test_a_second_begin_with_the_same_run_id_appends(tmp_path):
    plan = _plan()
    first, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    first.consideration(index=1, agent=AGENT, text="PRIVATE",
                        metrics=METRICS, memory=TRACE_RETRIEVED)
    second, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    second.statement(turn=TURN, text="PUBLIC", metrics=METRICS,
                     attempts=1, memory=TRACE_REJECTED)

    rows = read_memory_sidecar(first.path)
    assert [row["phase"] for row in rows] == ["consideration", "statement"]
    text = first.path.read_text(encoding="utf-8")
    assert text.count("## Run ·") == 2
    assert text.count("> [!note] Memory ·") == 2


def test_corrupt_sidecar_line_is_skipped(book):
    book.consideration(index=1, agent=AGENT, text="PRIVATE",
                       metrics=METRICS, memory=TRACE_RETRIEVED)
    sidecar = memory_sidecar_path(book.path)
    with sidecar.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id": "run1", "phase": "trunc\n')
        handle.write("\n")
    book.statement(turn=TURN, text="PUBLIC", metrics=METRICS,
                   attempts=1, memory=TRACE_REJECTED)
    rows = read_memory_sidecar(book.path)
    assert [row["phase"] for row in rows] == ["consideration", "statement"]


def test_non_utf8_sidecar_bytes_keep_the_readable_rows(book):
    book.consideration(index=1, agent=AGENT, text="PRIVATE",
                       metrics=METRICS, memory=TRACE_RETRIEVED)
    sidecar = memory_sidecar_path(book.path)
    with sidecar.open("ab") as handle:
        handle.write(b"\xff\xfe not utf-8\n")
    book.statement(turn=TURN, text="PUBLIC", metrics=METRICS,
                   attempts=1, memory=TRACE_REJECTED)
    rows = read_memory_sidecar(book.path)
    assert [row["phase"] for row in rows] == ["consideration", "statement"]


def test_missing_sidecar_reads_empty(tmp_path):
    assert read_memory_sidecar(tmp_path / "log(absent).md") == []
