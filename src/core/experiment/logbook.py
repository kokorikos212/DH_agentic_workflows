"""Append-only, Obsidian-native run logs.

One log file per scenario×schema pair. The file is Markdown the vault can
read without the Studio: YAML frontmatter, an H1, one ``## Run`` section per
lap, H4 turns carrying ``[!quote]-`` / ``[!abstract]`` callouts, a per-run
metrics table, and an HTML end marker that makes a crashed run detectable.
The runner streams the exact chunks this module appends, so the telemetry
terminal and the file never disagree.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import frontmatter

from .types import (
    LOG_DIR,
    LOG_TYPE,
    STATUS_INTERRUPTED,
    ExperimentError,
    ExperimentPlan,
    Scenario,
    SchemaAgent,
    SchemaPlan,
    TurnPlan,
)

logger = logging.getLogger(__name__)

_RUN_HEADING = re.compile(r"^## Run · (.+?) · ([^\s]+)\s*$", re.MULTILINE)
_END_MARKER = re.compile(r"<!-- run:end ([^\s]+) · ([a-z]+) -->")
_METRICS_SECTION = re.compile(r"^### Metrics\s*$", re.MULTILINE)


def slug(text: str) -> str:
    """A filename-safe, case-folded form that keeps Unicode letters."""
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    cleaned = re.sub(r"[^\w]+", "-", normalized, flags=re.UNICODE).strip("-")
    if cleaned:
        return cleaned
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:8]


def log_filename(scenario: Scenario, schema: SchemaPlan, run_id: str) -> str:
    return (f"log({slug(Path(scenario.path).stem)}-"
            f"{slug(Path(schema.path).stem)}-{run_id}).md")


def log_path(vault: Path, scenario: Scenario, schema: SchemaPlan,
             run_id: str) -> Path:
    return Path(vault) / LOG_DIR / log_filename(scenario, schema, run_id)


def resolve_log_path(vault: Path, requested: str) -> Path:
    """Resolve a log filename or vault-relative path inside ``EXPERIMENTS/Logs``."""
    vault = Path(vault).resolve()
    base = (vault / LOG_DIR).resolve()
    raw = str(requested or "").strip()
    if not raw or Path(raw).is_absolute():
        raise ExperimentError(f"Log '{raw}' not found in {base}.")

    candidate = (vault / raw)
    try:
        resolved = candidate.resolve()
    except (OSError, ValueError):
        resolved = None
    if (resolved is not None and resolved.is_relative_to(base)
            and resolved.suffix.lower() == ".md" and resolved.is_file()):
        return resolved

    if "/" not in raw and "\\" not in raw:
        matches: List[Path] = []
        for path in sorted(base.glob("*.md")):
            if path.name != raw:
                continue
            try:
                resolved = path.resolve()
            except (OSError, ValueError):
                continue
            if resolved.is_relative_to(base):
                matches.append(resolved)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ExperimentError(
                f"Log '{raw}' is ambiguous: "
                + ", ".join(str(path) for path in matches))
    raise ExperimentError(f"Log '{raw}' not found in {base}.")


def memory_sidecar_path(log_path: Path) -> Path:
    """The machine-readable mirror that sits beside a run log."""
    return Path(log_path).with_suffix(".memory.jsonl")


def read_memory_sidecar(log_path: Path) -> List[Dict[str, Any]]:
    """Every readable sidecar row; a missing or corrupt file never raises.

    The file is read as bytes and each line is decoded with replacement, so
    one undecodable byte costs that line and not the rows around it.
    """
    path = memory_sidecar_path(log_path)
    rows: List[Dict[str, Any]] = []
    try:
        data = path.read_bytes()
    except OSError:
        return []
    for raw in data.splitlines():
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _records_header(count: Optional[int]) -> str:
    if count is None:
        return "not counted"
    return "1 record" if count == 1 else f"{count} records"


def _record_list(chunks: Sequence[Dict[str, Any]], *, above: bool) -> str:
    items = []
    for chunk in chunks:
        score = float(chunk.get("score") or 0.0)
        stance = str(chunk.get("stance") or "—")
        items.append(f"`{chunk.get('chunk_id')}` ({score:.2f}, {stance})")
    if not items:
        return "no records above the floor"
    floor = "above" if above else "below"
    noun = "record" if len(items) == 1 else "records"
    return (f"{len(items)} {noun} {floor} the floor: "
            + ", ".join(items))


def _memory_callout(trace: Dict[str, Any]) -> str:
    """The spec §11.3 summary: what this call's memory did, truthfully."""
    via = str(trace.get("via") or "automatic")
    reason = str(trace.get("reason") or "unknown")
    elapsed = trace.get("elapsed_ms")
    elapsed_text = "— ms" if elapsed is None else f"{int(elapsed)} ms"
    lines = [
        f"> [!note] Memory · {via} · {reason} · "
        f"{_records_header(trace.get('memory_count'))} · {elapsed_text}"
    ]
    query = " ".join(str(trace.get("query") or "").split())
    if query:
        quoted = query.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'> Query: "{quoted}"')

    chunks = list(trace.get("chunks") or [])
    if reason == "retrieved":
        lines.append("> " + _record_list(chunks, above=True))
    elif reason == "low-relevance":
        lines.append("> " + _record_list(chunks, above=False))
    elif reason == "no-relevant-memory":
        lines.append("> no records above the floor")
    elif reason == "no-memory":
        if trace.get("memory_count") == 0:
            lines.append("> the archive holds 0 records")
        else:
            lines.append("> no archive connected")
    elif reason == "low-token-capital":
        capital = trace.get("token_capital")
        if capital is None:
            lines.append("> not enough token capital to search")
        else:
            lines.append(f"> available capital: {int(capital)} tokens")
    elif reason == "disabled":
        lines.append("> memory is disabled by the studio")
    elif reason == "no-query":
        lines.append("> no query to search")
    elif trace.get("error"):
        detail = str(trace["error"]).splitlines() or [""]
        lines.extend(f"> {line}" if line else ">" for line in detail)
    return "\n".join(lines)


def memory_callout(trace: Dict[str, Any]) -> str:
    """The standard memory callout for runners that do not use ``Logbook``.

    Network diffusion writes its own log, but its memory trace must render
    exactly like every other experiment's.
    """
    return _memory_callout(trace)


def _yaml_scalar(value: str) -> str:
    """A double-quoted YAML scalar; JSON escaping is valid YAML."""
    return json.dumps(str(value), ensure_ascii=False)


def _quote(text: str) -> str:
    lines = str(text).splitlines()
    return "\n".join(f"> {line}" if line else ">" for line in lines)


def _anchor(note_path: str, label: str) -> str:
    target = note_path[:-3] if note_path.endswith(".md") else note_path
    return f"[[{target}|{label}]]"


def _token(value: Optional[int]) -> str:
    return "—" if value is None else str(value)


@dataclass(frozen=True)
class CallMetrics:
    phase: str
    index: int
    agent_id: str
    label: str
    target: Optional[str]
    model: str
    ms: int
    prompt_chars: int
    completion_chars: int
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    attempts: int
    truncated: bool


@dataclass(frozen=True)
class ParsedTurn:
    phase: str
    index: int
    agent_id: str
    label: str
    target: Optional[str]
    chars: int
    ms: int


@dataclass(frozen=True)
class ParsedRun:
    run_id: str
    started_at: str
    status: str
    turns: Tuple[ParsedTurn, ...] = ()
    error: Optional[str] = None


@dataclass(frozen=True)
class LogSummary:
    path: str
    title: str
    scenario: str
    schema: str
    run_count: int
    last_run_at: str
    last_status: str
    runs: Tuple[ParsedRun, ...] = ()


def _metrics_line(metrics: CallMetrics, attempts: int,
                  truncated: bool) -> str:
    suffix = " · truncated" if truncated else ""
    return (f"`{metrics.phase} · model={metrics.model} · {metrics.ms} ms · "
            f"{metrics.completion_chars} chars · tokens "
            f"{_token(metrics.prompt_tokens)}/"
            f"{_token(metrics.completion_tokens)} · attempt {attempts}"
            f"{suffix}`")


class Logbook:
    """One writer for one log file, shared by a single live run."""

    def __init__(self, path: Path, vault: Path, plan: ExperimentPlan,
                 run_id: str, started_at: str, start_offset: int) -> None:
        self.path = path
        self.vault = Path(vault)
        self.plan = plan
        self.run_id = run_id
        self.started_at = started_at
        self.start_offset = start_offset
        self.offset = start_offset
        self.relative_path = path.resolve().relative_to(
            self.vault.resolve()).as_posix()
        self.status = STATUS_INTERRUPTED
        self._ended = False

    @property
    def ended(self) -> bool:
        return self._ended

    @classmethod
    def begin(cls, vault: Path, plan: ExperimentPlan, run_id: str,
              started_at: str) -> Tuple["Logbook", str]:
        path = log_path(vault, plan.scenario, plan.schema, run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        existed = path.is_file()
        start_offset = path.stat().st_size if existed else 0

        book = cls(path=path, vault=vault, plan=plan, run_id=run_id,
                   started_at=started_at, start_offset=start_offset)
        header = "" if existed else book._header()
        run = book._run_heading()
        book._write(header)
        book._write(run)
        return book, header + run

    def _header(self) -> str:
        scenario = self.plan.scenario
        schema = self.plan.schema
        return (
            "---\n"
            f"type: {LOG_TYPE}\n"
            f"title: {_yaml_scalar(self.path.stem)}\n"
            f"scenario: {_yaml_scalar(f'[[{scenario.title}]]')}\n"
            f"schema: {_yaml_scalar(f'[[{schema.name}.canvas]]')}\n"
            f"created: {self.started_at[:10]}\n"
            "---\n\n"
            f"# Deliberation log · {scenario.title} × {schema.name}\n\n"
            "## Scenario topic\n\n"
            f"{_quote(scenario.topic)}\n\n"
        )

    def _run_heading(self) -> str:
        plan = self.plan
        scenario = plan.scenario
        schema = plan.schema
        cast = " → ".join(_anchor(agent.note_path, agent.label)
                          for agent in plan.cast)
        arrangement = "closed loop" if plan.closed_loop else "open chain"
        return (
            f"## Run · {self.started_at} · {self.run_id}\n\n"
            f"- **Scenario:** [[{scenario.title}]] (`{scenario.path}`)\n"
            f"- **Schema:** [[{schema.name}.canvas]] (`{schema.path}`)\n"
            f"- **Arrangement:** scenario sha256 `{scenario.sha256}`, "
            f"schema sha256 `{schema.sha256}`\n"
            f"- **Cast:** {cast}\n"
            f"- **Statements:** ≤ {plan.max_chars} chars · {arrangement}\n\n"
            "### Phase A · Private consideration\n\n"
        )

    def phase_b(self) -> str:
        chunk = "### Phase B · Public statements\n\n"
        self._write(chunk)
        return chunk

    def consideration(self, index: int, agent: SchemaAgent, text: str,
                      metrics: CallMetrics,
                      memory: Optional[Dict[str, Any]] = None) -> str:
        callout = f"{_memory_callout(memory)}\n\n" if memory is not None else ""
        chunk = (
            f"#### {index:02d} · {_anchor(agent.note_path, agent.label)}\n\n"
            "> [!quote]- Private consideration\n"
            f"{_quote(text)}\n\n"
            f"{callout}"
            f"{_metrics_line(metrics, metrics.attempts, metrics.truncated)}"
            "\n\n"
        )
        self._write(chunk)
        if memory is not None:
            self._append_memory({
                "run_id": self.run_id,
                "phase": "consideration",
                "index": index,
                "agent_id": agent.agent_id,
                "label": agent.label,
                "target": None,
                "text": text,
                "trace": memory,
            })
        return chunk

    def statement(self, turn: TurnPlan, text: str, metrics: CallMetrics,
                  attempts: int,
                  memory: Optional[Dict[str, Any]] = None) -> str:
        heading = (f"#### Turn {turn.index:02d} · "
                   f"{_anchor(turn.speaker.note_path, turn.speaker.label)}")
        if turn.target is None:
            heading += " · close"
        else:
            heading += (" → "
                        f"{_anchor(turn.target.note_path, turn.target.label)}")
        callout = f"{_memory_callout(memory)}\n\n" if memory is not None else ""
        chunk = (
            f"{heading}\n\n"
            "> [!abstract] Public statement\n"
            f"{_quote(text)}\n\n"
            f"{callout}"
            f"{_metrics_line(metrics, attempts, metrics.truncated)}\n\n"
        )
        self._write(chunk)
        if memory is not None:
            self._append_memory({
                "run_id": self.run_id,
                "phase": "statement",
                "index": turn.index,
                "agent_id": turn.speaker.agent_id,
                "label": turn.speaker.label,
                "target": turn.target.agent_id if turn.target else None,
                "text": text,
                "trace": memory,
            })
        return chunk

    def _append_memory(self, payload: Dict[str, Any]) -> None:
        """Append one sidecar line; a write failure must not fail the run."""
        path = memory_sidecar_path(self.path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False,
                                        separators=(",", ":")) + "\n")
        except OSError as exc:
            logger.warning("[experiment] sidecar write failed for %s: %s",
                           path, exc)

    def end(self, status: str, error: Optional[str] = None,
            rows: Sequence[CallMetrics] = ()) -> str:
        if self._ended:
            return ""
        self._ended = True
        self.status = status

        parts: List[str] = []
        if error:
            parts.append("> [!failure] Run failed\n"
                         f"{_quote(error)}\n\n")
        if rows:
            parts.append("### Metrics\n\n")
            parts.append(
                "| # | Phase | Agent | Target | Chars | ms | Prompt tokens | "
                "Completion tokens | Attempts |\n"
                "|---|---|---|---|---|---|---|---|---|\n")
            for row in rows:
                parts.append(
                    f"| {row.index} | {row.phase} | {row.agent_id} | "
                    f"{row.target or '—'} | {row.completion_chars} | "
                    f"{row.ms} | {_token(row.prompt_tokens)} | "
                    f"{_token(row.completion_tokens)} | {row.attempts} |\n")
            parts.append("\n")
        parts.append(f"<!-- run:end {self.run_id} · {status} -->\n\n")

        chunk = "".join(parts)
        self._write(chunk)
        self._append_index(status)
        return chunk

    def _write(self, chunk: str) -> None:
        if not chunk:
            return
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(chunk)
        self.offset += len(chunk.encode("utf-8"))

    def _append_index(self, status: str) -> None:
        index = self.path.parent / "Index.md"
        header = ("| Started | Scenario | Schema | Run | Status | Log |\n"
                  "|---|---|---|---|---|---|\n")
        if not index.exists():
            index.parent.mkdir(parents=True, exist_ok=True)
            index.write_text(header, encoding="utf-8")
        with index.open("a", encoding="utf-8") as handle:
            handle.write(
                f"| {self.started_at} | [[{self.plan.scenario.title}]] | "
                f"[[{self.plan.schema.name}.canvas]] | {self.run_id} | "
                f"{status} | [[{self.path.stem}]] |\n")


def _parse_error(block: str) -> Optional[str]:
    match = re.search(r"^> \[!failure\] Run failed\s*$", block, re.MULTILINE)
    if match is None:
        return None
    lines = block[match.end():].splitlines()
    quoted: List[str] = []
    for line in lines:
        if not line.startswith(">"):
            break
        quoted.append(line[2:] if line.startswith("> ") else "")
    error = "\n".join(quoted).strip()
    return error or None


def _parse_metrics_rows(block: str) -> Tuple[ParsedTurn, ...]:
    section = _METRICS_SECTION.search(block)
    if section is None:
        return ()
    turns: List[ParsedTurn] = []
    for line in block[section.end():].splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 9 or cells[0] in {"#", "---"}:
            continue
        try:
            turns.append(ParsedTurn(
                phase=cells[1],
                index=int(cells[0]),
                agent_id=cells[2],
                label=cells[2],
                target=None if cells[3] == "—" else cells[3],
                chars=int(cells[4]),
                ms=int(cells[5]),
            ))
        except (TypeError, ValueError):
            continue
    return tuple(turns)


def parse_log(path: Path, vault: Optional[Path] = None) -> LogSummary:
    """Read one log back into runs and metric rows."""
    path = Path(path)
    try:
        post = frontmatter.load(path)
    except Exception as exc:  # noqa: BLE001 — a broken file is reported
        raise ExperimentError(f"Log '{path}' could not be read: {exc}") from exc
    if post.metadata.get("type") != LOG_TYPE:
        raise ExperimentError(f"'{path}' is not an experiment log.")

    if vault is None:
        relative = str(path)
    else:
        relative = path.resolve().relative_to(Path(vault).resolve()).as_posix()

    scenario = str(post.metadata.get("scenario") or "").strip()
    schema = str(post.metadata.get("schema") or "").strip()
    scenario = scenario[2:-2] if scenario.startswith("[[") else scenario
    schema = schema[2:-2] if schema.startswith("[[") else schema

    runs: List[ParsedRun] = []
    matches = list(_RUN_HEADING.finditer(post.content))
    for position, match in enumerate(matches):
        start = match.end()
        stop = (matches[position + 1].start()
                if position + 1 < len(matches) else len(post.content))
        block = post.content[start:stop]
        started_at = match.group(1).strip()
        run_id = match.group(2).strip()
        status = STATUS_INTERRUPTED
        marker = _END_MARKER.search(block)
        if marker is not None and marker.group(1) == run_id:
            status = marker.group(2)
        runs.append(ParsedRun(
            run_id=run_id,
            started_at=started_at,
            status=status,
            turns=_parse_metrics_rows(block),
            error=_parse_error(block),
        ))

    last = runs[-1] if runs else None
    return LogSummary(
        path=relative,
        title=str(post.metadata.get("title") or path.stem),
        scenario=scenario,
        schema=schema,
        run_count=len(runs),
        last_run_at=last.started_at if last else str(
            post.metadata.get("created") or ""),
        last_status=last.status if last else STATUS_INTERRUPTED,
        runs=tuple(runs),
    )


def list_logs(vault: Path) -> List[LogSummary]:
    """Every experiment log, newest run first; a broken log is skipped."""
    vault = Path(vault).resolve()
    base = vault / LOG_DIR
    if not base.is_dir():
        return []
    rows: List[LogSummary] = []
    for path in base.glob("*.md"):
        if path.name == "Index.md":
            continue
        try:
            rows.append(parse_log(path, vault))
        except (ExperimentError, OSError, ValueError):
            continue
    rows.sort(key=lambda row: row.path)
    rows.sort(key=lambda row: row.last_run_at, reverse=True)
    return rows
