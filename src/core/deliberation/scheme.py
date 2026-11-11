"""Parse the Markdown deliberation scheme note into typed turns.

The scheme note carries one table whose header names the five columns the
scheduler needs. This module is pure parsing: it reads the file, finds that
table, validates the contiguous 1..N turn sequence and returns frozen
dataclasses. Turn, Persona, Dialectical Move and Target Concept must be
non-empty; Primary Ontology Link may be empty. Path containment and vault
checks belong to the run preflight, not here.

Standard library only — this module must stay importable without rdflib, the
OpenAI SDK or the vendored engines.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .types import (
    DeliberationScheme,
    MAX_SCHEME_TURNS,
    SchemeParseError,
    SchemeTurn,
)

_REQUIRED_LABELS = (
    "Turn",
    "Persona",
    "Dialectical Move",
    "Target Concept",
)
_HEADER_LABELS = _REQUIRED_LABELS + ("Primary Ontology Link",)
_HEADER_CELLS = tuple(label.casefold() for label in _HEADER_LABELS)
_COLUMN_COUNT = len(_HEADER_LABELS)
_SEPARATOR_RE = re.compile(r"^:?-{3,}:?$")


def parse_deliberation_scheme(path: Path) -> DeliberationScheme:
    """Return the parsed scheme for ``path`` or raise :class:`SchemeParseError`.

    The SHA-256 digest is taken from the file's original bytes, before the
    BOM is dropped or line endings are normalized.
    """
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SchemeParseError(f"{path}: not valid UTF-8 ({exc})") from None
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    header_position = _find_header(lines, path)
    turns = _parse_rows(lines, header_position, path)
    return DeliberationScheme(
        source_path=path,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        turns=turns,
    )


def _normalize_cell(cell: str) -> str:
    """Drop Markdown emphasis/backticks and unescape ``\\|`` inside a cell."""
    return cell.replace("*", "").replace("`", "").strip().replace("\\|", "|")


def _split_row(line: str) -> list[str]:
    """Split a table row on unescaped pipes, dropping the outer pipes."""
    cells: list[str] = []
    current: list[str] = []
    position = 0
    while position < len(line):
        char = line[position]
        if char == "\\" and position + 1 < len(line) and line[position + 1] == "|":
            current.append("\\|")
            position += 2
            continue
        if char == "|":
            cells.append("".join(current))
            current = []
        else:
            current.append(char)
        position += 1
    cells.append("".join(current))
    if cells and not cells[0].strip():
        cells = cells[1:]
    if cells and not cells[-1].strip():
        cells = cells[:-1]
    return cells


def _normalized_cells(line: str) -> list[str]:
    return [_normalize_cell(cell) for cell in _split_row(line)]


def _is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(_SEPARATOR_RE.match(cell) for cell in cells)


def _find_header(lines: list[str], path: Path) -> int:
    """Return the 0-based position of the matching header row."""
    for position, line in enumerate(lines):
        if "|" not in line:
            continue
        cells = tuple(_normalize_cell(cell) for cell in _split_row(line))
        if tuple(cell.casefold() for cell in cells) == _HEADER_CELLS:
            return position

    # No matching header: blame the first header-like table row we can find so
    # the error is line-oriented rather than file-oriented.
    for position, line in enumerate(lines):
        if "|" not in line:
            continue
        cells = _normalized_cells(line)
        if _looks_like_header_attempt(lines, position, cells):
            raise SchemeParseError(
                f"line {position + 1}: malformed scheme header; expected "
                + " | ".join(_HEADER_LABELS))
    raise SchemeParseError(f"{path}: no scheme table header found")


def _looks_like_header_attempt(
        lines: list[str], position: int, cells: list[str]) -> bool:
    if not cells:
        return False
    if cells[0].casefold().startswith("turn"):
        return True
    next_position = position + 1
    if next_position < len(lines) and "|" in lines[next_position]:
        return len(cells) >= 2 and _is_separator_row(
            _normalized_cells(lines[next_position]))
    return False


def _parse_rows(
        lines: list[str], header_position: int, path: Path) -> tuple[SchemeTurn, ...]:
    turns: list[SchemeTurn] = []
    expected = 1
    for position in range(header_position + 1, len(lines)):
        line = lines[position]
        line_no = position + 1
        # GFM rows may omit the leading pipe, so the table ends only at a
        # blank line or a line with no pipe at all. Any pipe-bearing line is
        # a row and must validate as one.
        if not line.strip() or "|" not in line:
            break
        cells = _normalized_cells(line)
        if _is_separator_row(cells):
            continue
        if len(cells) != _COLUMN_COUNT:
            raise SchemeParseError(
                f"line {line_no}: expected {_COLUMN_COUNT} columns, "
                f"found {len(cells)}")
        for label, cell in zip(_REQUIRED_LABELS, cells):
            if not cell:
                raise SchemeParseError(f"line {line_no}: empty {label} cell")
        turn_text, speaker, move, target, ontology = cells
        try:
            number = int(turn_text)
        except ValueError:
            raise SchemeParseError(
                f"line {line_no}: invalid turn number {turn_text!r}") from None
        if number != expected:
            raise SchemeParseError(
                f"line {line_no}: expected turn {expected}, found {number}")
        if expected > MAX_SCHEME_TURNS:
            raise SchemeParseError(
                f"line {line_no}: turn count exceeds maximum of "
                f"{MAX_SCHEME_TURNS}")
        turns.append(SchemeTurn(number, speaker, move, target, ontology))
        expected += 1
    if not turns:
        raise SchemeParseError(f"{path}: no scheme turns found")
    return tuple(turns)
