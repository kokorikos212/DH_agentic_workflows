"""Scheme table parser: real Markdown notes written into temporary directories.

Every test here parses an actual file — no text mocks. The central fixture is
the supplied 8-turn parliamentary scheme, embedded verbatim so the suite never
touches the real vault.
"""

import hashlib
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.deliberation.scheme import (  # noqa: E402
    parse_deliberation_scheme,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    DeliberationScheme,
    MAX_SCHEME_TURNS,
    SchemeParseError,
    SchemeTurn,
)

# The supplied scheme note, copied from
# 04_Workflows/parliamentary_deliberation/deliberation_scheme1.md. Title-case
# header, bold turn numbers and speakers, backticked ontology terms, math
# escapes and ampersands all exactly as they appear in the note.
SUPPLIED_TABLE = r"""| **Turn** | **Persona**      | **Dialectical Move** | **Target Concept**                                      | **Primary Ontology Link**                 |
| -------- | ---------------- | -------------------- | ------------------------------------------------------- | ----------------------------------------- |
| **001**  | **Habermas**     | Initial Stance       | Communicative Action & Validity Claims                  | `ibis:Position`, `ex:justificationWeight` |
| **002**  | **Wittgenstein** | Lateral Reframe      | Language-Games & Meaning as Use                         | `ibis:reframes`, `skos:Concept`           |
| **003**  | **Newton**       | Structural Counter   | Force Vectors ($\vec{F}=m\vec{a}$) & Institutional Mass | `ibis:Position`, `schema:isBasedOn`       |
| **004**  | **Habermas**     | Rebuttal & Synthesis | Unforced Force of Reason vs. Raw Force                  | `ibis:rebuts`, `aif:conflicts`            |
| **005**  | **Wittgenstein** | Non-Linear Pivot     | Poetic Redescription & Fly-Bottle Analogy               | `ibis:reframes`, `aif:supports`           |
| **006**  | **Newton**       | Mathematical Defense | Applied Impulse ($\Delta \vec{p}$) & Frictional Mass    | `aif:conflicts`, `ex:Evidence`            |
| **007**  | **Wittgenstein** | Deconstruction       | Meaning vs. Mechanics (Billiard Ball Fallacy)           | `ibis:rebuts`, `skos:Concept`             |
| **008**  | **Habermas**     | Final Synthesis      | Communicative Power vs. Institutional Coercion          | `ibis:Position`, `ibis:respondsTo`        |
"""

SUPPLIED_TURNS = (
    SchemeTurn(
        1, "Habermas", "Initial Stance",
        "Communicative Action & Validity Claims",
        "ibis:Position, ex:justificationWeight"),
    SchemeTurn(
        2, "Wittgenstein", "Lateral Reframe",
        "Language-Games & Meaning as Use",
        "ibis:reframes, skos:Concept"),
    SchemeTurn(
        3, "Newton", "Structural Counter",
        r"Force Vectors ($\vec{F}=m\vec{a}$) & Institutional Mass",
        "ibis:Position, schema:isBasedOn"),
    SchemeTurn(
        4, "Habermas", "Rebuttal & Synthesis",
        "Unforced Force of Reason vs. Raw Force",
        "ibis:rebuts, aif:conflicts"),
    SchemeTurn(
        5, "Wittgenstein", "Non-Linear Pivot",
        "Poetic Redescription & Fly-Bottle Analogy",
        "ibis:reframes, aif:supports"),
    SchemeTurn(
        6, "Newton", "Mathematical Defense",
        r"Applied Impulse ($\Delta \vec{p}$) & Frictional Mass",
        "aif:conflicts, ex:Evidence"),
    SchemeTurn(
        7, "Wittgenstein", "Deconstruction",
        "Meaning vs. Mechanics (Billiard Ball Fallacy)",
        "ibis:rebuts, skos:Concept"),
    SchemeTurn(
        8, "Habermas", "Final Synthesis",
        "Communicative Power vs. Institutional Coercion",
        "ibis:Position, ibis:respondsTo"),
)

HEADER = (
    "| **Turn** | **Persona** | **Dialectical Move** | **Target Concept** "
    "| **Primary Ontology Link** |\n")
SEPARATOR = "| --- | --- | --- | --- | --- |\n"


def _write(tmp_path: Path, text: str, name: str = "scheme.md") -> Path:
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return path


def _build_table(rows, header: str = HEADER) -> str:
    return header + SEPARATOR + "".join(rows)


def _row(turn, persona="Habermas", move="Initial Stance",
         target="Claims", ontology="ibis:Position") -> str:
    return f"| {turn} | {persona} | {move} | {target} | {ontology} |\n"


# ── the supplied table ───────────────────────────────────────────────────────

def test_supplied_table_parses_into_eight_ordered_turns(tmp_path):
    path = _write(tmp_path, SUPPLIED_TABLE)
    scheme = parse_deliberation_scheme(path)

    assert isinstance(scheme, DeliberationScheme)
    assert [t.index for t in scheme.turns] == list(range(1, 9))
    assert [t.speaker for t in scheme.turns] == [
        "Habermas", "Wittgenstein", "Newton", "Habermas",
        "Wittgenstein", "Newton", "Wittgenstein", "Habermas",
    ]
    assert scheme.turns[0].move == "Initial Stance"
    assert scheme.turns[0].ontology_hint == "ibis:Position, ex:justificationWeight"
    assert scheme.source_sha256 == hashlib.sha256(
        scheme.source_path.read_bytes()).hexdigest()
    assert scheme.turns == SUPPLIED_TURNS
    assert isinstance(scheme.turns, tuple)
    assert scheme.source_path == path


def test_bold_and_backtick_formatting_is_stripped_from_every_cell(tmp_path):
    table = _build_table([
        "| **`1`** | **`Habermas`** | **`Initial Stance`** "
        "| **`Validity Claims`** | **`ibis:Position`** |\n",
    ])
    scheme = parse_deliberation_scheme(_write(tmp_path, table))
    assert scheme.turns == (
        SchemeTurn(1, "Habermas", "Initial Stance", "Validity Claims",
                   "ibis:Position"),
    )


def test_headers_compare_case_insensitively_but_keep_data_case(tmp_path):
    table = (
        "| turn | persona | DIALECTICAL MOVE | Target Concept "
        "| PRIMARY ONTOLOGY LINK |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 1 | Habermas | Initial Stance | Validity Claims | ibis:Position |\n"
    )
    scheme = parse_deliberation_scheme(_write(tmp_path, table))
    assert scheme.turns == (
        SchemeTurn(1, "Habermas", "Initial Stance", "Validity Claims",
                   "ibis:Position"),
    )


def test_prose_and_an_unrelated_table_before_the_scheme_are_skipped(tmp_path):
    text = (
        "# Deliberation scheme\n\n"
        "Some prose with a pipe | inside it.\n\n"
        "| Step | Action |\n"
        "| --- | --- |\n"
        "| 1 | Read the notes |\n\n"
        + SUPPLIED_TABLE
    )
    scheme = parse_deliberation_scheme(_write(tmp_path, text))
    assert scheme.turns == SUPPLIED_TURNS


# ── row splitting ────────────────────────────────────────────────────────────

def test_an_escaped_pipe_stays_inside_one_cell(tmp_path):
    table = _build_table([
        r"| 1 | Newton | Structural Counter | Force \| Mass | ibis:Position |"
        + "\n",
    ])
    scheme = parse_deliberation_scheme(_write(tmp_path, table))

    assert scheme.turns == (
        SchemeTurn(1, "Newton", "Structural Counter", "Force | Mass",
                   "ibis:Position"),
    )
    assert scheme.turns[0].target_concept == "Force | Mass"


def test_a_row_without_a_leading_pipe_is_still_parsed(tmp_path):
    table = _build_table([
        _row(1),
        "2 | Wittgenstein | Lateral Reframe | Games | ibis:reframes\n",
        _row(3, persona="Newton", move="Structural Counter"),
    ])
    scheme = parse_deliberation_scheme(_write(tmp_path, table))

    assert [turn.index for turn in scheme.turns] == [1, 2, 3]
    assert scheme.turns[1] == SchemeTurn(
        2, "Wittgenstein", "Lateral Reframe", "Games", "ibis:reframes")


def test_pipe_bearing_row_with_wrong_cell_count_raises_with_its_line(tmp_path):
    table = _build_table([
        _row(1),
        "2 | Wittgenstein | Lateral Reframe\n",
    ])
    with pytest.raises(SchemeParseError) as excinfo:
        parse_deliberation_scheme(_write(tmp_path, table))
    assert "line 4" in str(excinfo.value)
    assert "expected 5 columns" in str(excinfo.value)


def test_bom_and_crlf_files_parse_identically(tmp_path):
    plain = _write(tmp_path, SUPPLIED_TABLE, "plain.md")
    crlf = tmp_path / "crlf.md"
    crlf.write_bytes(SUPPLIED_TABLE.replace("\n", "\r\n").encode("utf-8"))
    bom = tmp_path / "bom.md"
    bom.write_bytes(b"\xef\xbb\xbf" + SUPPLIED_TABLE.encode("utf-8"))

    plain_scheme = parse_deliberation_scheme(plain)
    crlf_scheme = parse_deliberation_scheme(crlf)
    bom_scheme = parse_deliberation_scheme(bom)

    assert plain_scheme.turns == SUPPLIED_TURNS
    assert crlf_scheme.turns == plain_scheme.turns
    assert bom_scheme.turns == plain_scheme.turns
    for path, scheme in (
        (plain, plain_scheme), (crlf, crlf_scheme), (bom, bom_scheme),
    ):
        assert scheme.source_sha256 == hashlib.sha256(
            path.read_bytes()).hexdigest()


# ── failure paths ────────────────────────────────────────────────────────────

def test_malformed_header_raises_with_its_line_number(tmp_path):
    table = (
        "| **Turn** | **Persona** | **Dialectical Move** "
        "| **Target Concept** | **Ontology Link** |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 1 | Habermas | Initial Stance | Claims | ibis:Position |\n"
    )
    with pytest.raises(SchemeParseError) as excinfo:
        parse_deliberation_scheme(_write(tmp_path, table))
    assert "line 1" in str(excinfo.value)


@pytest.mark.parametrize("column, label", [
    (0, "Turn"),
    (1, "Persona"),
    (2, "Dialectical Move"),
    (3, "Target Concept"),
])
def test_missing_required_cell_raises_with_its_line_number(
        tmp_path, column, label):
    cells = ["1", "Habermas", "Initial Stance", "Claims", "ibis:Position"]
    cells[column] = ""
    table = _build_table(["| " + " | ".join(cells) + " |\n"])
    with pytest.raises(SchemeParseError) as excinfo:
        parse_deliberation_scheme(_write(tmp_path, table, f"missing-{column}.md"))
    assert "line 3" in str(excinfo.value)
    assert label in str(excinfo.value)


def test_an_empty_ontology_link_is_allowed(tmp_path):
    table = _build_table([
        "| 1 | Habermas | Initial Stance | Validity Claims |  |\n",
    ])
    scheme = parse_deliberation_scheme(_write(tmp_path, table))
    assert scheme.turns == (
        SchemeTurn(1, "Habermas", "Initial Stance", "Validity Claims", ""),
    )
    assert scheme.turns[0].ontology_hint == ""


def test_duplicate_turn_number_raises_with_its_line_number(tmp_path):
    table = _build_table([
        _row(1),
        _row(2, persona="Wittgenstein", move="Lateral Reframe"),
        _row(2, persona="Newton", move="Structural Counter"),
    ])
    with pytest.raises(SchemeParseError) as excinfo:
        parse_deliberation_scheme(_write(tmp_path, table))
    assert "line 5" in str(excinfo.value)


def test_gap_in_turn_numbers_raises_with_its_line_number(tmp_path):
    table = _build_table([_row(1), _row(3)])
    with pytest.raises(SchemeParseError) as excinfo:
        parse_deliberation_scheme(_write(tmp_path, table))
    assert "line 4" in str(excinfo.value)


def test_zero_turns_names_the_file(tmp_path):
    path = _write(tmp_path, HEADER + SEPARATOR, "empty_scheme.md")
    with pytest.raises(SchemeParseError) as excinfo:
        parse_deliberation_scheme(path)
    assert path.name in str(excinfo.value)


def test_a_missing_header_names_the_file(tmp_path):
    path = _write(tmp_path, "# Notes\n\nNo table here.\n", "no_table.md")
    with pytest.raises(SchemeParseError) as excinfo:
        parse_deliberation_scheme(path)
    assert path.name in str(excinfo.value)


def test_invalid_utf8_raises_scheme_parse_error(tmp_path):
    path = tmp_path / "garbled.md"
    path.write_bytes(b"\xff\xfe\x00not utf-8")
    with pytest.raises(SchemeParseError) as excinfo:
        parse_deliberation_scheme(path)
    assert path.name in str(excinfo.value)


def test_fifty_turns_are_accepted(tmp_path):
    table = _build_table([_row(index) for index in range(1, 51)])
    scheme = parse_deliberation_scheme(_write(tmp_path, table))
    assert len(scheme.turns) == MAX_SCHEME_TURNS == 50
    assert scheme.turns[-1].index == 50


def test_fifty_one_turns_raise_with_the_offending_line(tmp_path):
    table = _build_table([_row(index) for index in range(1, 52)])
    with pytest.raises(SchemeParseError) as excinfo:
        parse_deliberation_scheme(_write(tmp_path, table))
    # Header on line 1, separator on line 2, so turn 51 is line 53.
    assert "line 53" in str(excinfo.value)
    assert str(MAX_SCHEME_TURNS) in str(excinfo.value)


def test_a_failure_after_valid_rows_returns_no_partial_scheme(tmp_path):
    table = _build_table([
        _row(1),
        _row(2, persona="Wittgenstein", move="Lateral Reframe"),
        _row(2, persona="Newton", move="Structural Counter"),
    ])
    with pytest.raises(SchemeParseError):
        parse_deliberation_scheme(_write(tmp_path, table, "broken.md"))

    good = parse_deliberation_scheme(_write(tmp_path, SUPPLIED_TABLE, "good.md"))
    assert good.turns == SUPPLIED_TURNS
