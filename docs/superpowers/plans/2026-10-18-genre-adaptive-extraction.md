# Genre-Adaptive Ontology Extraction — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Detect the discourse genre before synthesis, drive extraction with a genre-specific prompt profile, and deterministically enforce that profile's structural bans after extraction so resolutions contain no false rebuttals, statements contain no synthetic opposition, and agreements never become attacks.

**Architecture:** A new `triage.py` classifies the corpus with deterministic cues. `builder.py` selects one of three prompt profiles generated from the shared namespace/ontology block (`SYSTEM_PROMPT` remains the deliberation profile). A new `constraints.py` parses the returned Turtle and rewrites or removes genre-illegal triples before invariant verification. `health_fields` takes an optional `genre` keyword so single-source graphs report procedural equality as numeric `1.0` without consulting the floor-time engine. The API exposes `POST /api/triage`, accepts `genre` on synthesis and batch/health calls, and the Studio adds an auto-detected, overridable genre chip above the Corpus Buffer.

**Tech Stack:** Python 3.10, rdflib 7.6.0, FastAPI, pytest; React 19 + TypeScript 7, Vite 8.

**Spec:** `docs/superpowers/specs/2026-10-18-genre-adaptive-extraction-design.md`

## Global Constraints

- Python is the repository venv: `./venv/bin/python` (3.10.12). Tests run offline; no live LLM, network, or media calls.
- Do **not** edit `engines/`. The vendored copies are synced from upstream (`docs/VENDORED.md`); all enforcement lives in `talos_src`.
- `SYSTEM_PROMPT` must remain the deliberation prompt, byte-for-byte compatible with the existing `TestSynthesisPrompt` contracts.
- `health_fields` signature is `health_fields(ttl: str, graph: Graph | None = None, genre: DiscourseGenre | str | None = None)`. Keep `graph` as the second positional argument.
- Single-source genres (`resolution`, `statement`) report `procedural_equality` as the float `1.0`, never `"N/A"`.
- Router failures are `{"ok": False, "error": ...}` with HTTP **200** — the convention in `src/routers/discourse.py`. Do not add `HTTPException` or 400s.
- Deterministic post-processing never invents an organization, issue, position, evidence node, or root. Every rewrite is named in the synthesis `note`.
- The frontend build environment is Node v18.20.2. `npm run lint` (TypeScript) is the required frontend check; `npm run build` needs Node ≥ 20 and is expected to fail here for that environmental reason only.
- Commit messages use the repository's conventional style. **Omit `Co-Authored-By` entirely** (user preference; the repo is public).
- Work on a dedicated branch `feat/genre-adaptive-extraction`, created from the current `dqi-batch-evaluation` HEAD.

## Review Focus

1. **A resolution whose minutes contain speaker turns** — deliberation markers must outrank an institutional header, because the document is genuinely multi-speaker. Owning task: 1.
2. **Clock times and single `Subject:` lines** — neither may be read as speaker turns. Owning task: 1.
3. **A graph with no `ibis:Issue`** — isolation binding must skip rather than fabricate a root. Owning task: 5.
4. **A resolution containing a self-referential rebuttal** — it must be dropped, not converted into a `aif:supports` self-loop. Owning task: 5.
5. **A statement with a grounded sub-claim and an ungrounded ghost position** — the sub-claim survives, the ghost and its extra speaker disappear, and the graph stays in one component. Owning task: 5.

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/core/discourse_graph/triage.py` | Deterministic genre detection and genre coercion | Create |
| `src/core/discourse_graph/constraints.py` | Post-extraction genre enforcement and isolation binding | Create |
| `src/core/discourse_graph/ontology.py` | New vocabulary constants; `schema:Organization` node typing; NIF namespace | Modify |
| `src/core/discourse_graph/builder.py` | Three prompt profiles; genre-aware `build_discourse_graph`; post-processing wiring | Modify |
| `src/core/discourse_graph/invariants.py` | Optional `genre` on `health_fields`; single-source equality relaxation | Modify |
| `src/core/discourse_graph/sparql.py` | Thread `genre` through `evaluate_presets` | Modify |
| `src/core/discourse_graph/visualizer.py` | Organization colour; `aif:supports` / `ibis:endorses` edge types and legend | Modify |
| `src/core/discourse_graph/__init__.py` | Export triage API | Modify |
| `src/routers/discourse.py` | `POST /api/triage`; `genre` on synthesis, batch and health | Modify |
| `frontend/src/api.ts` | Genre type, triage client, response fields | Modify |
| `frontend/src/App.tsx` | Canvas types, colour maps, genre chip, synthesis wiring | Modify |
| `tests/test_genre_synthesis.py` | All regression tests for this feature | Create |
| `docs/EXPLAINABILITY_GRAPH.md` | Document triage, the three profiles and post-processing | Modify |

---

### Task 1: Deterministic Triage

**Files:**
- Create: `src/core/discourse_graph/triage.py`
- Modify: `src/core/discourse_graph/__init__.py`
- Test: `tests/test_genre_synthesis.py` (new file; class `TestTriage`)

**Interfaces:**
- Produces:
  - `class DiscourseGenre(str, Enum)` with members `SINGLE_INSTITUTIONAL_RESOLUTION = "resolution"`, `MULTI_SPEAKER_DELIBERATION = "deliberation"`, `SINGLE_POSITION_STATEMENT = "statement"`.
  - `detect_discourse_genre(text: str) -> DiscourseGenre`.
  - `coerce_genre(value: DiscourseGenre | str | None) -> DiscourseGenre | None` — accepts an enum, its short value, or its member name; returns `None` for empty/unknown.
- Consumed by: every later task.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_genre_synthesis.py` with the standard import preamble used by `tests/test_discourse_graph_invariants.py`, then add:

```python
import logging
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from app import talos_src  # noqa: E402,F401


class TestTriage:
    def test_english_speaker_turns_are_deliberation(self):
        text = (
            "Moderator: Should the council fund the transit plan?\n\n"
            "Rep. Alex: Yes, the plan reduces congestion.\n\n"
            "Rep. Maria: I fully agree with Rep. Alex.\n"
        )
        assert detect_discourse_genre(text) is DiscourseGenre.MULTI_SPEAKER_DELIBERATION

    def test_greek_speaker_turns_are_deliberation(self):
        text = (
            "Πρόεδρος: Το θέμα είναι η έγκριση του προϋπολογισμού.\n\n"
            "Κ. Παπαδόπουλος: Συμφωνώ απόλυτα με την εισήγηση.\n\n"
            "Κ. Ιωάννου: Διαφωνώ με το ύψος της χρηματοδότησης.\n"
        )
        assert detect_discourse_genre(text) is DiscourseGenre.MULTI_SPEAKER_DELIBERATION

    def test_numbered_turns_are_deliberation(self):
        text = "Turn 1: We should adopt the motion.\nTurn 2: I object to clause four."
        assert detect_discourse_genre(text) is DiscourseGenre.MULTI_SPEAKER_DELIBERATION

    def test_greek_institutional_header_is_resolution(self):
        text = (
            "ΑΠΟΦΑΣΗ ΔΣ 142/2026\n\n"
            "Το Διοικητικό Συμβούλιο αποφασίζει ομόφωνα την έγκριση του προϋπολογισμού."
        )
        assert detect_discourse_genre(text) is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION

    def test_english_institutional_header_is_resolution(self):
        text = "RESOLUTION 2026-17\n\nThe Board of Directors adopts the joint statement."
        assert detect_discourse_genre(text) is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION

    def test_single_position_statement_is_statement(self):
        text = "I believe the ministry should fund the transit expansion without delay."
        assert detect_discourse_genre(text) is DiscourseGenre.SINGLE_POSITION_STATEMENT

    def test_empty_text_defaults_to_statement(self):
        assert detect_discourse_genre("   \n\t ") is DiscourseGenre.SINGLE_POSITION_STATEMENT

    def test_clock_times_are_not_speaker_labels(self):
        text = "14:30 Registration\n15:00 Opening remarks\n16:00 Vote"
        assert detect_discourse_genre(text) is DiscourseGenre.SINGLE_POSITION_STATEMENT

    def test_turn_markers_outrank_a_resolution_header(self):
        """Minutes headed like a resolution but containing real turns are a debate."""
        text = (
            "ΑΠΟΦΑΣΗ ΔΣ 142/2026\n\n"
            "Πρόεδρος: Ξεκινάμε την ψηφοφορία.\n"
            "Κ. Παπαδόπουλος: Διαφωνώ με το άρθρο 3.\n"
        )
        assert detect_discourse_genre(text) is DiscourseGenre.MULTI_SPEAKER_DELIBERATION

    def test_coerce_genre_accepts_enum_value_member_name_and_none(self):
        assert coerce_genre(None) is None
        assert coerce_genre("") is None
        assert coerce_genre(DiscourseGenre.SINGLE_POSITION_STATEMENT) is \
            DiscourseGenre.SINGLE_POSITION_STATEMENT
        assert coerce_genre("resolution") is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION
        assert coerce_genre("SINGLE_INSTITUTIONAL_RESOLUTION") is \
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION

    def test_coerce_genre_rejects_unknown_values(self):
        assert coerce_genre("monologue") is None
```

Add the imports at the top of the file (after the `app` import):

```python
from talos_src.core.discourse_graph.triage import (  # noqa: E402
    DiscourseGenre,
    coerce_genre,
    detect_discourse_genre,
)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestTriage -v`
Expected: collection error / `ModuleNotFoundError` for `triage`; every test fails.

- [ ] **Step 3: Implement `triage.py`**

Create `src/core/discourse_graph/triage.py`:

```python
"""Deterministic pre-flight discourse-genre classification.

No model call: the genre decides which extraction prompt is used and which
post-processing rules run, so it must be reproducible and free. The cues are
deliberately conservative — dialogue markers outrank institutional headers
because a resolution whose minutes quote speakers is still multi-speaker.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Optional


class DiscourseGenre(str, Enum):
    SINGLE_INSTITUTIONAL_RESOLUTION = "resolution"
    MULTI_SPEAKER_DELIBERATION = "deliberation"
    SINGLE_POSITION_STATEMENT = "statement"


_TURN_LINE_RE = re.compile(
    r"(?im)^\s*(?:turn|round|speaker|ομιλητής|στροφή|αγόρευση)\s*"
    r"\[?\d+\]?\s*[:.\-–]"
)

#: A line beginning with a letter-led label and a colon. `14:30` cannot match
#: because the first character class excludes digits, which is the point.
_SPEAKER_LINE_RE = re.compile(
    r"(?m)^\s*(?P<label>[^\W\d_][^:\n]{0,48}):[ \t]+\S",
    re.UNICODE,
)

#: Labels that announce a document section rather than a speaker.
_NON_SPEAKER_LABEL_RE = re.compile(
    r"(?i)^(?:https?|www|re|subject|θέμα|απόφαση|resolution|decision|"
    r"joint\s+statement|κοινή\s+δήλωση)\b"
)

_RESOLUTION_HEADER_RE = re.compile(
    r"(?im)^\s*(?:[#>*\-\s]*)"
    r"(?:resolution|decision(?:\s+(?:no\.?|number))?|joint\s+statement|"
    r"board\s+of\s+directors|general\s+assembly|council\s+resolution|"
    r"απόφαση|ψήφισμα|κοινή\s+δήλωση|διοικητικό\s+συμβούλιο|"
    r"γενική\s+συνέλευση|δ\.?\s?σ\.?)"
)


def coerce_genre(value: DiscourseGenre | str | None) -> Optional[DiscourseGenre]:
    """Return a genre for an enum, short value or member name; else ``None``."""
    if value is None:
        return None
    if isinstance(value, DiscourseGenre):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return DiscourseGenre(text.lower())
    except ValueError:
        return DiscourseGenre.__members__.get(text.upper())


def _speaker_labels(text: str) -> tuple[list[str], set[str]]:
    matches = _SPEAKER_LINE_RE.findall(text)
    labels = {
        " ".join(label.lower().split())
        for label in matches
        if not _NON_SPEAKER_LABEL_RE.match(label.strip())
    }
    return matches, labels


def detect_discourse_genre(text: str) -> DiscourseGenre:
    """Classify a corpus before synthesis. Never calls a model, never raises."""
    if not text or not text.strip():
        return DiscourseGenre.SINGLE_POSITION_STATEMENT

    speaker_matches, labels = _speaker_labels(text)
    if len(speaker_matches) >= 2 and len(labels) >= 2:
        return DiscourseGenre.MULTI_SPEAKER_DELIBERATION
    if len(_TURN_LINE_RE.findall(text)) >= 2:
        return DiscourseGenre.MULTI_SPEAKER_DELIBERATION
    if _RESOLUTION_HEADER_RE.search(text):
        return DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION
    return DiscourseGenre.SINGLE_POSITION_STATEMENT
```

Modify `src/core/discourse_graph/__init__.py` to export:

```python
from .triage import DiscourseGenre, coerce_genre, detect_discourse_genre
```

and add the three names to `__all__`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestTriage -v`
Expected: 11 passed.

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/triage.py src/core/discourse_graph/__init__.py tests/test_genre_synthesis.py
git commit -m "feat(triage): classify discourse genre before synthesis"
```

---

### Task 2: Ontology Vocabulary

**Files:**
- Modify: `src/core/discourse_graph/ontology.py`
- Test: `tests/test_genre_synthesis.py` (class `TestOntologyVocabulary`)

**Interfaces:**
- Produces:
  - `NIF = Namespace("http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#")`, added to `PREFIXES` and `CANONICAL_NAMESPACES`.
  - `POSITIVE_SUPPORT_PREDICATES = (AIF.supports,)`
  - `ENDORSEMENT_PREDICATES = (IBIS.endorses,)`
  - `POSITIVE_RELATIONAL_PREDICATES = (AIF.supports, IBIS.endorses, SCHEMA.isBasedOn)`
  - `ORGANIZATION_CLASS = SCHEMA.Organization`
  - `EVIDENCE_GROUNDING_PREDICATE = NIF.anchorOf`
  - `node_type()` maps `SCHEMA.Organization` to `"schema:Organization"`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_genre_synthesis.py`:

```python
from rdflib import Graph, RDF  # noqa: E402

from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    AIF,
    ENDORSEMENT_PREDICATES,
    EVIDENCE_GROUNDING_PREDICATE,
    EX,
    IBIS,
    NIF,
    ORGANIZATION_CLASS,
    POSITIVE_RELATIONAL_PREDICATES,
    POSITIVE_SUPPORT_PREDICATES,
    SCHEMA,
    abbreviate,
    node_type,
)


class TestOntologyVocabulary:
    def test_positive_relational_terms_are_first_class(self):
        assert POSITIVE_SUPPORT_PREDICATES == (AIF.supports,)
        assert ENDORSEMENT_PREDICATES == (IBIS.endorses,)
        assert POSITIVE_RELATIONAL_PREDICATES == (
            AIF.supports, IBIS.endorses, SCHEMA.isBasedOn)
        assert ORGANIZATION_CLASS == SCHEMA.Organization
        assert EVIDENCE_GROUNDING_PREDICATE == NIF.anchorOf

    def test_abbreviate_renders_the_new_vocabulary(self):
        assert abbreviate(IBIS.endorses) == "ibis:endorses"
        assert abbreviate(AIF.supports) == "aif:supports"
        assert abbreviate(SCHEMA.isBasedOn) == "schema:isBasedOn"
        assert abbreviate(NIF.anchorOf) == "nif:anchorOf"

    def test_organization_is_a_canvas_node_type(self):
        graph = Graph()
        graph.add((EX.Org_Senate, RDF.type, SCHEMA.Organization))
        assert node_type(graph, EX.Org_Senate) == "schema:Organization"

    def test_conflict_predicates_are_unchanged(self):
        from talos_src.core.discourse_graph.ontology import REBUTTAL_PREDICATES
        assert REBUTTAL_PREDICATES == (IBIS.rebuts, AIF.conflicts)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestOntologyVocabulary -v`
Expected: `ImportError` for the new names.

- [ ] **Step 3: Implement the vocabulary**

In `src/core/discourse_graph/ontology.py`:

1. Add `NIF` next to the other namespaces:

```python
NIF = Namespace("http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#")
```

2. Add `"nif": NIF` to `PREFIXES` (after `"ex": EX`).

3. Add `NIF` to `CANONICAL_NAMESPACES`.

4. After `REBUTTAL_PREDICATES`, add:

```python
#: Position → Position endorsement, the explicit-agreement edge.
ENDORSEMENT_PREDICATES = (IBIS.endorses,)

#: Position → Position or Position → Issue support.
POSITIVE_SUPPORT_PREDICATES = (AIF.supports,)

#: The positive relational vocabulary a genre profile may use.
POSITIVE_RELATIONAL_PREDICATES = (AIF.supports, IBIS.endorses, SCHEMA.isBasedOn)

#: The collective actor in an institutional resolution.
ORGANIZATION_CLASS = SCHEMA.Organization

#: Verbatim grounding for evidence nodes (NIF 2.0).
EVIDENCE_GROUNDING_PREDICATE = NIF.anchorOf
```

5. In `node_type()`, insert before the `SCHEMA.Person` check:

```python
    if SCHEMA.Organization in types:
        return "schema:Organization"
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestOntologyVocabulary -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/ontology.py tests/test_genre_synthesis.py
git commit -m "feat(ontology): add organization, support and endorsement vocabulary"
```

---

### Task 3: Canvas Vocabulary

**Files:**
- Modify: `src/core/discourse_graph/visualizer.py`
- Test: `tests/test_genre_synthesis.py` (class `TestCanvasVocabulary`)

**Interfaces:**
- Consumes: `node_type()` and the ontology constants from Task 2.
- Produces: `ttl_to_graph_json()` emits `type: "schema:Organization"` for organizations, `type: "aif:supports"` for `aif:supports` edges, and `type: "ibis:endorses"` for `ibis:endorses` edges.

- [ ] **Step 1: Write the failing tests**

Append:

```python
from talos_src.core.discourse_graph.visualizer import (  # noqa: E402
    TALOS_TYPE_COLORS,
    ttl_to_graph_json,
)


class TestCanvasVocabulary:
    def test_resolution_graph_serializes_organization_and_support(self):
        ttl = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Org a schema:Organization ; rdfs:label "University Senate" .
ex:Issue a ibis:Issue ; rdfs:label "Adopt the resolution" .
ex:P1 a ibis:Position, aif:I-node ; rdfs:label "Fund the plan" ;
    ibis:respondsTo ex:Issue ; aif:supports ex:P2 .
ex:P2 a ibis:Position, aif:I-node ; rdfs:label "Adopt the motion" ;
    ibis:respondsTo ex:Issue .
"""
        payload = ttl_to_graph_json(ttl)
        nodes = {node["id"]: node for node in payload["nodes"]}
        assert nodes[str(EX.Org)]["type"] == "schema:Organization"
        assert any(edge["type"] == "aif:supports" for edge in payload["edges"])

    def test_endorsement_edges_serialize(self):
        ttl = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:A a ibis:Position ; rdfs:label "Fund transit" .
ex:B a ibis:Position ; rdfs:label "Support the plan" ; ibis:endorses ex:A .
"""
        payload = ttl_to_graph_json(ttl)
        assert any(edge["type"] == "ibis:endorses" for edge in payload["edges"])

    def test_organization_has_a_canvas_colour(self):
        assert TALOS_TYPE_COLORS["schema:Organization"] == "#14B8A6"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestCanvasVocabulary -v`
Expected: assertion failures for the Organization type, the edge types, and the missing colour.

- [ ] **Step 3: Implement the canvas mapping**

In `src/core/discourse_graph/visualizer.py`:

1. Add to `TALOS_TYPE_COLORS`:

```python
    # Collective actors
    "schema:Organization": "#14B8A6",
    "https://schema.org/Organization": "#14B8A6",
    "http://schema.org/Organization": "#14B8A6",
    "Organization": "#14B8A6",
```

2. Add to `TALOS_EDGE_COLORS`:

```python
    "ibis:endorses": "#10B981",
    "http://purl.org/ibis#endorses": "#10B981",
    "endorses": "#10B981",
```

3. Add to `_EDGE_TYPE_MAP`:

```python
    str(AIF.supports): "aif:supports",
    str(IBIS.endorses): "ibis:endorses",
```

4. Add a legend row in the embedded legend string:

```html
<div class="legend-item"><span class="dot" style="background:#14B8A6"></span> schema:Organization</div>
```

5. Update the module docstring palette table with the new colour and the two
positive edge types.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestCanvasVocabulary -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/visualizer.py tests/test_genre_synthesis.py
git commit -m "feat(visualizer): render organizations and positive argument edges"
```

---

### Task 4: Genre Prompt Profiles

**Files:**
- Modify: `src/core/discourse_graph/builder.py`
- Test: `tests/test_genre_synthesis.py` (class `TestPromptProfiles`)

**Interfaces:**
- Consumes: `DiscourseGenre` from Task 1; the vocabulary constants from Task 2.
- Produces:
  - `SYSTEM_PROMPTS: Dict[DiscourseGenre, str]`
  - `system_prompt_for(genre: DiscourseGenre) -> str`
  - `SYSTEM_PROMPT = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]`

- [ ] **Step 1: Write the failing tests**

Append:

```python
from talos_src.core.discourse_graph.builder import (  # noqa: E402
    SYSTEM_PROMPT,
    SYSTEM_PROMPTS,
    system_prompt_for,
)


class TestPromptProfiles:
    def test_default_prompt_is_the_deliberation_profile(self):
        assert SYSTEM_PROMPT == SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert system_prompt_for(DiscourseGenre.MULTI_SPEAKER_DELIBERATION) == SYSTEM_PROMPT

    def test_resolution_profile_has_the_positive_vocabulary(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        for token in ("schema:Organization", "aif:supports", "schema:isBasedOn",
                      "ibis:respondsTo", "skos:related", "nif:anchorOf"):
            assert token in prompt, token

    def test_resolution_profile_bans_conflict_and_individuals(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        assert "FORBIDDEN PREDICATES: ibis:rebuts, aif:conflicts" in prompt
        assert "FORBIDDEN CLASSES: schema:Person, ex:SpeechAct" in prompt

    def test_statement_profile_bans_synthetic_opposition(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_POSITION_STATEMENT]
        assert "SYNTHETIC OPPOSITION" in prompt
        assert "FORBIDDEN PREDICATES: ibis:rebuts, aif:conflicts" in prompt
        assert "single schema:Person" in prompt
        assert "single ibis:Position" in prompt

    def test_deliberation_profile_has_the_explicit_agreement_rule(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert "EXPLICIT AGREEMENT" in prompt
        assert "ibis:endorses" in prompt
        assert "aif:supports" in prompt

    def test_deliberation_profile_rejects_phatic_chatter(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert "PHATIC NOISE" in prompt

    @pytest.mark.parametrize("genre", list(DiscourseGenre))
    def test_every_profile_requires_evidence_grounding(self, genre):
        prompt = SYSTEM_PROMPTS[genre]
        assert "nif:anchorOf" in prompt
        assert "Return a JSON object" in prompt
        assert "ibis:Issue" in prompt
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestPromptProfiles -v`
Expected: `ImportError` for `SYSTEM_PROMPTS` / `system_prompt_for`.

- [ ] **Step 3: Refactor the prompt into three profiles**

In `src/core/discourse_graph/builder.py`:

1. Keep `_NAMESPACE_BLOCK` and `_PREDICATE_LINES` as they are.
2. Replace the single `SYSTEM_PROMPT` string with a shared scaffold and three bodies. The deliberation body is the current prompt text plus two rules:

```python
_COMMON_HEADER = (
    "Use exactly these namespace declarations. They are load-bearing: the\n"
    "SPARQL presets, the canvas and the analytics all match on them, so any\n"
    "other spelling of the same vocabulary is a different node.\n"
    f"{_NAMESPACE_BLOCK}\n"
    "\n"
    "In particular aif: is <http://www.arg.tech/aif#>, never the\n"
    "arg.dundee.ac.uk host, and schema: is https, never http.\n"
)

_COMMON_FOOTER = (
    "\n"
    "Evidence grounding, for every profile:\n"
    "  - An ex:Evidence node is valid only when the corpus explicitly cites a\n"
    "    study, audit, metric or document. Attach the verbatim reference with\n"
    "    nif:anchorOf. If nothing is cited, emit no ex:Evidence node; a\n"
    "    standalone Position is completely valid.\n"
    "\n"
    "Invariants, all of which must hold:\n"
    "  I.   Every node is reachable from every other — one connected\n"
    "       component, no orphans.\n"
    "  II.  No phatic noise (greetings, thanks, filler) as nodes.\n"
    "  III. Rebuttals are directed: ibis:rebuts/aif:conflicts point from the\n"
    "       disagreeing position to the one it attacks, never both ways.\n"
    "  IV.  rdfs:label is 3-7 words on every node; a 3-word floor applies to\n"
    "       ibis:Issue and ibis:Position only. aif:claimText holds the\n"
    "       verbatim wording, unsummarized.\n"
    "  V.   Every IRI lives in a namespace above, with a non-empty local name\n"
    "       and no whitespace in it.\n"
    "\n"
    "Return a JSON object whose 'ttl' field holds the Turtle RDF document."
)

_DELIBERATION_BODY = (
    "Extract the multi-speaker deliberation into an IBIS/AIF/SKOS knowledge graph.\n"
    "\n"
    "Allowed classes: ibis:Issue, ibis:Position, skos:Concept, schema:Person,\n"
    "ex:Evidence, ex:SpeechAct.\n"
    "Allowed predicates: ibis:asserts, ibis:respondsTo, ibis:rebuts,\n"
    "aif:conflicts, ibis:endorses, aif:supports, schema:isBasedOn,\n"
    "schema:speaker, ex:durationSeconds, skos:related.\n"
    "\n"
    "EXPLICIT AGREEMENT: when a speaker says they agree, support, or endorse a\n"
    "position (for example \"συμφωνώ απόλυτα\" or \"I fully agree\"), link that\n"
    "speaker or speech act to the existing proposition with ibis:endorses or\n"
    "aif:supports. Never turn agreement into a competing rebuttal.\n"
    "\n"
    "PHATIC NOISE: administrative and departure chatter (\"let's vote so we\n"
    "can leave\", greetings, thanks) must not become a node.\n"
    "\n"
    "Reify the speech: every utterance is an ex:SpeechAct with a\n"
    "schema:speaker and an ex:durationSeconds. Every schema:Person gets at\n"
    "least one speech act, and every ibis:Position is asserted by exactly one\n"
    "speaker. Weigh every Position and Evidence with ex:justificationWeight.\n"
)

_RESOLUTION_BODY = (
    "Extract the institutional resolution into an IBIS/AIF/SKOS knowledge graph.\n"
    "The document is issued by one collective actor and states a consensus.\n"
    "\n"
    "Allowed classes: schema:Organization, ibis:Issue, ibis:Position, skos:Concept,\n"
    "ex:Evidence.\n"
    "Allowed predicates: aif:supports, schema:isBasedOn, ibis:respondsTo,\n"
    "skos:related, schema:about, nif:anchorOf.\n"
    "FORBIDDEN PREDICATES: ibis:rebuts, aif:conflicts\n"
    "FORBIDDEN CLASSES: schema:Person, ex:SpeechAct\n"
    "\n"
    "All internal propositions issued by the same organization MUST connect\n"
    "with aif:supports or schema:isBasedOn. There is no speaker turn-taking and\n"
    "no intra-document opposition in this genre.\n"
    "Type the issuing body as schema:Organization and attach it to the Issue\n"
    "with schema:about or ibis:respondsTo. Every Position still links to its\n"
    "Issue with ibis:respondsTo.\n"
)

_STATEMENT_BODY = (
    "Extract the single-source position statement into an IBIS/AIF/SKOS graph.\n"
    "The document has one spokesperson and one position.\n"
    "\n"
    "Allowed classes: schema:Person, ibis:Issue, ibis:Position, ibis:respondsTo,\n"
    "skos:Concept, ex:Evidence.\n"
    "Allowed predicates: ibis:asserts, ibis:respondsTo, aif:supports,\n"
    "schema:isBasedOn, skos:related, schema:about, nif:anchorOf.\n"
    "FORBIDDEN PREDICATES: ibis:rebuts, aif:conflicts\n"
    "\n"
    "SYNTHETIC OPPOSITION: do not invent a counter-claim, critic or opposing\n"
    "position to force a debate graph. Emit exactly single schema:Person and\n"
    "single ibis:Position unless the text itself contains a supporting\n"
    "sub-claim, in which case connect it with aif:supports.\n"
    "Every Position links to the Issue with ibis:respondsTo.\n"
)

SYSTEM_PROMPTS: Dict[DiscourseGenre, str] = {
    DiscourseGenre.MULTI_SPEAKER_DELIBERATION: _COMMON_HEADER + _DELIBERATION_BODY + _COMMON_FOOTER,
    DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION: _COMMON_HEADER + _RESOLUTION_BODY + _COMMON_FOOTER,
    DiscourseGenre.SINGLE_POSITION_STATEMENT: _COMMON_HEADER + _STATEMENT_BODY + _COMMON_FOOTER,
}

#: The default profile. Existing prompt-contract tests and the unparameterized
#: synthesis path keep using this exact document.
SYSTEM_PROMPT = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]


def system_prompt_for(genre: DiscourseGenre) -> str:
    """Return the prompt profile for ``genre`` (deliberation if unknown)."""
    return SYSTEM_PROMPTS.get(genre, SYSTEM_PROMPT)
```

Import `Dict` if it is not already imported, and import `DiscourseGenre`.

3. Ensure the deliberation body retains every token the existing
`TestSynthesisPrompt` asserts: `ex:SpeechAct`, `prov:Activity`,
`ex:justificationWeight`, `schema:speaker`, `ex:durationSeconds`,
`ibis:asserts`, `ibis:respondsTo`, `schema:isBasedOn`, `ex:Evidence`,
`skos:Concept`, `xsd:float`, `aif:I-node`, `0`, `1`. Add `prov:Activity` and
`aif:I-node` to the allowed-classes line if the bodies above do not already
contain them.

- [ ] **Step 4: Run the profile tests and the existing prompt tests**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestPromptProfiles tests/test_sparql_batch.py::TestSynthesisPrompt -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/builder.py tests/test_genre_synthesis.py
git commit -m "feat(builder): add genre-specific extraction prompt profiles"
```

---

### Task 5: Deterministic Genre Constraints

**Files:**
- Create: `src/core/discourse_graph/constraints.py`
- Test: `tests/test_genre_synthesis.py` (classes `TestResolutionPostProcessing`, `TestStatementPostProcessing`, `TestDeliberationPostProcessing`, `TestIsolatedBinding`)

**Interfaces:**
- Consumes: `DiscourseGenre`, `REBUTTAL_PREDICATES`, `IBIS`, `AIF`, `SCHEMA`, `EX`, `NIF`, `bind_prefixes`.
- Produces:
  - `enforce_genre_constraints(ttl: str, genre: DiscourseGenre) -> Tuple[str, List[str]]`
  - `bind_isolated_nodes(graph: Graph) -> List[str]`

- [ ] **Step 1: Write the failing tests and fixtures**

Append fixtures and tests to `tests/test_genre_synthesis.py`:

```python
from talos_src.core.discourse_graph.constraints import (  # noqa: E402
    bind_isolated_nodes,
    enforce_genre_constraints,
)
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    AIF, IBIS, SCHEMA, EX,
)
from talos_src.core.discourse_graph.invariants import verify_invariants  # noqa: E402
from rdflib import Graph  # noqa: E402


RESOLUTION_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix nif: <http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Org_Senate a schema:Organization ;
    rdfs:label "University Senate" ;
    schema:about ex:Concept_Budget .
ex:Concept_Budget a skos:Concept ;
    rdfs:label "University budget allocation" ;
    skos:related ex:Concept_Housing .
ex:Concept_Housing a skos:Concept ;
    rdfs:label "Student housing insecurity" ;
    skos:related ex:Concept_Budget .
ex:Issue_Budget a ibis:Issue ;
    rdfs:label "Adopt the joint budget resolution" ;
    schema:about ex:Concept_Budget .
ex:Prop_Labs a ibis:Position, aif:I-node ;
    rdfs:label "Modernize computing labs" ;
    ibis:respondsTo ex:Issue_Budget ;
    aif:supports ex:Prop_Motion ;
    ex:justificationWeight "0.80"^^xsd:float .
ex:Prop_Housing a ibis:Position, aif:I-node ;
    rdfs:label "Fund student housing subsidies" ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Prop_Labs ;
    schema:isBasedOn ex:Evidence_Audit ;
    ex:justificationWeight "0.92"^^xsd:float .
ex:Prop_Motion a ibis:Position, aif:I-node ;
    rdfs:label "Adopt the joint resolution" ;
    ibis:respondsTo ex:Issue_Budget ;
    ex:justificationWeight "0.95"^^xsd:float .
ex:Evidence_Audit a ex:Evidence ;
    rdfs:label "Housing insecurity audit" ;
    nif:anchorOf "40% of our student body faces acute housing insecurity." ;
    ex:justificationWeight "0.90"^^xsd:float .
ex:Person_President a schema:Person ;
    rdfs:label "University President" ;
    ibis:asserts ex:Prop_Motion .
ex:Turn_1 a ex:SpeechAct, prov:Activity ;
    schema:speaker ex:Person_President ;
    ex:durationSeconds "42"^^xsd:float .
"""

STATEMENT_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Issue_Transit a ibis:Issue ;
    rdfs:label "Mayor transit funding position" .
ex:Pos_Mayor a ibis:Position, aif:I-node ;
    rdfs:label "Fund the transit expansion" ;
    ibis:respondsTo ex:Issue_Transit ;
    ex:justificationWeight "0.88"^^xsd:float .
ex:Pos_SubClaim a ibis:Position, aif:I-node ;
    rdfs:label "Transit cuts congestion" ;
    ibis:respondsTo ex:Issue_Transit ;
    aif:supports ex:Pos_Mayor ;
    ex:justificationWeight "0.70"^^xsd:float .
ex:Pos_Ghost a ibis:Position, aif:I-node ;
    rdfs:label "Oppose the transit expansion" ;
    ibis:rebuts ex:Pos_Mayor ;
    ex:justificationWeight "0.40"^^xsd:float .
ex:Person_Mayor a schema:Person ;
    rdfs:label "Mayor" ;
    ibis:asserts ex:Pos_Mayor .
ex:Person_Critic a schema:Person ;
    rdfs:label "Anonymous critic" ;
    ibis:asserts ex:Pos_Ghost .
"""


def _graph(ttl: str) -> Graph:
    graph = Graph()
    graph.parse(data=ttl, format="turtle")
    return graph


def _types(graph: Graph, cls) -> set:
    return set(graph.subjects(RDF.type, cls))


class TestResolutionPostProcessing:
    def test_false_rebuttal_is_rewritten_to_support(self):
        ttl, notes = enforce_genre_constraints(
            RESOLUTION_TTL, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        assert list(graph.triples((None, IBIS.rebuts, None))) == []
        assert list(graph.triples((None, AIF.conflicts, None))) == []
        assert (EX.Prop_Housing, AIF.supports, EX.Prop_Labs) in graph
        assert any("rewrote" in note for note in notes)

    def test_individual_officers_and_speech_acts_are_removed(self):
        ttl, notes = enforce_genre_constraints(
            RESOLUTION_TTL, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        assert _types(graph, SCHEMA.Person) == set()
        assert _types(graph, EX.SpeechAct) == set()
        assert (EX.Org_Senate, RDF.type, SCHEMA.Organization) in graph
        assert any("schema:Person" in note for note in notes)

    def test_collective_evidence_and_grounding_survive(self):
        ttl, _ = enforce_genre_constraints(
            RESOLUTION_TTL, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        assert (EX.Prop_Housing, SCHEMA.isBasedOn, EX.Evidence_Audit) in graph
        assert (EX.Evidence_Audit, NIF.anchorOf, None) in graph

    def test_self_loop_is_dropped_not_converted(self):
        ttl_with_loop = RESOLUTION_TTL + (
            '\nex:Prop_Motion ibis:rebuts ex:Prop_Motion .\n')
        ttl, notes = enforce_genre_constraints(
            ttl_with_loop, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        assert (EX.Prop_Motion, AIF.supports, EX.Prop_Motion) not in graph
        assert any("self" in note.lower() for note in notes)

    def test_invariant_i_holds_after_rewriting(self):
        ttl, _ = enforce_genre_constraints(
            RESOLUTION_TTL, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        report = verify_invariants(ttl)
        invariant_i = next(i for i in report["invariants"] if i["id"] == "I")
        assert invariant_i["passed"] is True, invariant_i


class TestStatementPostProcessing:
    def test_ghost_position_and_extra_speaker_disappear(self):
        ttl, notes = enforce_genre_constraints(
            STATEMENT_TTL, DiscourseGenre.SINGLE_POSITION_STATEMENT)
        graph = _graph(ttl)
        assert list(graph.triples((None, IBIS.rebuts, None))) == []
        assert EX.Pos_Ghost not in set(graph.subjects())
        assert EX.Person_Mayor in _types(graph, SCHEMA.Person)
        assert EX.Person_Critic not in _types(graph, SCHEMA.Person)
        assert any("grounded" in note.lower() for note in notes)

    def test_grounded_supporting_subclaim_survives(self):
        ttl, _ = enforce_genre_constraints(
            STATEMENT_TTL, DiscourseGenre.SINGLE_POSITION_STATEMENT)
        graph = _graph(ttl)
        assert (EX.Pos_SubClaim, RDF.type, IBIS.Position) in graph
        assert (EX.Pos_SubClaim, AIF.supports, EX.Pos_Mayor) in graph

    def test_invariant_i_holds_after_pruning(self):
        ttl, _ = enforce_genre_constraints(
            STATEMENT_TTL, DiscourseGenre.SINGLE_POSITION_STATEMENT)
        report = verify_invariants(ttl)
        invariant_i = next(i for i in report["invariants"] if i["id"] == "I")
        assert invariant_i["passed"] is True, invariant_i


class TestDeliberationPostProcessing:
    def test_rebuttals_and_speakers_are_preserved(self):
        ttl, notes = enforce_genre_constraints(
            DELIBERATION_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(ttl)
        assert (EX.Pos_A, IBIS.rebuts, EX.Pos_B) in graph
        assert EX.Person_A in _types(graph, SCHEMA.Person)
        assert notes == []

    def test_endorsement_is_preserved(self):
        ttl, _ = enforce_genre_constraints(
            DELIBERATION_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(ttl)
        assert (EX.Person_C, IBIS.endorses, EX.Pos_A) in graph


class TestIsolatedBinding:
    def test_isolated_position_binds_to_root_issue(self):
        graph = Graph()
        graph.parse(data="""\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Issue a ibis:Issue ; rdfs:label "Root question" .
ex:Pos a ibis:Position ; rdfs:label "Lonely claim" .
""", format="turtle")
        notes = bind_isolated_nodes(graph)
        assert (EX.Pos, IBIS.respondsTo, EX.Issue) in graph
        assert any("bound" in note.lower() for note in notes)

    def test_no_root_issue_is_a_no_op(self):
        graph = Graph()
        graph.parse(data="""\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:A a ibis:Position ; rdfs:label "First claim" .
ex:B a ibis:Position ; rdfs:label "Second claim" .
""", format="turtle")
        before = set(graph)
        notes = bind_isolated_nodes(graph)
        assert set(graph) == before
        assert any("no root" in note.lower() for note in notes)

    def test_isolated_organization_binds_with_schema_about(self):
        graph = Graph()
        graph.parse(data="""\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Issue a ibis:Issue ; rdfs:label "Root question" .
ex:Org a schema:Organization ; rdfs:label "The Senate" .
""", format="turtle")
        bind_isolated_nodes(graph)
        assert (EX.Issue, SCHEMA.about, EX.Org) in graph
```

Add the `DELIBERATION_TTL` fixture used by `TestDeliberationPostProcessing`:

```python
DELIBERATION_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Debate a ibis:Issue ; rdfs:label "Budget debate question" .
ex:Pos_A a ibis:Position, aif:I-node ; rdfs:label "Fund the labs" ;
    ibis:respondsTo ex:Issue_Debate ; ibis:rebuts ex:Pos_B .
ex:Pos_B a ibis:Position, aif:I-node ; rdfs:label "Fund the housing" ;
    ibis:respondsTo ex:Issue_Debate ; aif:supports ex:Pos_C .
ex:Pos_C a ibis:Position, aif:I-node ; rdfs:label "Protect student welfare" ;
    ibis:respondsTo ex:Issue_Debate .
ex:Person_A a schema:Person ; rdfs:label "Rep Alex" ; ibis:asserts ex:Pos_A .
ex:Person_B a schema:Person ; rdfs:label "Rep Maria" ; ibis:asserts ex:Pos_B .
ex:Person_C a schema:Person ; rdfs:label "Rep Chen" ; ibis:asserts ex:Pos_C ;
    ibis:endorses ex:Pos_A .
"""
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestResolutionPostProcessing tests/test_genre_synthesis.py::TestStatementPostProcessing tests/test_genre_synthesis.py::TestDeliberationPostProcessing tests/test_genre_synthesis.py::TestIsolatedBinding -v`
Expected: `ModuleNotFoundError` for `constraints`.

- [ ] **Step 3: Implement `constraints.py`**

Create `src/core/discourse_graph/constraints.py` with this public contract:

```python
"""Deterministic post-extraction enforcement of genre constraints.

The prompt tells the model what a genre permits; this module makes the
promise true. It parses the returned Turtle, rewrites or removes only the
triples the genre forbids, binds isolated nodes to the root Issue, and
returns a note for every change. It never invents a node and never raises on
an unparseable document — the caller has already validated the Turtle.

Rules (see docs/superpowers/specs/2026-10-18-genre-adaptive-extraction-design.md):

* resolution — rebuttals become ``aif:supports``; self-loops are dropped;
  ``schema:Person`` and ``ex:SpeechAct`` nodes are removed.
* statement — ungrounded Positions (no ``ibis:respondsTo`` and no positive
  relational edge) are removed as synthetic counter-claims; all remaining
  rebuttals are dropped; only the speaker asserting the most surviving
  Positions is kept.
* deliberation — no structural rewriting.
* every genre — isolated URI nodes bind to the first root ``ibis:Issue``.
"""

from __future__ import annotations

from typing import List, Tuple

from rdflib import Graph, RDF, URIRef

from .ontology import (
    AIF, EX, IBIS, SCHEMA, bind_prefixes,
)
from .triage import DiscourseGenre
from .ontology import REBUTTAL_PREDICATES, POSITIVE_RELATIONAL_PREDICATES


def enforce_genre_constraints(ttl: str, genre: DiscourseGenre) -> Tuple[str, List[str]]:
    """Return ``(rewritten_ttl, notes)``. Notes are empty when nothing changed."""
    graph = Graph()
    try:
        graph.parse(data=ttl, format="turtle")
    except Exception:
        return ttl, []

    notes: List[str] = []
    if genre is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION:
        notes.extend(_resolution_rules(graph))
    elif genre is DiscourseGenre.SINGLE_POSITION_STATEMENT:
        notes.extend(_statement_rules(graph))

    notes.extend(bind_isolated_nodes(graph))
    if not notes or not list(graph):
        return ttl, notes
    bind_prefixes(graph)
    return graph.serialize(format="turtle"), notes
```

Implement the private helpers with these exact semantics:

- `_resolution_rules(graph)`:
  - Collect `(s, p, o)` for `p in REBUTTAL_PREDICATES`. For each, remove the
    triple. If `s == o`, count a drop; otherwise add `(s, AIF.supports, o)`
    and count a rewrite. Emit `"Post-processing (resolution): rewrote N
    intra-document rebuttal(s) as aif:supports."` and, when non-zero,
    `"... dropped M self-referential rebuttal(s)."`
  - Collect nodes typed `SCHEMA.Person` or `EX.SpeechAct`; for each, remove
    every triple where it is subject or object. Emit `"Post-processing
    (resolution): removed N schema:Person and M ex:SpeechAct node(s)."` when
    non-zero. Count persons and speech acts separately.
  - Do not touch `aif:supports`, `schema:isBasedOn`, `nif:anchorOf`, or
    `schema:Organization`.

- `_statement_rules(graph)`:
  - Identify Position nodes: subjects of `RDF.type` with object
    `IBIS.Position` or `AIF["I-node"]`.
  - A position is **grounded** when it has an outgoing `ibis:respondsTo`, or
    any incoming/outgoing edge whose predicate is in
    `POSITIVE_RELATIONAL_PREDICATES`.
  - Remove every ungrounded Position with all incident triples; count them.
    Emit `"Post-processing (statement): removed N ungrounded ground
    position(s)."` (for example, synthetic counter-claims).
  - Remove every remaining rebuttal/conflict triple; emit `"Post-processing
    (statement): dropped M rebuttal edge(s)."` when non-zero.
  - Among `schema:Person` nodes, count outgoing `ibis:asserts` edges to
    surviving positions. If more than one person remains, keep the maximum
    count (ties break on `str(iri)` ascending) and remove every other person
    with all incident triples. Emit `"Post-processing (statement): removed N
    extra schema:Person node(s)."`.

- `bind_isolated_nodes(graph)`:
  - Root issues: sorted `str()` of subjects typed `IBIS.Issue`. If none,
    return `["Post-processing: no root ibis:Issue; isolation binding
    skipped."]` only when there is more than one isolated component;
    otherwise return `[]`.
  - `linked` = URIs that appear in any triple whose subject and object are
    both `URIRef` and whose predicate is not `RDF.type`.
  - For every URI in the graph's URI set, sorted by `str()`, excluding the
    root issue(s) and anything in `linked`:
    - if typed `IBIS.Position` or `AIF["I-node"]`: add
      `(node, IBIS.respondsTo, root)`.
    - if typed `ibis:Issue`: skip (do not chain issues).
    - otherwise: add `(root, SCHEMA.about, node)`.
  - Return `["Post-processing: bound N isolated node(s) to the root issue."]`
    when N > 0, else `[]`.
  - Determinism matters: sort candidates by `str(iri)` before adding edges.

Use collections of triples before mutating (`list(graph)` / list
comprehensions) so rdflib iteration is not invalidated.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestResolutionPostProcessing tests/test_genre_synthesis.py::TestStatementPostProcessing tests/test_genre_synthesis.py::TestDeliberationPostProcessing tests/test_genre_synthesis.py::TestIsolatedBinding -v`
Expected: all pass. If `TestDeliberationPostProcessing` sees a non-empty
note, check that `bind_isolated_nodes` is not re-binding nodes that already
have URI edges.

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/constraints.py tests/test_genre_synthesis.py
git commit -m "feat(constraints): enforce discourse-genre rules after extraction"
```

---

### Task 6: Builder Wiring

**Files:**
- Modify: `src/core/discourse_graph/builder.py`
- Test: `tests/test_genre_synthesis.py` (class `TestBuilderWiring`)

**Interfaces:**
- Consumes: `detect_discourse_genre`, `coerce_genre`, `enforce_genre_constraints`, `system_prompt_for`.
- Produces: `build_discourse_graph(text: str, user_id: str, project_id: str, genre: DiscourseGenre | str | None = None) -> Tuple[str, str, str]`.

- [ ] **Step 1: Write the failing tests**

Append:

```python
from talos_src.core.discourse_graph import builder as builder_module  # noqa: E402
import src.pipeline  # noqa: E402


def _install_pipeline(monkeypatch, ttl: str, captured: dict | None = None):
    captured = captured if captured is not None else {}

    def fake_run_pipeline(user_prompt, system_prompt, max_iterations, user_id):
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        return ttl

    monkeypatch.setattr(src.pipeline, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(builder_module, "build_embedded_graph_html",
                        lambda ttl: "<html/>")
    return captured


class TestBuilderWiring:
    def test_explicit_resolution_genre_uses_its_prompt_and_scrubs(self, monkeypatch):
        captured = _install_pipeline(monkeypatch, RESOLUTION_TTL)
        ttl, _html, note = builder_module.build_discourse_graph(
            "ΑΠΟΦΑΣΗ ΔΣ 142/2026\nΤο Διοικητικό Συμβούλιο εγκρίνει.",
            "user", "project", DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        assert captured["system_prompt"] == SYSTEM_PROMPTS[
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        graph = _graph(ttl)
        assert list(graph.triples((None, IBIS.rebuts, None))) == []
        assert "Post-processing" in note

    def test_missing_genre_is_detected_from_the_corpus(self, monkeypatch):
        captured = _install_pipeline(monkeypatch, RESOLUTION_TTL)
        ttl, _html, _note = builder_module.build_discourse_graph(
            "RESOLUTION 2026-17\nThe Board of Directors adopts the resolution.",
            "user", "project")
        assert captured["system_prompt"] == SYSTEM_PROMPTS[
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        assert list(_graph(ttl).triples((None, IBIS.rebuts, None))) == []

    def test_deliberation_keeps_its_rebuttals(self, monkeypatch):
        captured = _install_pipeline(monkeypatch, DELIBERATION_TTL)
        ttl, _html, note = builder_module.build_discourse_graph(
            "Moderator: Should we fund the labs?\nRep Alex: Yes.\n"
            "Rep Maria: I disagree.",
            "user", "project")
        assert captured["system_prompt"] == SYSTEM_PROMPT
        assert (EX.Pos_A, IBIS.rebuts, EX.Pos_B) in _graph(ttl)
        assert "Post-processing" not in note

    def test_canonical_fallback_is_not_genre_rewritten(self, monkeypatch):
        _install_pipeline(monkeypatch, "not turtle")
        ttl, _html, note = builder_module.build_discourse_graph(
            "RESOLUTION 2026-17\nThe Board adopts the resolution.",
            "user", "project")
        assert ttl == builder_module.CANONICAL_BUDGET_TTL
        assert "rebuts" in ttl
        assert "canonical benchmark" in note.lower()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestBuilderWiring -v`
Expected: `TypeError` for the unexpected `genre` parameter / resolution prompt not selected.

- [ ] **Step 3: Wire the builder**

In `src/core/discourse_graph/builder.py`:

1. Import `DiscourseGenre`, `coerce_genre`, `detect_discourse_genre` from
   `.triage` and `enforce_genre_constraints` from `.constraints`.

2. Change the signature to:

```python
def build_discourse_graph(text: str, user_id: str,
                          project_id: str,
                          genre: DiscourseGenre | str | None = None) -> Tuple[str, str, str]:
```

3. At the top of the body, after the empty-corpus guard:

```python
    resolved_genre = coerce_genre(genre) or detect_discourse_genre(text)
    logger.info("[synthesize] genre=%s", resolved_genre.value)
```

4. Replace `system_prompt=SYSTEM_PROMPT` with
   `system_prompt=system_prompt_for(resolved_genre)`.

5. Track the fallback:

```python
    used_fallback = False
    ...
    if not ttl:
        ttl = CANONICAL_BUDGET_TTL
        used_fallback = True
        ...
    ...
            else:
                ttl = CANONICAL_BUDGET_TTL
                used_fallback = True
```

6. After TTL validation/repair and before `verify_invariants`:

```python
    if not used_fallback:
        ttl, post_notes = enforce_genre_constraints(ttl, resolved_genre)
        for post_note in post_notes:
            note = _note(note, post_note)
```

7. Keep the three-tuple return shape. Do not change `CANONICAL_BUDGET_TTL`.

- [ ] **Step 4: Run the builder tests plus the existing prompt tests**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestBuilderWiring tests/test_sparql_batch.py::TestSynthesisPrompt -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/builder.py tests/test_genre_synthesis.py
git commit -m "feat(builder): select prompts and enforce genre constraints"
```

---

### Task 7: Health Relaxation

**Files:**
- Modify: `src/core/discourse_graph/invariants.py`
- Modify: `src/core/discourse_graph/sparql.py`
- Test: `tests/test_genre_synthesis.py` (class `TestHealthRelaxation`)

**Interfaces:**
- Consumes: `DiscourseGenre`, `coerce_genre`.
- Produces:
  - `health_fields(ttl, graph=None, genre=None)`.
  - `evaluate_presets(ttl_content, genre=None)`.

- [ ] **Step 1: Write the failing tests**

Append:

```python
from talos_src.core.discourse_graph.invariants import health_fields  # noqa: E402
from talos_src.core.discourse_graph.sparql import evaluate_presets  # noqa: E402


UNEQUAL_FLOOR_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Issue a ibis:Issue ; rdfs:label "Floor time question" .
ex:Turn_A a ex:SpeechAct, prov:Activity ;
    schema:speaker ex:Speaker_A ; ex:durationSeconds "10"^^xsd:float .
ex:Turn_B a ex:SpeechAct, prov:Activity ;
    schema:speaker ex:Speaker_B ; ex:durationSeconds "90"^^xsd:float .
ex:Speaker_A a schema:Person ; rdfs:label "Speaker A" .
ex:Speaker_B a schema:Person ; rdfs:label "Speaker B" .
"""


class TestHealthRelaxation:
    def test_single_source_reports_numeric_one(self):
        for genre in (DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION,
                      DiscourseGenre.SINGLE_POSITION_STATEMENT):
            health = health_fields(UNEQUAL_FLOOR_TTL, genre=genre)
            assert health["procedural_equality"] == 1.0
            assert isinstance(health["procedural_equality"], float)

    def test_deliberation_still_computes_floor_time(self):
        health = health_fields(
            UNEQUAL_FLOOR_TTL, genre=DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        assert health["procedural_equality"] == pytest.approx(0.6)

    def test_single_source_does_not_log_the_missing_speech_act_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            health_fields(UNEQUAL_FLOOR_TTL,
                          genre=DiscourseGenre.SINGLE_POSITION_STATEMENT)
        assert "No ex:SpeechAct floor times found" not in caplog.text

    def test_batch_presets_thread_the_genre(self):
        report = evaluate_presets(
            UNEQUAL_FLOOR_TTL, genre=DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        assert report["health"]["procedural_equality"] == 1.0

    def test_unknown_genre_does_not_raise(self):
        health = health_fields(UNEQUAL_FLOOR_TTL, genre="monologue")
        assert "error" not in health
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestHealthRelaxation -v`
Expected: `TypeError` for the unexpected `genre` keyword / 0.6 from the resolution case.

- [ ] **Step 3: Implement the relaxation**

In `src/core/discourse_graph/invariants.py`:

1. Import `DiscourseGenre`, `coerce_genre` from `.triage`.
2. Change the signature to:

```python
def health_fields(ttl: str, graph: Graph | None = None,
                  genre: DiscourseGenre | str | None = None) -> Dict[str, Any]:
```

3. After computing `fields`, branch:

```python
        resolved_genre = coerce_genre(genre)
        single_source = resolved_genre in (
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION,
            DiscourseGenre.SINGLE_POSITION_STATEMENT,
        )
        if single_source:
            fields["procedural_equality"] = 1.0
        elif fields["procedural_equality"] == "—":
            fields["procedural_equality"] = _procedural_equality(
                ttl, graph, compute_procedural_equality)
        return fields
```

This skips the engine call (and its missing-speech-act warning) for
single-source genres.

In `src/core/discourse_graph/sparql.py`:

1. Change `evaluate_presets(ttl_content: str)` to
   `evaluate_presets(ttl_content: str, genre=None)`.
2. Pass `genre=genre` in both `health_fields` calls (the parse-failure branch
   and the success branch).

- [ ] **Step 4: Run the health tests**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestHealthRelaxation -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/invariants.py src/core/discourse_graph/sparql.py tests/test_genre_synthesis.py
git commit -m "fix(health): relax single-source procedural-equality diagnostics"
```

---

### Task 8: API Surface

**Files:**
- Modify: `src/routers/discourse.py`
- Test: `tests/test_genre_synthesis.py` (classes `TestTriageEndpoint`, `TestSynthesizeEndpointGenre`)

**Interfaces:**
- Consumes: `DiscourseGenre`, `coerce_genre`, `detect_discourse_genre`, the genre-aware builder and health/batch functions.
- Produces:
  - `POST /api/triage` → `{"ok": True, "genre": "resolution" | "deliberation" | "statement"}`.
  - `POST /api/synthesize_graph` accepts optional `"genre"` and returns `"genre"`.
  - `POST /api/sparql/batch` and `POST /api/health_report` accept optional `"genre"`.

- [ ] **Step 1: Write the failing tests**

Append:

```python
class TestTriageEndpoint:
    def test_resolution_text_is_classified(self):
        from fastapi.testclient import TestClient

        import app as studio
        client = TestClient(studio.app)
        response = client.post("/api/triage", json={
            "text": "ΑΠΟΦΑΣΗ ΔΣ 142/2026\nΤο Διοικητικό Συμβούλιο εγκρίνει."})
        assert response.status_code == 200
        assert response.json() == {"ok": True, "genre": "resolution"}

    def test_debate_text_is_classified(self):
        from fastapi.testclient import TestClient

        import app as studio
        client = TestClient(studio.app)
        response = client.post("/api/triage", json={
            "text": "Moderator: Question?\nRep Alex: Yes.\nRep Maria: No."})
        assert response.json()["genre"] == "deliberation"

    def test_empty_text_is_rejected_without_a_400(self):
        from fastapi.testclient import TestClient

        import app as studio
        client = TestClient(studio.app)
        response = client.post("/api/triage", json={"text": "   "})
        assert response.status_code == 200
        assert response.json()["ok"] is False
        assert response.json()["error"]


class TestSynthesizeEndpointGenre:
    def test_detected_genre_is_reported_and_scrubbed(self, monkeypatch):
        from fastapi.testclient import TestClient

        import app as studio
        _install_pipeline(monkeypatch, RESOLUTION_TTL)
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": "RESOLUTION 2026-17\nThe Board adopts the resolution.",
            "user_id": "u", "project_id": "p"})
        body = response.json()
        assert body["ok"] is True
        assert body["genre"] == "resolution"
        assert not any(edge["type"] in ("ibis:rebuts", "aif:conflicts")
                       for edge in body["edges"])
        assert "Post-processing" in body["note"]

    def test_explicit_genre_overrides_detection(self, monkeypatch):
        from fastapi.testclient import TestClient

        import app as studio
        _install_pipeline(monkeypatch, DELIBERATION_TTL)
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": "RESOLUTION 2026-17\n...",
            "user_id": "u", "project_id": "p", "genre": "deliberation"})
        body = response.json()
        assert body["genre"] == "deliberation"
        assert any(edge["type"] == "ibis:rebuts" for edge in body["edges"])

    def test_invalid_genre_fails_before_the_pipeline_runs(self, monkeypatch):
        from fastapi.testclient import TestClient

        import app as studio

        def must_not_run(**kwargs):
            raise AssertionError("pipeline must not run for an invalid genre")

        monkeypatch.setattr(src.pipeline, "run_pipeline", must_not_run)
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": "some text", "genre": "monologue"})
        assert response.status_code == 200
        assert response.json()["ok"] is False
        assert "genre" in response.json()["error"].lower()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestTriageEndpoint tests/test_genre_synthesis.py::TestSynthesizeEndpointGenre -v`
Expected: 404 for `/api/triage`; synthesis responses lack `genre` and keep rebuttals.

- [ ] **Step 3: Implement the routes**

In `src/routers/discourse.py`:

1. Import `DiscourseGenre`, `coerce_genre`, `detect_discourse_genre`.
2. Add:

```python
@router.post("/api/triage")
def api_triage(payload: Dict[str, Any] = Body(...)):
    """Classify a corpus before synthesis. Deterministic; no model call."""
    text = payload.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "A non-empty 'text' string is required."}
    return {"ok": True, "genre": detect_discourse_genre(text).value}
```

3. In `api_synthesize`:

```python
    raw_genre = payload.get("genre")
    genre = coerce_genre(raw_genre)
    if raw_genre is not None and genre is None:
        return {"ok": False,
                "error": f"Unknown genre: {raw_genre!r}. Expected one of "
                         "resolution, deliberation, statement."}
    text = payload.get("text", "")
    if genre is None:
        genre = detect_discourse_genre(text)
    ttl, html_doc, note = build_discourse_graph(
        text,
        payload.get("user_id", "researcher_alpha"),
        payload.get("project_id", "assembly_deliberation"),
        genre=genre,
    )
```

Add `"genre": genre.value` to the response and change the health call to
`health_fields(ttl, genre=genre)`.

4. In `api_sparql_batch`, call
   `evaluate_presets(ttl, genre=payload.get("genre"))`.
5. In `api_health_report`, call
   `health_fields(ttl, genre=payload.get("genre"))`.

- [ ] **Step 4: Run the endpoint tests**

Run: `./venv/bin/python -m pytest tests/test_genre_synthesis.py::TestTriageEndpoint tests/test_genre_synthesis.py::TestSynthesizeEndpointGenre -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/routers/discourse.py tests/test_genre_synthesis.py
git commit -m "feat(api): expose genre triage and genre-aware synthesis"
```

---

### Task 9: Frontend Types and Canvas Vocabulary

**Files:**
- Modify: `frontend/src/api.ts`
- Modify: `frontend/src/App.tsx`
- Verification: `cd frontend && npm run lint`

**Interfaces:**
- Produces in `api.ts`:
  - `export type DiscourseGenre = 'resolution' | 'deliberation' | 'statement';`
  - `export interface TriageResponse { ok: boolean; genre: DiscourseGenre; error?: string }`
  - `SynthesizeResponse.genre?: DiscourseGenre`
  - `api.triage(text: string)` and an optional fourth `genre` argument on
    `api.synthesize`.

- [ ] **Step 1: Update `frontend/src/api.ts`**

1. Extend the unions:

```typescript
type: 'ibis:Issue' | 'ibis:Position' | 'schema:Person' | 'schema:Organization'
    | 'prov:Activity' | 'skos:Concept';
...
type: 'ibis:rebuts' | 'ibis:respondsTo' | 'ibis:asserts' | 'schema:about'
    | 'aif:conflicts' | 'schema:isBasedOn' | 'ibis:endorses' | 'aif:supports';
```

2. Add the genre type and triage response near the top:

```typescript
export type DiscourseGenre = 'resolution' | 'deliberation' | 'statement';

export interface TriageResponse {
  ok: boolean;
  genre: DiscourseGenre;
  error?: string;
}
```

3. Add `genre?: DiscourseGenre;` to `SynthesizeResponse`.
4. Change the client method:

```typescript
  synthesize: (text: string, userId: string, projectId: string,
               genre?: DiscourseGenre) =>
    post<SynthesizeResponse>('/api/synthesize_graph', {
      text,
      user_id: userId,
      project_id: projectId,
      ...(genre ? { genre } : {}),
    }),

  triage: (text: string) =>
    post<TriageResponse>('/api/triage', { text }),
```

- [ ] **Step 2: Update `frontend/src/App.tsx` canvas vocabulary**

1. Extend the local `GraphNodeData.type` and `GraphEdgeData.type` unions to
   match `api.ts`.
2. Import `DiscourseGenre` from `./api`.
3. Add to `TYPE_COLOR_MAP` / `EDGE_COLOR_MAP`:

```typescript
  'schema:Organization': '#14B8A6',
...
  'aif:supports': '#10B981',
  'ibis:endorses': '#10B981',
```

4. In `generatePyvisHtml`, add the Organization legend row.
5. In the Studio legend (around the `#F59E0B` block at line ~3044), add
   `schema:Organization (#14B8A6)` and `aif:supports / ibis:endorses
   (#10B981)`.
6. Update the telemetry line that lists colour tokens to include the new
   Organization token.

- [ ] **Step 3: Verify TypeScript**

Run: `cd frontend && npm run lint`
Expected: exit 0. If the environment reports a Node engine error, record it
and continue; do not change `package.json`.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/api.ts frontend/src/App.tsx
git commit -m "feat(ui): type organization and positive argument vocabulary"
```

---

### Task 10: Frontend Genre Selector

**Files:**
- Modify: `frontend/src/App.tsx`
- Verification: `cd frontend && npm run lint`

**Interfaces:**
- Consumes: `api.triage`, `api.synthesize(..., genre)`, `DiscourseGenre`, `SynthesizeResponse.genre`.
- Produces: a genre chip above the Corpus Buffer; auto-detection on a
  debounced buffer change; manual override; synthesis reports the resolved
  genre.

- [ ] **Step 1: Add the label map and state**

Near the other Studio state (around `corpusBuffer` at line ~1274):

```typescript
const GENRE_LABELS: Record<DiscourseGenre, string> = {
  resolution: 'Institutional Resolution',
  deliberation: 'Multi-Speaker Deliberation',
  statement: 'Single-Position Statement',
};

const [genreSelection, setGenreSelection] = useState<DiscourseGenre | 'auto'>('auto');
const [detectedGenre, setDetectedGenre] = useState<DiscourseGenre | null>(null);
const [isTriaging, setIsTriaging] = useState(false);
const resolvedGenre = genreSelection === 'auto' ? detectedGenre : genreSelection;
```

Place `GENRE_LABELS` at module scope (outside the component) next to
`TYPE_COLOR_MAP`.

- [ ] **Step 2: Add the debounced detection effect**

After the corpus-buffer state declarations:

```typescript
useEffect(() => {
  if (!corpusBuffer.trim()) {
    setDetectedGenre(null);
    return;
  }
  const timer = window.setTimeout(async () => {
    setIsTriaging(true);
    try {
      const result = await api.triage(corpusBuffer);
      if (result.ok) setDetectedGenre(result.genre);
    } catch {
      // Detection is advisory; a failed pre-flight must not block synthesis.
    } finally {
      setIsTriaging(false);
    }
  }, 600);
  return () => window.clearTimeout(timer);
}, [corpusBuffer]);
```

- [ ] **Step 3: Send the genre and adopt the server's answer**

In `handleRunSynthesis`, change the API call to:

```typescript
      const result = await api.synthesize(
        corpus,
        currentUser,
        activeProject,
        genreSelection === 'auto' ? undefined : genreSelection,
      );
      const res = result;
      if (res.genre) setDetectedGenre(res.genre);
```

Keep the existing variable name `res` if it minimizes the diff; the two
requirements are: omit `genre` when the selection is `auto` (the backend
detects from the actual corpus, which matters for the sandbox hand-off), and
write `res.genre` back to `detectedGenre`.

- [ ] **Step 4: Add the chip above the Corpus Buffer textarea**

In the Corpus Buffer card (after the "Load from Sandbox" row and before the
textarea wrapper):

```tsx
<div className="flex flex-wrap items-center gap-2">
  <label className="text-[11px] uppercase tracking-wider font-mono text-slate-400">
    Discourse Genre
  </label>
  <select
    value={genreSelection}
    onChange={e => setGenreSelection(e.target.value as DiscourseGenre | 'auto')}
    disabled={isSynthesizing}
    className="bg-slate-950 border border-slate-800 text-xs text-slate-200 rounded-lg px-2.5 py-1.5 disabled:opacity-50"
    title="Auto-detected before synthesis; override it here if the classifier is wrong"
  >
    <option value="auto">
      {detectedGenre
        ? `Auto-detect — ${GENRE_LABELS[detectedGenre]}`
        : 'Auto-detect'}
    </option>
    <option value="resolution">{GENRE_LABELS.resolution}</option>
    <option value="deliberation">{GENRE_LABELS.deliberation}</option>
    <option value="statement">{GENRE_LABELS.statement}</option>
  </select>
  {isTriaging && (
    <span className="text-[11px] text-slate-500">Detecting…</span>
  )}
  <span className="text-[11px] text-slate-500">
    {resolvedGenre
      ? `Synthesis will use: ${GENRE_LABELS[resolvedGenre]}`
      : 'Synthesis will detect the genre from the corpus.'}
  </span>
</div>
```

- [ ] **Step 5: Verify TypeScript**

Run: `cd frontend && npm run lint`
Expected: exit 0.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/App.tsx
git commit -m "feat(ui): add an auto-detected genre selector to the corpus buffer"
```

---

### Task 11: Documentation and Full Verification

**Files:**
- Modify: `docs/EXPLAINABILITY_GRAPH.md`
- Verification: full pytest suite; frontend lint.

- [ ] **Step 1: Update the lifecycle documentation**

In `docs/EXPLAINABILITY_GRAPH.md`:

1. Change the Stage 2 signature reference to
   `build_discourse_graph(text, user_id, project_id, genre=None)`.
2. Add a "Stage 1.5 — Triage" subsection before Stage 2: deterministic
   detection, the three genres, and the priority of dialogue markers over
   institutional headers.
3. Add a "Stage 5.5 — Genre enforcement" subsection after Repair: resolution
   rewrites/drops rebuttals and removes `schema:Person`/`ex:SpeechAct`;
   statement removes ungrounded positions and extra speakers; every genre
   binds isolated nodes to the root issue.
4. In the ontology section, add `schema:Organization`, `ibis:endorses`,
   `aif:supports` and `nif:anchorOf`.
5. State that `SYSTEM_PROMPT` is the deliberation profile and that
   `health_fields` accepts `genre=`.

- [ ] **Step 2: Run the full backend suite**

Run: `./venv/bin/python -m pytest -q`
Expected: all tests pass. The suite collected 515 before this feature; the
new `tests/test_genre_synthesis.py` adds to that count. Record the final
number.

- [ ] **Step 3: Run the frontend typecheck**

Run: `cd frontend && npm run lint`
Expected: exit 0.

- [ ] **Step 4: Check for accidental engine edits**

Run: `git status --short engines/`
Expected: empty output. If anything under `engines/` changed, revert it with
`git checkout -- engines/`.

- [ ] **Step 5: Commit the documentation**

```bash
git add docs/EXPLAINABILITY_GRAPH.md
git commit -m "docs(explain): document genre-adaptive synthesis"
```

---

## Self-Review Notes

- **Spec coverage:** triage (Task 1), resolution/deliberation/statement
  profiles (Task 4), deterministic enforcement (Task 5), builder wiring
  (Task 6), health relaxation (Task 7), ontology (Task 2), frontend selector
  (Tasks 9–10), regression tests (throughout), existing-suite target
  (Task 11).
- **Evidence grounding** is prompt-only by design: post-processing cannot
  invent a verbatim citation, and deleting an ungrounded evidence node would
  silently discard model output. The note contract covers the structural
  rewrites; the prompt carries the grounding rule.
- **`_bind_isolated_nodes`** is implemented in `constraints.py`, not in the
  vendored engine and not in `invariants.py`. This is the approved
  Talos-layer decision.
- **No `"N/A"`** is ever returned for `procedural_equality`; single-source
  genres return the float `1.0`.
