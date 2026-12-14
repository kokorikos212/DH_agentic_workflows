"""Discourse-quality components, canary survival and the Q(M) score.

Two things live here:

* the four-component Discourse Quality Index used at ``t+1``:
  inclusivity, justification, respect and constructive politics;
* the non-separable quality function
  ``Q(M) = f(G, V_style, B_cog, Π_proc)`` over topology, style, cognitive
  budget and procedural quality.

The four components are operationalised from the run's turn records and
personal logs.  They are deliberately transparent: each component is a ratio
of observable counts, not a model judgement.  The composite in
``src/core/discourse_graph/sparql.py`` remains the RDF-native DQI; this module
adds the richer four-way decomposition the experiment lifecycle needs.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "DqiComponents",
    "QualityScore",
    "canary_survival_rate",
    "compute_dqi_components",
    "deliberative_quality_score",
    "style_diversity_from_vectors",
]

_ATTACK_RELATIONS = frozenset({
    "ibis:rebuts", "aif:conflicts", "ibis:attacks", "aif:attacks"})
_SUPPORT_RELATIONS = frozenset({
    "aif:supports", "ibis:endorses", "ibis:reframes", "schema:isBasedOn",
    "ibis:respondsTo", "aif:respondsTo"})
_PERSONAL_ATTACK = re.compile(
    r"\b(liar|lying|corrupt|idiot|stupid|traitor|clown|thief|"
    r"ψεύτ|ψευδ|διεφθαρ|ηλίθι|προδότ|γελωτοποι|κλέφτ)\w*",
    re.IGNORECASE)


@dataclass(frozen=True)
class DqiComponents:
    """The four DQI submetrics plus a transparent composite."""

    inclusivity: float
    justification: float
    respect: float
    constructive_politics: float
    composite: float
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QualityScore:
    """Q(M) and the four normalised inputs that produced it."""

    structure: float
    style: float
    cognitive: float
    procedural: float
    structure_procedural_interaction: float
    cognitive_procedural_interaction: float
    score: float
    weights: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _speaker(turn: Mapping[str, Any]) -> str:
    for key in ("speaker", "agent_id", "recipient"):
        value = turn.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _text(turn: Mapping[str, Any]) -> str:
    for key in ("text", "reply", "claim", "utterance_text", "public_claim"):
        value = turn.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _evidence(turn: Mapping[str, Any]) -> Sequence[Any]:
    value = turn.get("evidence_ids")
    if isinstance(value, (list, tuple)):
        return value
    assertion = turn.get("assertion")
    if isinstance(assertion, Mapping):
        value = assertion.get("evidence_ids")
        if isinstance(value, (list, tuple)):
            return value
    return ()


def _relation(turn: Mapping[str, Any]) -> str:
    value = turn.get("relation")
    if isinstance(value, str) and value.strip():
        return value.strip()
    assertion = turn.get("assertion")
    if isinstance(assertion, Mapping):
        value = assertion.get("relation")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _entries_as_turns(entries: Iterable[Any]) -> List[Dict[str, Any]]:
    turns: List[Dict[str, Any]] = []
    for entry in entries:
        if isinstance(entry, Mapping):
            turns.append(dict(entry))
            continue
        turns.append({
            "turn_index": getattr(entry, "turn", None),
            "speaker": getattr(entry, "speaker_label", ""),
            "text": getattr(entry, "public_claim", "") or
                    getattr(entry, "note", ""),
            "relation": getattr(entry, "relation", ""),
            "stance": getattr(entry, "stance", ""),
            "aspect": getattr(entry, "aspect", None),
        })
    return turns


def compute_dqi_components(
    *,
    turns: Sequence[Mapping[str, Any]],
    participants: Sequence[str],
    personal_entries: Sequence[Any] = (),
) -> DqiComponents:
    """Compute the four DQI submetrics from observable turn counts.

    * **Inclusivity** — distinct speakers with at least one turn / roster.
    * **Justification** — mean verified evidence items per turn, normalised so
      two items per turn is full credit.
    * **Respect** — 1 − personal-attack-turn rate.
    * **Constructive politics** — share of turns that support, reframe or
      respond to another position (rather than a bare attack).
    """
    rows = [dict(turn) for turn in turns if isinstance(turn, Mapping)]
    # Personal logs observe the same turns from another seat. Merge them into
    # the matching turn row instead of counting every turn twice; only an
    # entry with no matching turn becomes its own row.
    row_by_turn = {
        int(row.get("turn_index") or row.get("turn") or 0): row
        for row in rows
        if int(row.get("turn_index") or row.get("turn") or 0)}
    for entry in _entries_as_turns(personal_entries):
        index = int(entry.get("turn_index") or entry.get("turn") or 0)
        row = row_by_turn.get(index)
        if row is None:
            rows.append(entry)
            if index:
                row_by_turn[index] = entry
            continue
        for key in ("speaker", "text", "relation", "stance", "aspect"):
            if not row.get(key) and entry.get(key):
                row[key] = entry[key]
        if not _evidence(row) and entry.get("evidence_ids"):
            row["evidence_ids"] = list(entry["evidence_ids"])
    total = len(rows)
    roster = [str(agent) for agent in participants if str(agent).strip()]
    speakers = {_speaker(row) for row in rows if _speaker(row)}
    inclusivity = (
        round(min(1.0, len(speakers) / len(roster)), 6) if roster else 0.0)

    evidence_total = sum(len(_evidence(row)) for row in rows)
    justification = (
        round(min(1.0, (evidence_total / max(total, 1)) / 2.0), 6)
        if total else 0.0)

    attack_turns = sum(
        1 for row in rows if _PERSONAL_ATTACK.search(_text(row)))
    respect = round(1.0 - (attack_turns / total), 6) if total else 0.0

    constructive = 0
    for row in rows:
        relation = _relation(row)
        if relation in _SUPPORT_RELATIONS:
            constructive += 1
        elif relation in _ATTACK_RELATIONS:
            # An attack with verified evidence is still a contribution to the
            # exchange; a bare attack is not.
            constructive += 1 if _evidence(row) else 0
        elif _evidence(row):
            constructive += 1
    constructive_politics = (
        round(constructive / total, 6) if total else 0.0)

    component_values = (inclusivity, justification, respect,
                        constructive_politics)
    composite = round(sum(component_values) / 4.0, 6)
    return DqiComponents(
        inclusivity=inclusivity,
        justification=justification,
        respect=respect,
        constructive_politics=constructive_politics,
        composite=composite,
        details={
            "turns": total,
            "participants": len(roster),
            "speakers": sorted(speakers),
            "evidence_items": evidence_total,
            "personal_attack_turns": attack_turns,
            "constructive_turns": constructive,
        },
    )


def canary_survival_rate(
    messages: Sequence[Mapping[str, Any]],
    canary_phrase: str,
) -> Optional[float]:
    """The share of delivered passages that still carry the canary phrase.

    Returns ``None`` when there is no phrase or no delivered passage, so a
    graph-preview run is not reported as a zero-survival failure.
    """
    phrase = str(canary_phrase or "").strip()
    texts = [str(message.get("text") or "")
             for message in messages
             if isinstance(message, Mapping)
             and str(message.get("text") or "").strip()]
    if not phrase or not texts:
        return None
    present = sum(1 for text in texts if phrase in text)
    return round(present / len(texts), 6)


def style_diversity_from_vectors(
    style_vectors: Mapping[str, Mapping[str, Any]],
    *,
    scale_range: float = 4.0,
) -> float:
    """Mean pairwise L1 distance between style vectors, normalised to [0,1].

    The six style axes are 1–5 integers, so the maximum per-axis distance is
    four.  A run whose agents all share one style scores 0; a maximally
    diverse cast scores 1.
    """
    vectors: Dict[str, Dict[str, float]] = {}
    for agent_id, raw in style_vectors.items():
        if not isinstance(raw, Mapping):
            continue
        vector = {}
        for axis, value in raw.items():
            try:
                vector[str(axis)] = float(value)
            except (TypeError, ValueError):
                continue
        if vector:
            vectors[str(agent_id)] = vector
    ids = sorted(vectors)
    if len(ids) < 2 or scale_range <= 0:
        return 0.0
    distances: List[float] = []
    for left_index, left in enumerate(ids):
        for right in ids[left_index + 1:]:
            axes = sorted(set(vectors[left]) | set(vectors[right]))
            if not axes:
                continue
            distance = sum(
                abs(vectors[left].get(axis, 3.0)
                    - vectors[right].get(axis, 3.0))
                for axis in axes) / (len(axes) * scale_range)
            distances.append(distance)
    return round(sum(distances) / len(distances), 6) if distances else 0.0


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def deliberative_quality_score(
    *,
    graph_metrics: Mapping[str, Any],
    style_diversity: float,
    cognitive_budget_mean: float,
    procedural_metrics: Mapping[str, Any],
    weights: Optional[Mapping[str, float]] = None,
) -> QualityScore:
    """The non-separable ``Q(M)`` over structure, style, cognition and process.

    ``structure`` uses connectivity, mean degree (relative to the roster) and
    degree dispersion; ``cognitive`` log-normalises the mean token capital;
    ``procedural`` is the DQI-4 composite.  The two interaction terms are what
    make the score non-separable: a well-connected but procedurally poor run
    is penalised beyond the additive main effects.
    """
    n = max(1, int(graph_metrics.get("num_nodes") or 1))
    mean_degree = float(graph_metrics.get("average_degree") or 0.0)
    min_degree = float(graph_metrics.get("min_degree") or 0.0)
    max_degree = float(graph_metrics.get("max_degree") or 0.0)
    connected = bool(graph_metrics.get("connected", True))
    density = min(1.0, mean_degree / max(n - 1, 1))
    dispersion = 1.0 - min(
        1.0, (max_degree - min_degree) / max(mean_degree * 2.0, 1.0))
    structure = _clamp(
        (1.0 if connected else 0.0) * (0.65 * density + 0.35 * dispersion))

    style = _clamp(style_diversity)
    cognitive = _clamp(
        math.log1p(max(0.0, float(cognitive_budget_mean))) / math.log1p(10_000))
    procedural = _clamp(
        float(procedural_metrics.get("composite")
              if isinstance(procedural_metrics, Mapping)
              else procedural_metrics or 0.0))

    chosen = {
        "structure": 0.30,
        "style": 0.15,
        "cognitive": 0.15,
        "procedural": 0.25,
        "structure_procedural": 0.075,
        "cognitive_procedural": 0.075,
    }
    if weights:
        for key, value in weights.items():
            if key in chosen:
                chosen[key] = float(value)
    total_weight = sum(chosen.values())
    if total_weight <= 0:
        raise ValueError("Q(M) weights must sum to a positive value")
    weights_norm = {key: value / total_weight for key, value in chosen.items()}

    structure_x_procedural = structure * procedural
    cognitive_x_procedural = cognitive * procedural
    score = (
        weights_norm["structure"] * structure
        + weights_norm["style"] * style
        + weights_norm["cognitive"] * cognitive
        + weights_norm["procedural"] * procedural
        + weights_norm["structure_procedural"] * structure_x_procedural
        + weights_norm["cognitive_procedural"] * cognitive_x_procedural
    )
    return QualityScore(
        structure=round(structure, 6),
        style=round(style, 6),
        cognitive=round(cognitive, 6),
        procedural=round(procedural, 6),
        structure_procedural_interaction=round(
            structure_x_procedural, 6),
        cognitive_procedural_interaction=round(
            cognitive_x_procedural, 6),
        score=round(score, 6),
        weights={key: round(value, 6)
                 for key, value in weights_norm.items()},
        details={
            "num_nodes": n,
            "connected": connected,
            "density": round(density, 6),
            "degree_dispersion": round(dispersion, 6),
            "cognitive_budget_mean": round(
                float(cognitive_budget_mean), 3),
        },
    )
