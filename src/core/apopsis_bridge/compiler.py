"""Compile a completed Talos run into a deterministic Apopsis import payload.

The bridge is a pure post-processor: it reads the run's manifest, public
Turtle graph, timings and private logs, and writes ``apopsis_payload.json``.
Entity keys are stable across recompilations, so an Apopsis import can upsert
instead of duplicating. Nothing here calls an Apopsis service.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote, unquote

from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF, RDFS

from ..deliberation.artifacts import parse_personal_log
from ..deliberation.assertion import (
    ATTACK_ASPECTS,
    ATTACK_RELATIONS,
    STANCE_TO_VOTE,
)

PAYLOAD_VERSION = "apopsis-bridge-v0"
APOPSIS_PAYLOAD_NAME = "apopsis_payload.json"
SCORES_NAME = "scores.json"

RUN_BASE = "https://talos.local/run/"
EVIDENCE_BASE = "https://talos.local/evidence/"

IBIS = Namespace("http://purl.org/ibis#")
AIF = Namespace("http://www.arg.tech/aif#")
SCHEMA = Namespace("https://schema.org/")
TALOS = Namespace("http://talos.ai/ontology/deliberation#")
EX = Namespace("http://example.org/ontology/")

#: Relation URI → (Apopsis mapping, optional annotation kind).
RELATION_MAP = {
    IBIS.rebuts: ("objectsTo", None),
    AIF.conflicts: ("objectsTo", None),
    AIF.supports: ("supports", None),
    IBIS.endorses: ("supports", None),
    IBIS.respondsTo: ("respondsTo", None),
    IBIS.reframes: ("respondsTo", "reframe"),
    SCHEMA.isBasedOn: ("supports", None),
}
RELATION_NAMES = {
    IBIS.rebuts: "ibis:rebuts",
    AIF.conflicts: "aif:conflicts",
    AIF.supports: "aif:supports",
    IBIS.endorses: "ibis:endorses",
    IBIS.respondsTo: "ibis:respondsTo",
    IBIS.reframes: "ibis:reframes",
    SCHEMA.isBasedOn: "schema:isBasedOn",
}


class ApopsisBridgeError(ValueError):
    """The run cannot be compiled into an Apopsis payload."""


# ── small readers ────────────────────────────────────────────────────────────

def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ApopsisBridgeError(f"{path.name} is unreadable: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ApopsisBridgeError(
            f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ApopsisBridgeError(f"{path.name} must contain a JSON object")
    return data


def _read_graph(path: Path) -> Graph:
    graph = Graph()
    try:
        graph.parse(path, format="turtle")
    except Exception as exc:  # rdflib parser failures are not one class
        raise ApopsisBridgeError(
            f"conversation.ttl is not valid Turtle: {exc}") from exc
    return graph


def _infer_user_id(run_dir: Path) -> str:
    parts = Path(run_dir).resolve().parts
    for index, part in enumerate(parts[:-1]):
        if part == "data" and parts[index + 1] == "users":
            if index + 2 < len(parts):
                return parts[index + 2]
    raise ApopsisBridgeError(
        "user_id is required: it cannot be inferred from the run path")


def _resolve_user_id(run_dir: Path, explicit: str) -> str:
    user_id = (explicit or "").strip() or _infer_user_id(run_dir)
    return user_id


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _write_payload(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(
        payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    _atomic_text(path, text)


# ── graph helpers ────────────────────────────────────────────────────────────

def _turn_index(graph: Graph, turn: URIRef) -> Optional[int]:
    value = next(graph.objects(turn, TALOS.turnNumber), None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _turn_nodes(graph: Graph) -> List[URIRef]:
    nodes = set(graph.subjects(RDF.type, IBIS.Position))
    nodes.update(graph.subjects(TALOS.turnNumber, None))
    return sorted(
        (node for node in nodes if _turn_index(graph, node) is not None),
        key=lambda node: (_turn_index(graph, node) or 0, str(node)))


def _literal(graph: Graph, subject: URIRef, predicate: Any) -> str:
    value = next(graph.objects(subject, predicate), None)
    return "" if value is None else str(value)


def _agent_uri(graph: Graph, turn: URIRef) -> Optional[URIRef]:
    candidates = sorted(
        (subject for subject in graph.subjects(IBIS.asserts, turn)
         if (subject, RDF.type, SCHEMA.Person) in graph),
        key=str)
    return candidates[0] if candidates else None


def _agent_id(agent: Optional[URIRef]) -> str:
    if agent is None:
        return ""
    text = str(agent)
    marker = "/agent_"
    if marker not in text:
        return text.rsplit("/", 1)[-1]
    return unquote(text.rsplit(marker, 1)[1])


def _relation_edges(
    graph: Graph, turn: URIRef,
) -> List[Tuple[URIRef, URIRef]]:
    """Relation predicate/target pairs, excluding evidence-node links."""
    edges: List[Tuple[URIRef, URIRef]] = []
    for predicate in RELATION_MAP:
        for target in graph.objects(turn, predicate):
            if (target, RDF.type, EX.Evidence) in graph:
                continue
            edges.append((predicate, target))
    return sorted(edges, key=lambda item: (str(item[0]), str(item[1])))


def _target_label(graph: Graph, run_topic: URIRef, target: URIRef) -> str:
    if target == run_topic:
        return "topic"
    index = _turn_index(graph, target)
    if index is not None:
        return f"turn_{index:03d}"
    return str(target)


def _target_key(
    graph: Graph, run_id: str, run_topic: URIRef,
    target: URIRef,
) -> str:
    if target == run_topic:
        return f"issue:{run_id}"
    index = _turn_index(graph, target)
    if index is not None:
        return f"position:{run_id}:{index:03d}"
    return f"urn:apopsis:target:{_sha1(str(target))}"


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _provenance(
    *,
    run_id: str,
    turn_index: int,
    scheme_sha256: str,
    memory_digest: str,
    row: Mapping[str, Any],
    evidence_ids: Sequence[str],
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "turn_index": int(turn_index),
        "scheme_sha256": scheme_sha256,
        "agent_id": row.get("agent_id"),
        "actor_type": "llm_agent",
        "model": row.get("model"),
        "temperature": row.get("temperature"),
        "prompt_sha256": row.get("prompt_sha256"),
        "memory_snapshot_digest": memory_digest,
        "evidence_ids": list(evidence_ids),
    }


# ── the compiler ─────────────────────────────────────────────────────────────

def compile_apopsis_bundle(
    run_dir: Path,
    *,
    user_id: str = "",
    scores: Any = None,
) -> Path:
    """Write ``apopsis_payload.json`` for one completed run."""
    run_dir = Path(run_dir).resolve()
    run = _read_json(run_dir / "run.json")
    _read_json(run_dir / "timings.json")
    graph = _read_graph(run_dir / "conversation.ttl")

    run_id = str(run.get("run_id") or "").strip()
    if not run_id:
        raise ApopsisBridgeError("run.json is missing run_id")
    user_id = _resolve_user_id(run_dir, user_id)

    scheme = run.get("scheme") or {}
    scheme_sha256 = str(scheme.get("sha256") or "")
    memory = run.get("memory") or {}
    memory_digest = str(memory.get("snapshot_digest") or "")

    roster = run.get("roster") or {}
    rows = {
        str(row.get("agent_id") or ""): row
        for row in roster.get("agents") or ()
        if isinstance(row, Mapping)
    }
    observers = [str(item) for item in roster.get("observers") or ()]

    evidence_by_turn: Dict[int, List[str]] = {}
    for item in (run.get("evidence") or {}).get("turns") or ():
        if not isinstance(item, Mapping):
            continue
        try:
            index = int(item.get("turn"))
        except (TypeError, ValueError):
            continue
        evidence_by_turn[index] = [
            str(value) for value in item.get("evidence_ids") or ()
            if isinstance(value, str) and value.strip()
        ]

    timings_by_turn: Dict[int, Any] = {}
    timings = _read_json(run_dir / "timings.json")
    for item in timings.get("turns") or ():
        if not isinstance(item, Mapping):
            continue
        try:
            timings_by_turn[int(item.get("turn"))] = item.get("turn_total_ms")
        except (TypeError, ValueError):
            continue

    run_topic = URIRef(RUN_BASE + quote(run_id, safe="") + "/topic")
    issue_key = f"issue:{run_id}"
    issue = {
        "key": issue_key,
        "uri": f"urn:apopsis:issue:{run_id}",
        "type": "Issue",
        "label": str(run.get("topic") or _literal(graph, run_topic, RDFS.label)),
        "provenance": _provenance(
            run_id=run_id, turn_index=0, scheme_sha256=scheme_sha256,
            memory_digest=memory_digest, row={}, evidence_ids=()),
    }

    positions: List[Dict[str, Any]] = []
    position_keys: Dict[int, str] = {}
    topics: Dict[str, Dict[str, Any]] = {}
    arguments: Dict[str, Dict[str, Any]] = {}
    evidence: Dict[str, Dict[str, Any]] = {}

    for turn in _turn_nodes(graph):
        index = _turn_index(graph, turn)
        if index is None:
            continue
        agent = _agent_uri(graph, turn)
        agent_id = _agent_id(agent)
        row = rows.get(agent_id, {})
        evidence_ids = list(evidence_by_turn.get(index, ()))
        provenance = _provenance(
            run_id=run_id, turn_index=index, scheme_sha256=scheme_sha256,
            memory_digest=memory_digest, row=row, evidence_ids=evidence_ids)
        key = f"position:{run_id}:{index:03d}"
        position_keys[index] = key

        relations = _relation_edges(graph, turn)
        targets = [_target_label(graph, run_topic, target)
                   for _predicate, target in relations]
        relation_names = [RELATION_NAMES[predicate]
                          for predicate, _target in relations]
        weight = _float(next(
            graph.objects(turn, EX.justificationWeight), None))
        # The speaker's own attack aspect is part of the assertion; an older
        # run has no such triple and keeps the observer-vote fallback.
        turn_aspect = _literal(
            graph, turn, TALOS.aspect).strip().casefold()
        if turn_aspect not in ATTACK_ASPECTS:
            turn_aspect = None

        position = {
            "key": key,
            "uri": f"urn:apopsis:position:{run_id}:{index:03d}",
            "type": "Position",
            "turn_index": index,
            "label": _literal(graph, turn, RDFS.label),
            "speaker": row.get("label") or _literal(graph, agent, RDFS.label)
            if agent is not None else row.get("label"),
            "agent_id": agent_id,
            "claim": _literal(graph, turn, AIF.claimText),
            "relation": relation_names[0] if relation_names else "",
            "relations": relation_names,
            "targets": targets,
            "move": _literal(graph, turn, TALOS.dialecticalMove),
            "target_concept": _literal(graph, turn, TALOS.targetConcept),
            "ontology_hint": _literal(graph, turn, TALOS.primaryOntology),
            "justification_weight": weight,
            "duration_ms": timings_by_turn.get(index),
            "evidence_ids": evidence_ids,
            "provenance": provenance,
        }
        positions.append(position)

        label = position["target_concept"]
        if label:
            topic_key = f"topic:{run_id}:{_sha1(label)}"
            topics.setdefault(topic_key, {
                "key": topic_key,
                "uri": f"urn:apopsis:topic:{run_id}:{_sha1(label)}",
                "type": "Topic",
                "label": label,
                "provenance": provenance,
            })

        for predicate, target in relations:
            mapping, annotation = RELATION_MAP[predicate]
            target_label = _target_label(graph, run_topic, target)
            argument_key = (
                f"argument:{run_id}:{index:03d}:{target_label}")
            arguments.setdefault(argument_key, {
                "key": argument_key,
                "uri": (
                    f"urn:apopsis:argument:{run_id}:{index:03d}:"
                    f"{_sha1(target_label)}"),
                "type": "Argument",
                "turn_index": index,
                "from_position": key,
                "to": _target_key(graph, run_id, run_topic, target),
                "target": target_label,
                "mapping": mapping,
                "source_relation": RELATION_NAMES[predicate],
                "annotation": annotation,
                "aspect": (
                    turn_aspect
                    if RELATION_NAMES[predicate] in ATTACK_RELATIONS else None),
                "evidence_ids": evidence_ids,
                "provenance": provenance,
            })

        for chunk_id in evidence_ids:
            evidence_key = f"evidence:{quote(chunk_id, safe='')}"
            evidence.setdefault(evidence_key, {
                "key": evidence_key,
                "uri": EVIDENCE_BASE + quote(chunk_id, safe=""),
                "type": "Evidence",
                "chunk_id": chunk_id,
                "provenance": provenance,
            })

    # Map an observer entry's public target ids (``turn_001``/``topic``) to
    # the outgoing argument from that turn, so its stance/aspect can score
    # both the position and the argument the entry actually addresses.
    position_key_by_turn_index = {
        position["turn_index"]: position["key"] for position in positions}
    argument_by_source_target: Dict[Tuple[str, str], str] = {}
    for key, argument in arguments.items():
        source = argument.get("from_position")
        to_key = str(argument.get("to") or "")
        if to_key == f"issue:{run_id}":
            target_id = "topic"
        elif to_key.startswith(f"position:{run_id}:"):
            target_id = f"turn_{to_key.rsplit(':', 1)[-1]}"
        else:
            continue
        if isinstance(source, str):
            argument_by_source_target[(source, target_id)] = key

    votes: Dict[str, Dict[str, Any]] = {}
    annotations: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    for observer_id in observers:
        row = rows.get(observer_id)
        if not row:
            warnings.append(f"observer {observer_id!r} is not in the roster")
            continue
        log_path = row.get("log_path")
        if not isinstance(log_path, str) or not log_path.strip():
            warnings.append(f"observer {observer_id!r} has no log_path")
            continue
        try:
            view = parse_personal_log(
                (run_dir / log_path).read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 — one bad log is a warning
            warnings.append(
                f"observer {observer_id!r} log is unreadable: {exc}")
            continue

        username = f"{user_id}:{observer_id}"
        for entry in view.entries:
            stance = entry.stance
            if stance not in STANCE_TO_VOTE and stance != "reframe":
                continue
            provenance = _provenance(
                run_id=run_id, turn_index=entry.turn,
                scheme_sha256=scheme_sha256,
                memory_digest=memory_digest, row=row, evidence_ids=())
            if stance == "reframe":
                key = (
                    f"annotation:{run_id}:{entry.turn:03d}:"
                    f"{observer_id}:reframe")
                annotations[key] = {
                    "key": key,
                    "uri": (
                        f"urn:apopsis:annotation:{run_id}:{entry.turn:03d}:"
                        f"{quote(observer_id, safe='')}:reframe"),
                    "type": "Annotation",
                    "kind": "reframe",
                    "policy": "non_vote",
                    "aspect": "reframe",
                    "turn_index": entry.turn,
                    "agent_id": observer_id,
                    "username": username,
                    "fallback": bool(entry.fallback),
                    "provenance": provenance,
                }
                continue
            attack_aspect = entry.aspect if stance == "conflict" else None
            source_key = position_key_by_turn_index.get(entry.turn)
            argument_keys = list(dict.fromkeys(
                argument_by_source_target[(source_key, target)]
                for target in entry.targets
                if isinstance(source_key, str)
                and (source_key, target) in argument_by_source_target
            ))
            if attack_aspect:
                for argument_key in argument_keys:
                    if arguments[argument_key].get("aspect") is None:
                        arguments[argument_key]["aspect"] = attack_aspect
            if isinstance(source_key, str):
                matched_targets = {
                    target for target in entry.targets
                    if (source_key, target) in argument_by_source_target}
                for target in entry.targets:
                    if target not in matched_targets:
                        warnings.append(
                            f"vote on turn {entry.turn} names {target!r} "
                            "with no matching argument")
            key = f"vote:{run_id}:{entry.turn:03d}:{observer_id}"
            votes[key] = {
                "key": key,
                "uri": (
                    f"urn:apopsis:vote:{run_id}:{entry.turn:03d}:"
                    f"{quote(observer_id, safe='')}"),
                "type": "Vote",
                "turn_index": entry.turn,
                "user_id": user_id,
                "agent_id": observer_id,
                "username": username,
                "stance": stance,
                "vote": STANCE_TO_VOTE[stance],
                "aspect": attack_aspect,
                "argument_keys": argument_keys,
                "fallback": bool(entry.fallback),
                "provenance": provenance,
            }

    payload = {
        "version": PAYLOAD_VERSION,
        "run_id": run_id,
        "issue": issue,
        "topics": sorted(topics.values(), key=lambda item: item["key"]),
        "positions": sorted(positions, key=lambda item: item["key"]),
        "arguments": sorted(arguments.values(),
                            key=lambda item: item["key"]),
        "evidence": sorted(evidence.values(), key=lambda item: item["key"]),
        "votes": sorted(votes.values(), key=lambda item: item["key"]),
        "annotations": sorted(annotations.values(),
                              key=lambda item: item["key"]),
        "warnings": sorted(set(warnings)),
    }
    output = run_dir / APOPSIS_PAYLOAD_NAME
    _write_payload(output, payload)
    if scores is not None:
        attach_apopsis_scores(run_dir, scores)
    return output


# ── score read-back ──────────────────────────────────────────────────────────

def _score_items(payload: Any) -> List[Mapping[str, Any]]:
    if isinstance(payload, Mapping):
        items = payload.get("scores")
    else:
        items = payload
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise ApopsisBridgeError(
            "scores payload must be a list or an object with a 'scores' list")
    normalized: List[Mapping[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ApopsisBridgeError("each score must be a JSON object")
        normalized.append(item)
    return normalized


def attach_apopsis_scores(run_dir: Path, scores_payload: Any) -> Path:
    """Join Apopsis acceptance/quality scores onto ``(run_id, turn_index)``."""
    run_dir = Path(run_dir).resolve()
    run = _read_json(run_dir / "run.json")
    run_id = str(run.get("run_id") or "").strip()
    if not run_id:
        raise ApopsisBridgeError("run.json is missing run_id")
    turn_indices = {
        int(turn.get("index"))
        for turn in (run.get("scheme") or {}).get("turns") or ()
        if isinstance(turn, Mapping)
        and isinstance(turn.get("index"), int)
    }

    matched: List[Dict[str, Any]] = []
    unmatched: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for item in _score_items(scores_payload):
        turn_index = item.get("turn_index")
        if isinstance(turn_index, bool) or not isinstance(turn_index, int):
            raise ApopsisBridgeError(
                "each score needs an integer turn_index")
        declared_run = item.get("run_id")
        if declared_run is not None and str(declared_run) != run_id:
            continue
        if turn_index in seen:
            raise ApopsisBridgeError(
                f"duplicate score for turn_index {turn_index}")
        seen.add(turn_index)
        score = dict(item)
        score["run_id"] = run_id
        score["turn_index"] = turn_index
        if turn_index in turn_indices:
            matched.append(score)
        else:
            unmatched.append(score)

    matched.sort(key=lambda item: item["turn_index"])
    unmatched.sort(key=lambda item: item["turn_index"])
    payload = {
        "run_id": run_id,
        "scores": matched,
        "unmatched": unmatched,
    }
    output = run_dir / SCORES_NAME
    _write_payload(output, payload)
    return output
