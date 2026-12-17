"""The local s-mDiCE engine and its canonical in-process loopback.

Every test builds a real Apopsis payload and exercises the production scorer;
the loopback test drives the real ``HttpApopsisClient`` over a real localhost
HTTP server. No score is mocked.
"""

import json
import statistics
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.apopsis_bridge.client import (  # noqa: E402
    ApopsisConfig,
    HttpApopsisClient,
)
from talos_src.core.apopsis_bridge.local import (  # noqa: E402
    ACC_WEIGHTS,
    ASPECTS,
    BASE_SCORE,
    GDIFF_DEGREE,
    QUA_WEIGHTS,
    UNSCOPED,
    ASR,
    VOTE_ACCEPTANCE,
    WILSON_BOUND,
    LocalApopsisEngine,
    LocalApopsisServer,
    g_cng,
    g_dlg,
    g_set,
    g_vot,
    g_2,
    summarize_positions,
)


def position(index: int, *, agent: str = "agent_a") -> dict:
    return {
        "key": f"position:run-1:{index:03d}",
        "uri": f"urn:apopsis:position:run-1:{index:03d}",
        "type": "Position",
        "turn_index": index,
        "label": f"Turn {index}",
        "speaker": f"Speaker {index}",
        "agent_id": agent,
        "claim": f"Claim {index}",
        "relation": "ibis:Position",
        "relations": [],
        "targets": [],
        "move": "Initial Stance",
        "target_concept": "Legitimacy",
        "ontology_hint": "ibis:Position",
        "justification_weight": None,
        "duration_ms": 1.0,
        "evidence_ids": [],
        "provenance": {},
    }


def vote(turn: int, agent: str, choice: str, *,
         aspect: str | None = None, argument_keys=()) -> dict:
    stance = {"accept": "support", "reject": "conflict",
              "abstain": "neutral"}[choice]
    return {
        "key": f"vote:run-1:{turn:03d}:{agent}",
        "uri": f"urn:apopsis:vote:run-1:{turn:03d}:{agent}",
        "type": "Vote",
        "turn_index": turn,
        "user_id": "u",
        "agent_id": agent,
        "username": f"u:{agent}",
        "stance": stance,
        "vote": choice,
        "fallback": False,
        "aspect": aspect,
        "argument_keys": list(argument_keys),
        "provenance": {},
    }


def argument(key: str, turn: int, from_key: str, to_key: str, *,
             mapping: str = "objectsTo", aspect: str | None = None,
             annotation: str | None = None) -> dict:
    return {
        "key": key,
        "uri": f"urn:apopsis:argument:run-1:{turn:03d}:{key}",
        "type": "Argument",
        "turn_index": turn,
        "from_position": from_key,
        "to": to_key,
        "target": "Turn 1",
        "mapping": mapping,
        "source_relation": "ibis:rebuts",
        "annotation": annotation,
        "aspect": aspect,
        "evidence_ids": [],
        "provenance": {},
    }


def payload(positions, arguments=(), votes=()) -> dict:
    return {
        "version": "apopsis-bridge-v0",
        "run_id": "run-1",
        "issue": {
            "key": "issue:run-1",
            "uri": "urn:apopsis:issue:run-1",
            "type": "Issue",
            "label": "Topic",
        },
        "topics": [],
        "positions": list(positions),
        "arguments": list(arguments),
        "evidence": [],
        "votes": list(votes),
        "annotations": [],
        "warnings": [],
    }


def _score(data: dict) -> dict:
    return LocalApopsisEngine().score(data)


def _by_turn(result: dict) -> dict:
    return {item["turn_index"]: item for item in result["positions"]}


def test_constants_are_the_supplied_values():
    assert ASPECTS == ("incorrect", "irrelevant", "insufficient")
    assert BASE_SCORE == 0.5
    assert VOTE_ACCEPTANCE == 0.35
    assert WILSON_BOUND == 1.96
    assert GDIFF_DEGREE == 3.0
    assert ASR == 1.0
    assert ACC_WEIGHTS == (0.4, 0.4, 0.2)
    assert QUA_WEIGHTS == (0.2, 0.4, 0.4)


def test_g_vot_is_the_wilson_blend():
    assert g_vot(0, 0) == 0.5
    assert 0.5 < g_vot(10, 0) < 1.0
    assert g_vot(1, 1) < g_vot(1, 0)
    assert g_vot(0, 10) < g_vot(10, 0)


def test_g_set_is_the_probabilistic_sum():
    assert g_set([]) == 0.0
    assert g_set([0.5, 0.5]) == 0.75
    assert g_set([1.0]) == 1.0


def test_unvoted_turn_returns_null_not_the_base_score():
    result = _score(payload([position(1)]))
    item = result["positions"][0]
    assert item["acceptance"] is None
    assert item["quality"] is None
    assert item["aspects"] is None
    assert item["vote_count"] == 0
    assert item["status"] == "unvoted"
    assert result["scores"] == [
        {"turn_index": 1, "acceptance": None, "quality": None,
         "vote_count": 0, "status": "unvoted"}]


def test_conflict_aspect_only_lowers_that_aspect():
    result = _score(payload(
        [position(1)],
        votes=[vote(1, "observer", "reject", aspect="incorrect")],
    ))
    item = result["positions"][0]
    expected_dlg = g_dlg(BASE_SCORE, g_set([g_vot(0, 1)]),
                         g_set([g_vot(1, 0)]))
    expected_cng = g_cng(g_2(BASE_SCORE, g_vot(0, 1)), 0.0, 0.0)
    assert item["aspects"]["incorrect"]["dlg"] == expected_dlg
    assert item["aspects"]["incorrect"]["cng"] == expected_cng
    assert item["aspects"]["irrelevant"]["dlg"] == 0.5
    assert item["aspects"]["irrelevant"]["cng"] == 0.5
    assert item["aspects"]["insufficient"]["dlg"] == 0.5
    assert item["aspects"]["insufficient"]["cng"] == 0.5
    assert item["acceptance"] == pytest.approx(sum(
        weight * item["aspects"][aspect]["dlg"]
        for weight, aspect in zip(ACC_WEIGHTS, ASPECTS)))
    assert item["quality"] == pytest.approx(sum(
        weight * item["aspects"][aspect]["cng"]
        for weight, aspect in zip(QUA_WEIGHTS, ASPECTS)))


def test_support_votes_count_in_every_aspect():
    result = _score(payload(
        [position(1)],
        votes=[vote(1, "observer", "accept")],
    ))
    item = result["positions"][0]
    expected_dlg = g_dlg(BASE_SCORE, g_set([g_vot(1, 0)]),
                         g_set([g_vot(0, 1)]))
    expected_cng = g_cng(g_2(BASE_SCORE, g_vot(1, 0)), 0.0, 0.0)
    for aspect in ASPECTS:
        assert item["aspects"][aspect]["dlg"] == expected_dlg
        assert item["aspects"][aspect]["cng"] == expected_cng
    assert item["acceptance"] == pytest.approx(expected_dlg)
    assert item["quality"] == pytest.approx(expected_cng)


def test_a_supporting_argument_raises_the_target_dialogue_strength():
    abstains = [
        vote(1, "observer", "abstain"),
        vote(2, "observer", "abstain"),
    ]
    base = _by_turn(_score(payload(
        [position(1), position(2)], votes=abstains)))
    with_support = _by_turn(_score(payload(
        [position(1), position(2)],
        [argument("argument:run-1:002:support", 2,
                  "position:run-1:002", "position:run-1:001",
                  mapping="supports")],
        votes=abstains,
    )))
    assert with_support[2]["acceptance"] == base[2]["acceptance"]
    for aspect in ASPECTS:
        assert (with_support[1]["aspects"][aspect]["dlg"]
                > base[1]["aspects"][aspect]["dlg"])


def test_dialogue_strength_dampens_opposition_by_gdiff_degree():
    assert (g_dlg(0.5, 0.0, 0.5) > g_dlg(0.5, 0.0, 1.0))
    assert g_dlg(0.5, 0.0, 0.0) == 0.5


def test_quality_penalizes_explanatory_supports_for_weak_arguments():
    assert g_cng(0.5, 0.5, 0.0) < g_cng(0.5, 0.0, 0.0)
    assert g_cng(1.0, 1.0, 0.0) == 1.0


def test_an_attacking_argument_lowers_only_its_aspect():
    result = _score(payload(
        [position(1), position(2)],
        [argument("argument:run-1:002:attack", 2,
                  "position:run-1:002", "position:run-1:001",
                  mapping="objectsTo", aspect="incorrect")],
        votes=[vote(1, "observer", "abstain")],
    ))
    turn_one = _by_turn(result)[1]
    assert turn_one["aspects"]["incorrect"]["dlg"] < 0.5
    assert turn_one["aspects"]["irrelevant"]["dlg"] == 0.5
    assert turn_one["aspects"]["insufficient"]["dlg"] == 0.5
    assert len(result["arguments"]) == 1
    assert result["arguments"][0]["mapping"] == "objectsTo"
    assert result["arguments"][0]["aspect"] == "incorrect"


def test_an_untagged_attack_lowers_only_insufficient():
    result = _score(payload(
        [position(1), position(2)],
        [argument("argument:run-1:002:attack", 2,
                  "position:run-1:002", "position:run-1:001",
                  mapping="objectsTo")],
        votes=[vote(1, "observer", "abstain")],
    ))
    turn_one = _by_turn(result)[1]
    assert turn_one["aspects"]["incorrect"]["dlg"] == 0.5
    assert turn_one["aspects"]["irrelevant"]["dlg"] == 0.5
    assert turn_one["aspects"]["insufficient"]["dlg"] == pytest.approx(0.4375)
    assert turn_one["acceptance"] == pytest.approx(0.4875)
    assert result["arguments"][0]["aspect"] == "insufficient"
    # The scoring fallback still lowers insufficient, but the reporting
    # ledger does not pretend an untagged edge belongs to that aspect.
    assert result["aspect_breakdown"]["incorrect"]["attacks"] == 0
    assert result["aspect_breakdown"]["irrelevant"]["attacks"] == 0
    assert result["aspect_breakdown"]["insufficient"]["attacks"] == 0
    assert result["aspect_breakdown"][UNSCOPED]["attacks"] == 1


def test_vote_counts_are_unique_not_aspect_attributions():
    target = "position:run-1:001"
    argument_key = "argument:run-1:001:topic"
    result = _score(payload(
        [position(1)],
        [argument(argument_key, 1, target, "issue:run-1",
                  mapping="supports")],
        votes=[vote(1, "observer", "accept",
                    argument_keys=[argument_key])],
    ))
    position_votes = result["positions"][0]["votes"]
    assert position_votes == {"accept": 1, "reject": 0, "abstain": 0}
    argument_votes = result["arguments"][0]["votes"]
    assert argument_votes == {"accept": 1, "reject": 0, "abstain": 0}


def test_abstains_do_not_change_the_base_score():
    result = _score(payload(
        [position(1)],
        votes=[vote(1, "observer", "abstain")],
    ))
    item = result["positions"][0]
    assert item["acceptance"] == 0.5
    assert item["quality"] == 0.5


def test_position_and_argument_scores_are_both_present():
    result = _score(payload(
        [position(1), position(2)],
        [argument("argument:run-1:002:one", 2,
                  "position:run-1:002", "position:run-1:001",
                  mapping="objectsTo", aspect="insufficient")],
        votes=[
            vote(1, "observer", "reject", aspect="insufficient"),
            vote(2, "observer2", "accept",
                 argument_keys=["argument:run-1:002:one"]),
        ],
    ))
    assert [item["turn_index"] for item in result["positions"]] == [1, 2]
    assert result["arguments"][0]["acceptance"] is not None
    assert result["arguments"][0]["quality"] is not None
    assert result["aspect_breakdown"]["insufficient"]["reject"] == 1
    assert result["stance_clusters"]["1"]["reject"] == ["observer"]


def test_aspect_breakdown_dedupes_votes_and_groups_by_aspect():
    target = "position:run-1:001"
    arg_t1 = "argument:run-1:001:topic"
    arg_t2_incorrect = "argument:run-1:002:attack-incorrect"
    arg_t2_support = "argument:run-1:002:support-insufficient"
    arg_t2_irrelevant_a = "argument:run-1:002:attack-irrelevant-a"
    arg_t2_irrelevant_b = "argument:run-1:002:attack-irrelevant-b"
    arg_t3_untagged = "argument:run-1:003:untagged"
    duplicated_vote = {
        **vote(1, "observer_a", "accept", argument_keys=[arg_t1]),
        "key": "vote:mirror:run-1:001:observer_a",
        "uri": "urn:apopsis:vote:mirror:run-1:001:observer_a",
    }
    result = _score(payload(
        [position(1), position(2), position(3)],
        [
            argument(arg_t1, 1, target, "issue:run-1",
                     mapping="supports"),
            argument(arg_t2_incorrect, 2, "position:run-1:002", target,
                     mapping="objectsTo", aspect="incorrect"),
            argument(arg_t2_support, 2, "position:run-1:002", target,
                     mapping="supports", aspect="insufficient"),
            argument(arg_t2_irrelevant_a, 2, "position:run-1:002", target,
                     mapping="objectsTo", aspect="irrelevant"),
            argument(arg_t2_irrelevant_b, 2, "position:run-1:002",
                     "issue:run-1", mapping="objectsTo",
                     aspect="irrelevant"),
            argument(arg_t3_untagged, 3, "position:run-1:003",
                     "position:run-1:002", mapping="respondsTo"),
        ],
        votes=[
            vote(1, "observer_a", "accept", argument_keys=[arg_t1]),
            duplicated_vote,
            vote(1, "observer_b", "reject", aspect="incorrect",
                 argument_keys=[arg_t1]),
            vote(2, "observer_a", "reject", aspect="irrelevant",
                 argument_keys=[arg_t2_incorrect]),
            vote(2, "observer_b", "accept",
                 argument_keys=[arg_t2_incorrect]),
            vote(3, "observer_a", "reject", aspect="insufficient",
                 argument_keys=[arg_t3_untagged]),
        ],
    ))

    # The mirrored record and the argument-targeted copies collapse: five
    # canonical votes, each counted once.
    assert len(result["votes"]) == 5
    breakdown = result["aspect_breakdown"]
    assert breakdown["incorrect"] == {
        "accept": 0, "reject": 1, "supports": 0, "attacks": 1,
        "weight_acc": ACC_WEIGHTS[0], "weight_qua": QUA_WEIGHTS[0]}
    assert breakdown["irrelevant"] == {
        "accept": 0, "reject": 1, "supports": 0, "attacks": 2,
        "weight_acc": ACC_WEIGHTS[1], "weight_qua": QUA_WEIGHTS[1]}
    assert breakdown["insufficient"] == {
        "accept": 0, "reject": 1, "supports": 1, "attacks": 0,
        "weight_acc": ACC_WEIGHTS[2], "weight_qua": QUA_WEIGHTS[2]}
    assert breakdown[UNSCOPED] == {
        "accept": 2, "reject": 0, "supports": 1, "attacks": 1,
        "weight_acc": 0.0, "weight_qua": 0.0}
    # No 2x inflation and no broadcast: totals equal the unique vote counts.
    assert sum(row["accept"] for row in breakdown.values()) == 2
    assert sum(row["reject"] for row in breakdown.values()) == 3
    # Rows differ wherever the synthetic inputs differ.
    assert len({
        (row["accept"], row["reject"], row["supports"], row["attacks"])
        for aspect, row in breakdown.items() if aspect != UNSCOPED
    }) > 1

    by_turn = _by_turn(result)
    assert by_turn[1]["votes"] == {"accept": 1, "reject": 1, "abstain": 0}
    assert by_turn[2]["votes"] == {"accept": 1, "reject": 1, "abstain": 0}
    assert by_turn[3]["votes"] == {"accept": 0, "reject": 1, "abstain": 0}


def test_unvoted_turns_return_null_and_are_excluded_from_rollups():
    result = _score(payload(
        [position(1), position(2), position(3), position(4)],
        votes=[
            vote(1, "observer_a", "accept"),
            vote(3, "observer_a", "reject", aspect="incorrect"),
        ],
    ))
    by_turn = _by_turn(result)
    for turn in (2, 4):
        item = by_turn[turn]
        assert item["acceptance"] is None
        assert item["quality"] is None
        assert item["aspects"] is None
        assert item["vote_count"] == 0
        assert item["status"] == "unvoted"
    for turn in (1, 3):
        item = by_turn[turn]
        assert item["acceptance"] is not None
        assert item["quality"] is not None
        assert item["vote_count"] == 1
        assert item["status"] == "voted"

    scores_by_turn = {row["turn_index"]: row for row in result["scores"]}
    assert scores_by_turn[2]["acceptance"] is None
    assert scores_by_turn[2]["status"] == "unvoted"
    assert scores_by_turn[4]["vote_count"] == 0

    summary = summarize_positions(result["positions"])
    voted = [by_turn[1], by_turn[3]]
    acceptance = [item["acceptance"] for item in voted]
    quality = [item["quality"] for item in voted]
    assert summary["voted_turns"] == 2
    assert summary["total_turns"] == 4
    assert summary["scored_positions"] == 2
    assert summary["acceptance_mean"] == pytest.approx(
        statistics.mean(acceptance))
    assert summary["quality_mean"] == pytest.approx(
        statistics.mean(quality))
    assert summary["acceptance_median"] == pytest.approx(
        statistics.median(acceptance))
    assert summary["quality_median"] == pytest.approx(
        statistics.median(quality))
    # Filling the two unvoted turns with 0.50 would have pulled the mean.
    naive = (sum(acceptance) + 2 * 0.5) / 4
    assert summary["acceptance_mean"] != pytest.approx(naive)


def test_live_snapshot_reports_voted_coverage_and_unvoted_nulls(tmp_path):
    from talos_src.core.apopsis_bridge.live import LiveApopsisSession

    data = payload(
        [position(1), position(2), position(3)],
        votes=[
            vote(1, "observer_a", "accept"),
            vote(3, "observer_a", "reject", aspect="incorrect"),
        ],
    )
    (tmp_path / "apopsis_payload.json").write_text(
        json.dumps(data), encoding="utf-8")
    session = LiveApopsisSession(tmp_path)
    try:
        snapshot = session.snapshot_from_artifacts()
    finally:
        session.close()

    assert snapshot is not None
    assert snapshot["voted_turns"] == 2
    assert snapshot["total_turns"] == 3
    assert snapshot["scored_positions"] == 2
    positions = {
        item["turn_index"]: item for item in snapshot["positions"]}
    assert positions[2]["acceptance"] is None
    assert positions[2]["quality"] is None
    assert positions[2]["status"] == "unvoted"
    acceptance = [positions[1]["acceptance"], positions[3]["acceptance"]]
    quality = [positions[1]["quality"], positions[3]["quality"]]
    assert snapshot["acceptance_mean"] == pytest.approx(
        statistics.mean(acceptance))
    assert snapshot["quality_mean"] == pytest.approx(
        statistics.mean(quality))
    assert snapshot["acceptance_median"] == pytest.approx(
        statistics.median(acceptance))
    assert snapshot["quality_median"] == pytest.approx(
        statistics.median(quality))


def test_local_server_speaks_the_canonical_contract():
    data = payload(
        [position(1)],
        votes=[vote(1, "observer", "accept")],
    )
    engine = LocalApopsisEngine()
    server = LocalApopsisServer(engine)
    try:
        base_url = server.start()
        client = HttpApopsisClient(
            ApopsisConfig(base_url=base_url, transport="http"))
        submission = client.submit(data)
        assert submission.import_id
        assert submission.positions == {
            1: "urn:apopsis:position:run-1:001"}
        scores = client.fetch_scores(submission)
        expected = engine.score(data)["scores"]
        assert scores["scores"] == expected
        assert scores["unmatched"] == []
    finally:
        server.close()
