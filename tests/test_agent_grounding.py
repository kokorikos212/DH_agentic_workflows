"""Deterministic grounding checks for agent replies."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.grounding import (  # noqa: E402
    ToolRecord,
    verify_agent_reply,
)


def _record(name, result, *, parsed=None, status="done"):
    if parsed is None:
        try:
            parsed = json.loads(result)
        except ValueError:
            parsed = None
    return ToolRecord(
        name=name,
        status=status,
        arguments={},
        result=result,
        parsed=parsed,
    )


def test_a_delete_claim_without_evidence_is_severe():
    result = verify_agent_reply(
        "I deleted scale_free-5d3fc096 and moved its log to trash.",
        [], [], user_message="delete scale_free-5d3fc096",
    )

    assert result["ok"] is False
    assert result["severe"] is True
    assert any("no successful delete tool" in warning
               for warning in result["warnings"])


def test_a_confirmed_delete_with_evidence_is_grounded():
    record = _record(
        "experiment_delete",
        json.dumps({
            "ok": True, "deleted": True,
            "moved": ["EXPERIMENTS/Networks/scale_free-5d3fc096"],
            "trash_path": "EXPERIMENTS/.trash/x",
        }),
        parsed={"ok": True, "deleted": True,
                "moved": ["EXPERIMENTS/Networks/scale_free-5d3fc096"],
                "trash_path": "EXPERIMENTS/.trash/x"},
    )

    result = verify_agent_reply(
        "I moved scale_free-5d3fc096 to "
        "`EXPERIMENTS/.trash/x`.",
        [record], [],
        user_message="delete scale_free-5d3fc096",
    )

    assert result["ok"] is True
    assert result["actions"]["delete"] is True
    assert result["warnings"] == []


def test_a_dry_run_does_not_license_a_moved_claim():
    parsed = {
        "ok": True, "dry_run": True, "deleted": False,
        "paths": ["EXPERIMENTS/Networks/scale_free-5d3fc096"],
    }
    record = _record(
        "experiment_delete", json.dumps(parsed), parsed=parsed)

    result = verify_agent_reply(
        "I moved scale_free-5d3fc096 to trash.",
        [record], [], user_message="delete scale_free-5d3fc096",
    )

    assert result["ok"] is False
    assert result["severe"] is True


def test_navigation_claim_requires_a_ui_action():
    without = verify_agent_reply(
        "The Reports tab is now open.", [], [])
    assert without["ok"] is False
    assert any("no navigation action" in warning
               for warning in without["warnings"])

    with_action = verify_agent_reply(
        "The Reports tab is now open.", [],
        [{"kind": "experiment_tab", "tab": "reports"}])
    assert with_action["ok"] is True


def test_unverified_path_and_count_are_flagged():
    reply = ("There are 99 runs. The latest file is "
             "`EXPERIMENTS/Networks/ghost-abcdef12/Network.canvas`.")
    result = verify_agent_reply(reply, [], [])

    warnings = "\n".join(result["warnings"])
    assert "unverified path" in warnings
    assert "unverified experiment id" in warnings
    assert "'99 runs'" in warnings


def test_structured_counts_reject_a_stray_number():
    parsed = {
        "ok": True,
        "counts": {"network_runs": 1, "scenarios": 4},
        "network_runs": [{"experiment_id": "scale_free-f44a9ddc",
                          "nodes": 16, "rounds": 5}],
    }
    record = _record(
        "experiment_inventory", json.dumps(parsed), parsed=parsed)

    wrong = verify_agent_reply(
        "There are 7 network runs.", [record], [])
    assert any("supports [1] runs" in warning
               for warning in wrong["warnings"])

    parsed_seven = {
        "ok": True,
        "counts": {"network_runs": 7},
        "network_runs": [{"experiment_id": "scale_free-f44a9ddc",
                          "nodes": 16, "rounds": 5}],
    }
    record_seven = _record(
        "experiment_inventory", json.dumps(parsed_seven),
        parsed=parsed_seven)
    word_wrong = verify_agent_reply(
        "Only one network run is active.", [record_seven], [])
    assert any("one network run" in warning
               for warning in word_wrong["warnings"])

    right = verify_agent_reply(
        "There is 1 network run and it has 16 nodes.", [record], [])
    assert right["ok"] is True


def test_tool_result_paths_and_counts_are_allowed():
    inventory = json.dumps({
        "ok": True,
        "counts": {"network_runs": 7},
        "network_runs": [{"experiment_id": "scale_free-5d3fc096"}],
    })
    record = _record("experiment_inventory", inventory)

    result = verify_agent_reply(
        "There are 7 runs, including `scale_free-5d3fc096`.",
        [record], [])

    assert result["ok"] is True


def test_a_failed_tool_cannot_be_reported_as_success():
    failed = _record(
        "experiment_delete",
        json.dumps({"ok": False, "error": "not found"}),
        status="error",
        parsed={"ok": False, "error": "not found"},
    )

    result = verify_agent_reply(
        "Done — the run was moved to trash.", [failed], [])

    warnings = "\n".join(result["warnings"])
    assert "At least one tool failed" in warnings


def test_claimed_tool_must_have_been_called():
    result = verify_agent_reply(
        "I used experiment_inventory to check the project.", [], [])
    assert any("was not called" in warning
               for warning in result["warnings"])

    record = _record("experiment_inventory", '{"ok":true}')
    okay = verify_agent_reply(
        "I used experiment_inventory to check the project.", [record], [])
    assert okay["ok"] is True


def test_creation_claims_require_or_accept_write_evidence():
    without = verify_agent_reply(
        "Created `EXPERIMENTS/Senarios/new.md`.", [], [])
    assert without["ok"] is False
    assert any("no successful write/create" in warning
               for warning in without["warnings"])

    record = _record("write_file", "Successfully saved to /tmp/new.md")
    with_evidence = verify_agent_reply(
        "Created `EXPERIMENTS/Senarios/new.md`.", [record], [],
        user_message="EXPERIMENTS/Senarios/new.md")
    assert with_evidence["ok"] is True


def test_archive_table_with_abbreviated_real_paths_is_grounded():
    """The proof's table was accurate; brief paths and 'deleted run' labels
    describe history, not a fresh action claim."""
    directory = "\n".join(
        f"EXPERIMENTS/.trash/20261124T10261{index}Z-run-{index}/"
        f"EXPERIMENTS/Networks/scale_free-0000000{index}/Network.canvas"
        for index in range(1, 4)
    )
    record = _record("list_directory", directory)
    reply = "\n".join([
        "| Location | Status | Notes |",
        "|---|---|---|",
        "| `.trash/.../scale_free-00000001/Network.canvas` | Archived | "
        "1 deleted run |",
        "| `.trash/.../scale_free-00000002/Network.canvas` | Archived | "
        "previously deleted runs |",
        "The experiment_delete tool moved them there in previous sessions.",
    ])

    result = verify_agent_reply(reply, [record], [])

    assert result["ok"] is True, result["warnings"]
    assert result["severe"] is False


def test_trash_inventory_id_supports_an_abbreviated_network_path():
    parsed = {
        "ok": True,
        "counts": {"trash": 1},
        "trash": [{"name": "stamp", "network_canvases": 1,
                   "experiment_ids": ["scale_free-5d3fc096"]}],
    }
    record = _record(
        "experiment_inventory", json.dumps(parsed), parsed=parsed)
    reply = "` .trash/.../scale_free-5d3fc096/Network.canvas` is archived."

    result = verify_agent_reply(reply, [record], [])

    assert result["ok"] is True, result["warnings"]


def test_abbreviated_ghost_path_is_still_flagged():
    record = _record(
        "list_directory",
        "EXPERIMENTS/.trash/x/EXPERIMENTS/Networks/real-00000001/Network.canvas",
    )
    reply = "| `.trash/.../ghost-00000002/Network.canvas` | Archived |"

    result = verify_agent_reply(reply, [record], [])

    assert any("unverified path" in warning
               for warning in result["warnings"])


def test_broad_project_mutations_are_evidence():
    delete_record = _record(
        "project_delete",
        json.dumps({"ok": True, "verified": True, "deleted": True,
                    "mode": "trash",
                    "trash_path": ".trash/x"}),
        parsed={"ok": True, "verified": True, "deleted": True,
                "mode": "trash", "trash_path": ".trash/x"},
    )
    deleted = verify_agent_reply(
        "I deleted `notes/old.md`.", [delete_record], [],
        user_message="delete notes/old.md")
    assert deleted["ok"] is True

    write_record = _record(
        "project_write",
        json.dumps({"ok": True, "verified": True, "op": "create",
                    "path": "notes/new.md"}),
        parsed={"ok": True, "verified": True, "op": "create",
                "path": "notes/new.md"},
    )
    created = verify_agent_reply(
        "Created `notes/new.md`.", [write_record], [],
        user_message="create notes/new.md")
    assert created["ok"] is True


def test_unverified_broad_mutation_does_not_count_as_evidence():
    dry = _record(
        "project_delete",
        json.dumps({"ok": True, "dry_run": True, "verified": False}),
        parsed={"ok": True, "dry_run": True, "verified": False},
    )
    result = verify_agent_reply(
        "I deleted `notes/old.md`.", [dry], [],
        user_message="delete notes/old.md")
    assert result["ok"] is False
    assert result["severe"] is True


def test_a_plain_answer_is_not_flagged():
    result = verify_agent_reply("Hello. How can I help?", [], [])
    assert result["ok"] is True
    assert result["warnings"] == []
