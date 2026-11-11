# tests/test_experiment_overview.py
"""A derived Obsidian canvas that mirrors the scenario against its schema."""

import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.overview import (  # noqa: E402
    build_overview,
    overview_filename,
    write_overview,
)
from talos_src.core.experiment.types import TurnPlan  # noqa: E402
from tests.test_experiment_logbook import _plan  # noqa: E402


def test_overview_filename_comes_from_file_stems():
    plan = _plan()
    assert overview_filename(plan.scenario, plan.schema) == (
        "overview(theater-deliberation-circle).canvas")


def test_build_overview_lays_out_the_cast_and_the_chain():
    base = _plan()
    alpha = replace(base.cast[0], x=-600, y=-400)
    beta = replace(base.cast[1], x=200, y=-400)
    plan = replace(
        base, cast=(alpha, beta),
        turns=(TurnPlan(1, alpha, beta),
               TurnPlan(2, beta, alpha, closes_loop=True)),
    )
    canvas = build_overview(plan)
    nodes = {node["id"]: node for node in canvas["nodes"]}

    assert nodes["alpha"] == {
        "id": "alpha", "type": "file",
        "file": "04_Workflows/cast/alpha.md",
        "x": -600, "y": -400, "width": 360, "height": 240,
    }
    groups = [node for node in canvas["nodes"] if node["type"] == "group"]
    assert groups[0]["label"] == "Experiment · Theater Deliberation"
    topic = next(node for node in canvas["nodes"] if node["type"] == "text")
    assert "We are the cast." in topic["text"]
    assert "Alpha → Beta → Alpha" in topic["text"]
    assert "≤ 600" in topic["text"]
    assert canvas["edges"] == [
        {"id": "turn_1_2", "fromNode": "alpha", "toNode": "beta",
         "label": "1 → 2"},
        {"id": "turn_2_1", "fromNode": "beta", "toNode": "alpha",
         "label": "2 → 1"},
    ]


def test_open_chain_has_no_closing_edge():
    base = _plan()
    alpha = replace(base.cast[0], x=0, y=0)
    beta = replace(base.cast[1], x=400, y=0)
    plan = replace(base, cast=(alpha, beta),
                   turns=(TurnPlan(1, alpha, beta),
                          TurnPlan(2, beta, None)),
                   closed_loop=False)
    canvas = build_overview(plan)
    assert [edge["label"] for edge in canvas["edges"]] == ["1 → 2"]
    topic = next(n for n in canvas["nodes"] if n["type"] == "text")
    assert "Alpha → Beta" in topic["text"]
    assert "Alpha → Beta → Alpha" not in topic["text"]


def test_write_overview_writes_and_refreshes(tmp_path):
    plan = _plan()
    path = write_overview(tmp_path, plan)
    assert path == (tmp_path / "EXPERIMENTS" / "Overviews"
                    / "overview(theater-deliberation-circle).canvas")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["nodes"]) == 4          # group, topic, alpha, beta
    assert len(data["edges"]) == 2

    write_overview(tmp_path, replace(plan, max_chars=400))
    refreshed = json.loads(path.read_text(encoding="utf-8"))
    topic = next(n for n in refreshed["nodes"] if n["type"] == "text")
    assert "≤ 400" in topic["text"]
