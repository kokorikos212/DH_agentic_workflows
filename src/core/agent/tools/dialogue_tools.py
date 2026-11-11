"""The turn-passing dialogue experiment, callable by the agent loop.

The run takes as long as N model calls, so it is submitted as a background
job (``JOB_MANAGER``): the tool returns a job id immediately, the studio's
jobs surface reports per-turn progress, and a stop request is honoured at
the next turn boundary. The scheme and cast are validated *before* the job
is spawned, so a typo costs no model call.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool


class RunDialogueExperimentArgs(BaseModel):
    topic: str = Field(
        ...,
        min_length=1,
        description="The question the personas deliberate, in one sentence. "
                    "The scheme is topic-agnostic; this is the content.",
    )
    scheme: str = Field(
        default="deliberation_scheme1",
        description="Stem or scheme_id of a 'deliberation-scheme' note in "
                    "the research vault.",
    )
    run_name: str = Field(
        default="",
        description="Optional name for the run's canvas and transcript "
                    "(letters, digits, '-' or '_'). A timestamp is used "
                    "when omitted.",
    )


class RunDialogueExperimentTool(BaseAgentTool):
    name = "run_dialogue_experiment"
    description = (
        "Run a multi-turn deliberation between the cast personas on the "
        "'deliberation-scheme' note (default deliberation_scheme1): each "
        "turn's reply is passed to the next agent in scheme order. The run "
        "is a background job that writes an Obsidian canvas and a markdown "
        "transcript under the scheme's runs/ folder. Returns the job id to "
        "poll; stop requests are honoured between turns."
    )
    args_schema = RunDialogueExperimentArgs

    def run(self, user: str, project: str, **kwargs: Any) -> str:
        from ...ingestion.jobs import JOB_MANAGER
        from ..dialogue_experiment import (
            DialogueExperimentError,
            build_plan,
            run_dialogue_experiment,
        )

        topic = str(kwargs.get("topic") or "").strip()
        scheme = (str(kwargs.get("scheme") or "").strip()
                  or "deliberation_scheme1")
        run_name = str(kwargs.get("run_name") or "").strip()
        if not run_name:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            run_name = f"dialogue_{stamp}"

        try:
            plan = build_plan(user, project, scheme, topic, run_name)
        except DialogueExperimentError as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        def runner(state):
            run_dialogue_experiment(plan, state=state)

        job_id = JOB_MANAGER.submit(
            "dialogue_experiment", user, project, runner)
        return json.dumps({
            "ok": True,
            "job_id": job_id,
            "scheme": plan.scheme_id,
            "cast_canvas": plan.cast_canvas,
            "topic": plan.topic,
            "turns": len(plan.turns),
            "run_name": plan.run_name,
            "canvas": str(plan.canvas_path),
            "transcript": str(plan.transcript_path),
            "message": (
                f"Dialogue experiment submitted as job {job_id}: "
                f"{len(plan.turns)} turns, canvas at "
                f"{plan.canvas_path.name}. Poll GET /api/jobs/{job_id}."),
        }, ensure_ascii=False)
