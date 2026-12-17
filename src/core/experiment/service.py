"""Shared experiment operations used by the HTTP router and agent tools.

The router used to own the scenario-creation workflow (binding library
agents, validating the cast against the schema, then writing the note).
Agent tools need exactly the same semantics, so the workflow lives here and
both callers share it instead of drifting.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from .types import DEFAULT_STATEMENT_CHARS, ExperimentError
from .vault import (
    create_scenario_note,
    derive_cast,
    load_schema,
    schema_note_targets,
    vault_root,
)
from ..vault.agents import ensure_binding_note
from ..vault.prompt_writer import find_agent_note


def create_experiment_scenario(
    user_id: str,
    project_id: str,
    *,
    topic: str,
    schema: str,
    cast: Optional[Sequence[str]] = None,
    max_chars: int = DEFAULT_STATEMENT_CHARS,
    folder: str = "",
) -> Dict[str, Any]:
    """Create or reuse the ad-hoc scenario note for a schema.

    When ``cast`` is omitted the schema's own speaking order is used.  A
    supplied cast must match the schema exactly: this is the same rule the
    experiment console enforces, and violating it would produce a plan that
    cannot run.  Library-only agents get their binding note written where
    the canvas points before the note is created.
    """
    vault = vault_root(user_id, project_id, folder)
    if not vault.is_dir():
        raise ExperimentError(f"Vault path '{vault}' not found.")

    targets = schema_note_targets(vault, schema)
    supplied = None if cast is None else [
        str(agent_id).strip() for agent_id in cast
        if str(agent_id).strip()
    ]
    # Bind the supplied cast before loading the schema: a library-only agent
    # has no vault note yet, and load_schema correctly refuses a canvas whose
    # referenced note is missing. This mirrors the console's order.
    if supplied is not None:
        for agent_id in supplied:
            existing = find_agent_note(vault, agent_id)
            target = targets.get(agent_id)
            if existing is not None:
                if target is not None and not target.exists():
                    raise ExperimentError(
                        f"agent '{agent_id}' is bound at "
                        f"'{existing.relative_to(vault).as_posix()}' but the "
                        f"schema expects "
                        f"'{target.relative_to(vault).as_posix()}'; "
                        "move or remove the binding note, or point the "
                        "canvas node at the note")
                continue
            ensure_binding_note(
                user_id, project_id, agent_id, note_path=target,
                folder=folder)

    plan = load_schema(vault, schema, user_id=user_id)
    schema_cast = [agent.agent_id for agent in derive_cast(plan)]
    schema_ids = set(schema_cast)
    selected = supplied if supplied is not None else schema_cast
    selected_set = set(selected)
    if selected_set != schema_ids:
        missing = sorted(schema_ids - selected_set)
        extra = sorted(selected_set - schema_ids)
        raise ExperimentError(
            "every schema agent must be selected and every deliberator "
            "must be in the schema "
            f"(missing: {missing or 'none'}, "
            f"not in schema: {extra or 'none'})")

    path = create_scenario_note(
        vault,
        topic=topic,
        schema=schema,
        cast=selected,
        max_chars=max_chars,
    )
    return {
        "ok": True,
        "path": path,
        "schema": schema,
        "cast": selected,
        "max_chars": int(max_chars),
    }
