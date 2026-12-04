#!/usr/bin/env python3
"""Run the counterfactual branching deliberation experiment for a project.

The baseline dialogue runs to the freeze step, the state is deep-copied into
two branches, each receives one environment event, and each continues for
``--branch-steps`` turns. The report JSON carries per-turn records (branch,
gate mode, retrieved chunk ids, token capital, utterance), per-branch and
baseline metrics, a cosine divergence series, and the structural isolation
proof.

Usage:
    venv/bin/python scripts/branching_experiment.py --user Panos \\
        --project branching_experiment \\
        --agent-a zoe_konstantopoulou_agent --agent-b dr_eleanor_vance \\
        --topic "Public resource allocation, education funding" \\
        --run-id first-branching
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
talos_src = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = talos_src
_spec.loader.exec_module(talos_src)

from talos_src import paths  # noqa: E402

paths.bind_engine_paths()

# Mirrors app.py: the engine's .env carries LLM_API_KEY (or DEEPSEEK_KEY)/HF_TOKEN, and the
# provider resolution falls back to config.llm_api_key when the user's
# enclave has no saved key.
try:
    from src.config import config as engine_config  # noqa: E402

    engine_config.load_env()
except Exception:  # noqa: BLE001 — a missing .env leaves the environment
    pass

DEFAULT_TOPIC = "Public resource allocation, with education funding as the test case."
DEFAULT_EVENT_A = ("Sudden 15% reduction in the national education "
                   "allocation budget.")
DEFAULT_EVENT_B = ("Unforeseen 50M euro European infrastructure grant "
                   "allocated to public education.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="branching_experiment",
        description="Freeze a two-agent deliberation, fork it into two "
                    "event branches, and write the divergence report.")
    parser.add_argument("--user", required=True, help="user id")
    parser.add_argument("--project", required=True, help="project id")
    parser.add_argument("--agent-a", required=True,
                        help="agent id of the first speaker")
    parser.add_argument("--agent-b", required=True,
                        help="agent id of the second speaker")
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--event-a", default=DEFAULT_EVENT_A)
    parser.add_argument("--event-b", default=DEFAULT_EVENT_B)
    parser.add_argument("--turns-per-agent", type=int, default=3)
    parser.add_argument("--branch-steps", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--run-id", default="",
                        help="report id (default: UTC timestamp)")
    parser.add_argument("--output", default="",
                        help="report path (default: project "
                             "EXPERIMENTS/branching/<run_id>/report.json)")
    args = parser.parse_args(argv)

    run_id = args.run_id.strip() or datetime.now(timezone.utc).strftime(
        "%Y%m%d-%H%M%S")
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        from src.config import resolve_project_dir
        from talos_src.core.agent.persona_chat import resolve_chat_client
        from talos_src.core.experiment.branching import (
            Completion,
            render_report_markdown,
            run_experiment,
        )
        from talos_src.core.experiment.vault import vault_root
        from talos_src.core.rag.embeddings import get_embedding_model
        from talos_src.core.rag.service import consult
        from talos_src.core.rag.settings import RagSettings
        from talos_src.core.vault.agents import load_agents

        settings = RagSettings.from_env()
        by_id = {agent.agent_id: agent
                 for agent in load_agents(vault_root(args.user, args.project),
                                          user_id=args.user)}
        missing = [agent_id for agent_id in (args.agent_a, args.agent_b)
                   if agent_id not in by_id]
        if missing:
            raise ValueError(f"agent notes not found: {missing}")

        clients = {}

        def complete_for(agent):
            if agent.agent_id not in clients:
                clients[agent.agent_id] = resolve_chat_client(
                    args.user, agent.model)
            client, model = clients[agent.agent_id]

            def complete(system_prompt, prompt, temperature):
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system_prompt},
                              {"role": "user", "content": prompt}],
                    temperature=temperature, stream=False)
                usage = getattr(response, "usage", None)
                return Completion(
                    text=response.choices[0].message.content or "",
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(
                        usage, "completion_tokens", None))
            return complete

        embedder = get_embedding_model(settings.embedding_model)
        report = run_experiment(
            user_id=args.user, project_id=args.project, topic=args.topic,
            agents=[by_id[args.agent_a], by_id[args.agent_b]],
            event_a=args.event_a, event_b=args.event_b,
            turns_per_agent=args.turns_per_agent,
            branch_steps=args.branch_steps,
            temperature=args.temperature, settings=settings,
            complete_for=complete_for, consult_memory=consult,
            embed=lambda text: embedder.get_text_embedding(text))
    except Exception as exc:  # noqa: BLE001 — the CLI reports, never traces
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    finally:
        # Close the embedded client before interpreter teardown; otherwise
        # qdrant's finalizer prints an ImportError traceback on exit.
        from talos_src.core.rag.vector_store import reset_stores

        reset_stores()

    report["run_id"] = run_id
    report["generated_at"] = generated_at

    # Attribute every turn in the report to the provider that produced it.
    # ``complete_for`` populates ``clients`` lazily, so by now it holds the
    # resolved model each speaking agent actually used.
    from src.config import get_llm_profile
    from src.llm import resolve_llm_target

    target = resolve_llm_target(args.user)
    effective_models = {agent_id: resolved
                        for agent_id, (_client, resolved) in clients.items()}
    report["config"]["provider"] = {
        "profile": target.profile,
        "label": get_llm_profile(target.profile).label,
        "key_family": target.provider,
        "base_url": target.base_url,
        "default_model": target.model,
        "effective_models": effective_models,
    }
    for agent_id, row in (report.get("agents") or {}).items():
        if agent_id in effective_models:
            row["effective_model"] = effective_models[agent_id]
    output = (Path(args.output) if args.output else
              resolve_project_dir(args.user, args.project)
              / "EXPERIMENTS" / "branching" / run_id / "report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    log_output = output.parent / "log.md"
    log_output.write_text(render_report_markdown(report), encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "run_id": run_id,
        "output": str(output),
        "log": str(log_output),
        "baseline_turns": len(report["baseline"]["turns"]),
        "branch_turns": {name: len(branch["turns"])
                         for name, branch in report["branches"].items()},
        "mean_divergence": report["divergence"]["mean_divergence"],
        "isolation_verified": report["isolation"]["isolation_verified"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
