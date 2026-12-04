#!/usr/bin/env python3
"""Build a network graph and simulate diffusion coverage over vault agents.

This is the CLI for :mod:`talos_src.core.experiment.network`. It enumerates
the agents visible from a research vault, builds a Watts-Strogatz small world
by iterative random attachment, adds the reusable control spy, simulates
send/no-send reach, and writes the graph back into the vault as notes, a
canvas and a JSON manifest. It does not call a provider: this is a graph
preview. The studio's Start diffusion runs the pairwise receiver deliberation
with RAG and live Apopsis.

Usage::

    venv/bin/python scripts/small_world_experiment.py \
        --user Panos --project assembly_deliberation \
        --rounds 3 --send-prob 0.5

    venv/bin/python scripts/small_world_experiment.py \
        --vault /path/to/02.research_vault --source vault \
        --limit 24 --experiment-id small-world-demo
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SEED_PASSAGE = (
    "We must earmark 12% of municipal green-transition funds strictly for "
    "vocational school retrofits."
)
DEFAULT_CANARY = "ring-fenced intergenerational equity"


def _bootstrap_backend() -> None:
    """Bind the vendored engines and this repository's ``talos_src`` alias."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
    if "talos_src" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "talos_src", PROJECT_ROOT / "src" / "__init__.py",
            submodule_search_locations=[str(PROJECT_ROOT / "src")])
        if spec is None or spec.loader is None:  # pragma: no cover
            raise RuntimeError("cannot locate the talos_src backend package")
        module = importlib.util.module_from_spec(spec)
        sys.modules["talos_src"] = module
        spec.loader.exec_module(module)
    from talos_src import paths

    paths.bind_engine_paths()


_bootstrap_backend()

from talos_src.core.agent.identity import agent_library_dir  # noqa: E402
from talos_src.core.experiment.network import (  # noqa: E402
    DiffusionParams,
    GraphTopologyParams,
    NetworkExperimentError,
    TOPOLOGIES,
    TOPOLOGY_DEMOS,
    TOPO_LABELS,
    create_experiment,
    ensure_demo_scenario,
    enumerate_agents,
    network_apopsis_summary,
    network_log_relative_path,
    slugify_experiment_id,
    select_agents,
)
from talos_src.core.experiment.vault import vault_root  # noqa: E402


def _default_experiment_id(topology: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{topology}-{stamp}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="small_world_experiment.py",
        description=(
            "Build a line, small-world, scale-free or modular network over "
            "the agents visible from a research vault, simulate seeded "
            "diffusion coverage with a control spy, and write the graph back "
            "into the vault (no provider calls)."))
    parser.add_argument("--vault", help="research vault path (02.research_vault)")
    parser.add_argument("--user", default="Panos",
                        help="user id used to resolve the project and library")
    parser.add_argument("--project", default="assembly_deliberation",
                        help="project id used to resolve the vault")
    parser.add_argument(
        "--source", default="visible",
        choices=("visible", "vault", "library", "corpus"),
        help=("agent source: visible = vault + canonical library (default); "
              "vault = vault notes only; library = canonical records only; "
              "corpus = data/parliament_corpus/personas/agents"))
    parser.add_argument(
        "--agents-dir",
        help=("explicit library/corpus directory; defaults to the user's "
              "agents library or the parliament corpus"))
    parser.add_argument("--topology", default="small_world",
                        choices=TOPOLOGIES,
                        help="graph topology (default: small_world)")
    parser.add_argument("--limit", type=int, default=None,
                        help="sample this many agents (default: all)")
    parser.add_argument("--k", type=int, default=4,
                        help="even ring degree for small_world (default: 4)")
    parser.add_argument("--rewire-prob", type=float, default=0.15,
                        help="fraction of ring edges rewired to shortcuts")
    parser.add_argument("--m-edges", type=int, default=2,
                        help="edges per new node for scale_free (default: 2)")
    parser.add_argument("--num-clusters", type=int, default=2,
                        help="blocks for modular (default: 2)")
    parser.add_argument("--intra-cluster-prob", type=float, default=0.75,
                        help="intra-block edge probability for modular")
    parser.add_argument("--inter-cluster-prob", type=float, default=0.05,
                        help="inter-block edge probability for modular")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed for agent sampling, rewiring and communities")
    parser.add_argument("--rounds", type=int, default=3,
                        help="diffusion rounds after the spy's seed round")
    parser.add_argument("--send-prob", type=float, default=0.5,
                        help="probability an informed agent sends each round")
    parser.add_argument("--spy-degree", type=int, default=4,
                        help="neighbors the control spy seeds in round 0")
    parser.add_argument("--seed-passage", default=None,
                        help="the passage the spy plants (default: the demo's)")
    parser.add_argument("--canary-phrase", default=None,
                        help="the phrase every message must preserve "
                             "(default: the demo's)")
    parser.add_argument("--experiment-id", default=None,
                        help="output folder name (default: timestamped)")
    parser.add_argument("--no-messages", action="store_true",
                        help="do not write messages.jsonl")
    parser.add_argument("--json", action="store_true",
                        help="print one machine-readable JSON summary")
    return parser


def _resolve_paths(args: argparse.Namespace) -> Dict[str, Optional[Path]]:
    vault = (Path(args.vault).expanduser().resolve()
             if args.vault else vault_root(args.user, args.project))
    if not vault.is_dir():
        raise NetworkExperimentError(f"vault not found: {vault}")

    library: Optional[Path] = None
    corpus: Optional[Path] = None
    if args.source in ("visible", "library"):
        library = (Path(args.agents_dir).expanduser().resolve()
                   if args.agents_dir else agent_library_dir(args.user))
        if not library.is_dir():
            raise NetworkExperimentError(f"agent library not found: {library}")
    if args.source == "corpus":
        corpus = (Path(args.agents_dir).expanduser().resolve()
                  if args.agents_dir
                  else PROJECT_ROOT / "data" / "parliament_corpus"
                       / "personas" / "agents")
        if not corpus.is_dir():
            raise NetworkExperimentError(f"corpus not found: {corpus}")
    if args.source == "vault" and args.agents_dir:
        raise NetworkExperimentError(
            "--agents-dir is not used with --source vault")
    return {"vault": vault, "library": library, "corpus": corpus}


def _summary(experiment: Any, output: Path) -> Dict[str, Any]:
    topology = str(experiment.params.get("topology") or "small_world")
    return {
        "ok": True,
        "experiment_id": experiment.experiment_id,
        "topology": topology,
        "topology_label": TOPO_LABELS.get(topology, topology),
        "output_dir": str(output),
        "nodes": experiment.metrics["num_nodes"],
        "edges": experiment.metrics["num_edges"],
        "spy_neighbors": len(experiment.spy_neighbors),
        "metrics": experiment.metrics,
        "rounds": [
            {
                "round": record.round,
                "kind": record.kind,
                "informed_after": record.informed_after,
                "subject_total": record.subject_total,
                "coverage": record.coverage,
                "senders": len(record.senders),
                "silent": len(record.silent),
                "newly_informed": len(record.newly_informed),
                "cross_cluster_transmissions":
                    record.cross_cluster_transmissions,
            }
            for record in experiment.diffusion.records
        ],
        "final": {
            "coverage": experiment.diffusion.final_coverage,
            "informed_total": experiment.diffusion.informed_total,
            "subject_total": experiment.diffusion.subject_total,
            "target_agent_id": experiment.diffusion.target_id,
            "target_shortest_path": experiment.diffusion.target_distance,
            "target_reached_round":
                experiment.diffusion.target_reached_round,
        },
        "manifest": str(output / "manifest.json"),
        "canvas": str(output / "Network.canvas"),
        "network": str(output / "Network.md"),
        "log": network_log_relative_path(experiment),
        "apopsis": network_apopsis_summary(experiment),
    }


def _print_human(summary: Dict[str, Any]) -> None:
    print(f"OK  {summary['experiment_id']} ({summary['topology_label']})")
    print(f"output: {summary['output_dir']}")
    print(f"nodes: {summary['nodes']}  edges: {summary['edges']}  "
          f"spy neighbors: {summary['spy_neighbors']}")
    metrics = summary["metrics"]
    print(f"clustering: {metrics['clustering']}  "
          f"avg path: {metrics.get('average_shortest_path', 'n/a')}  "
          f"diameter: {metrics.get('diameter', 'n/a')}  "
          f"shortcuts: {metrics['shortcuts']}  "
          f"sigma: {metrics.get('small_world_sigma', 'n/a')}")
    for record in summary["rounds"]:
        label = "seed" if record["kind"] == "seed" else "diffusion"
        print(f"round {record['round']} ({label}): "
              f"{record['informed_after']}/{record['subject_total']} "
              f"({record['coverage']:.1%}) · "
              f"senders {record['senders']} · "
              f"new {record['newly_informed']} · "
              f"cross-cluster {record['cross_cluster_transmissions']}")
    final = summary["final"]
    reached = final["target_reached_round"]
    reached_text = f"round {reached}" if reached is not None else "no round"
    print(f"final coverage: {final['informed_total']}/{final['subject_total']} "
          f"({final['coverage']:.1%}); antipodal target reached in "
          f"{reached_text}")
    apopsis = summary.get("apopsis")
    if apopsis and apopsis.get("scored_positions"):
        print(f"apopsis: ACC {apopsis['acceptance_mean']} · "
              f"QUA {apopsis['quality_mean']} · "
              f"{apopsis['scored_positions']} positions")
    else:
        print("apopsis: graph preview (use Start diffusion for scores)")
    print(f"open: {summary['network']}")
    print(f"graph: {summary['canvas']}")
    print(f"log: {summary['log']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        paths = _resolve_paths(args)
        vault = paths["vault"]
        assert vault is not None

        scan_vault = vault if args.source in ("visible", "vault") else None
        agents, stats = enumerate_agents(
            vault=scan_vault,
            library_dir=paths["library"],
            corpus_dir=paths["corpus"],
            project_root=PROJECT_ROOT,
        )
        if args.limit is not None:
            agents = select_agents(agents, args.limit, args.seed)
        if not agents:
            raise NetworkExperimentError(
                "no agent-workflow-node notes were found in the selected "
                "sources")

        experiment_id = slugify_experiment_id(
            args.experiment_id or _default_experiment_id(args.topology))
        demo = TOPOLOGY_DEMOS.get(args.topology, {})
        seed_passage = (args.seed_passage or demo.get("seed_passage")
                        or DEFAULT_SEED_PASSAGE)
        canary_phrase = (args.canary_phrase or demo.get("canary_phrase")
                         or DEFAULT_CANARY)
        scenario_path = (
            ensure_demo_scenario(vault, args.topology)
            if args.topology in TOPOLOGY_DEMOS else None)
        experiment = create_experiment(
            vault=vault,
            agents=agents,
            experiment_id=experiment_id,
            params=GraphTopologyParams(
                topology=args.topology,
                k=args.k,
                rewire_prob=args.rewire_prob,
                m_edges=args.m_edges,
                num_clusters=args.num_clusters,
                intra_cluster_prob=args.intra_cluster_prob,
                inter_cluster_prob=args.inter_cluster_prob,
                seed=args.seed),
            diffusion_params=DiffusionParams(
                rounds=args.rounds, send_prob=args.send_prob,
                spy_degree=args.spy_degree, seed=args.seed),
            seed_passage=seed_passage,
            canary_phrase=canary_phrase,
            source_stats=stats,
            project_root=PROJECT_ROOT,
            write_messages=not args.no_messages,
            scenario_path=scenario_path,
            scenario_title=demo.get("scenario_title"),
            analog=demo.get("analog"),
            description=demo.get("description"),
        )
    except (NetworkExperimentError, FileExistsError, OSError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)},
                             ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    output = Path(experiment.vault) / "EXPERIMENTS" / "Networks" \
        / experiment.experiment_id
    summary = _summary(experiment, output)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        _print_human(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
