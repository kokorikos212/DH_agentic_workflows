"""The iterative small-world network experiment, offline.

Each test builds a real temp vault of ``agent-workflow-node`` notes and drives
the same module and CLI the operator uses. No model or network is involved:
the diffusion rounds are seeded send decisions and template messages.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import networkx as nx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from tests.deliberation_stub import LoopbackServer  # noqa: E402
from talos_src.core.agent.deepthought import DeepThoughtConfig  # noqa: E402
from talos_src.core.agent.persona_prompt_compiler import (  # noqa: E402
    DELIBERATIVE_TIER,
)
from talos_src.core.agent.turn_budget import (  # noqa: E402
    TurnBudget,
    derive_max_tokens,
)
from talos_src.core.apopsis_bridge.local import (  # noqa: E402
    LocalApopsisEngine,
)
from talos_src.core.experiment.assertion import (  # noqa: E402
    ASSERTION_ENVELOPE_TOKENS,
    ASSERTION_SCHEMA,
    parse_reaction_assertion,
)
from talos_src.core.experiment.logbook import (  # noqa: E402
    list_logs,
    parse_log,
)
from talos_src.core.experiment.config import ExperimentConfig  # noqa: E402
from talos_src.core.experiment.network_live import (  # noqa: E402
    DEFAULT_NETWORK_SCHEME_NOTE,
    ensure_network_scheme,
    load_network_scheme,
    run_live_network,
)
from talos_src.core.rag.schemas import (  # noqa: E402
    RetrievalContext,
    RetrievedChunk,
)
from talos_src.core.rag.vector_store import agent_has_memory  # noqa: E402
from talos_src.core.experiment.network import (  # noqa: E402
    AgentRef,
    DiffusionParams,
    GraphTopologyParams,
    NetworkExperimentError,
    RandomAgentPicker,
    SPY_SYSTEM_PROMPT,
    SmallWorldParams,
    build_graph,
    build_small_world,
    create_experiment,
    create_topology_experiment,
    demo_graph_payload,
    enumerate_agents,
    list_network_experiments,
    list_topology_demos,
    load_network_graph,
    network_apopsis_payload,
    prepare_topology_experiment,
    run_diffusion,
    select_agents,
)
from talos_src.core.experiment.vault import load_scenario  # noqa: E402


def _agent_note(path: Path, agent_id: str, label: str,
                body: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        "type: agent-workflow-node\n"
        f"agent_id: {agent_id}\n"
        f"title: {label}\n"
        "model: default\n"
        "temperature: 0.3\n"
        "---\n\n"
        f"{body or f'You are {label}.'}\n",
        encoding="utf-8")


def _vault(tmp_path: Path, count: int = 12) -> Path:
    vault = tmp_path / "Verse" / "02.research_vault"
    for index in range(count):
        _agent_note(
            vault / "04_Workflows" / "cast" / f"agent_{index:02d}.md",
            f"agent_{index:02d}", f"Agent {index:02d}")
    return vault


def _agents(vault: Path):
    agents, stats = enumerate_agents(vault=vault, project_root=PROJECT_ROOT)
    return agents, stats


def _scheme_note(vault: Path) -> Path:
    path = vault / "EXPERIMENTS" / "Schemas" / "duet_scheme.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Test diffusion scheme\n\n"
        "| Turn | Persona | Dialectical Move | Target Concept | "
        "Primary Ontology Link |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 1 | agent_00 | Opening | the proposal | ibis:Position |\n"
        "| 2 | agent_01 | Response | the cost | ibis:respondsTo |\n"
        "| 3 | agent_02 | Closing | the remedy | ibis:Position |\n",
        encoding="utf-8")
    return path


def _one_edge_live_plan(tmp_path: Path, experiment_id: str):
    """A line graph whose seed round has exactly one receiver turn."""
    vault = _vault(tmp_path, count=3)
    _scheme_note(vault)
    prepared = prepare_topology_experiment(
        vault=vault,
        topology="line",
        num_agents=3,
        seed=42,
        rounds=1,
        send_prob=0.0,
        spy_degree=1,
        seed_passage="We must fund the retrofits.",
        canary_phrase="CANARY",
        experiment_id=experiment_id,
        params=GraphTopologyParams(topology="line", seed=42),
        project_root=PROJECT_ROOT,
    )
    scheme, scheme_path = load_network_scheme(
        vault, "EXPERIMENTS/Schemas/duet_scheme.md")
    return vault, prepared, scheme, scheme_path


def _loopback_env(monkeypatch, tmp_path, stub):
    """Point the real provider seam at the loopback server."""
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
    monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")
    # These tests do not seed a real archive; disabling retrieval keeps the
    # embedding model and Qdrant out of the unit path.
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")


def test_enumerate_overlays_library_and_excludes_the_spy(tmp_path):
    vault = _vault(tmp_path, count=4)
    library = tmp_path / "library"
    _agent_note(library / "agent_00" / "agent.md", "agent_00",
                "Library Agent Zero", "Canonical prompt wins.")
    _agent_note(library / "extra_agent" / "agent.md", "extra_agent",
                "Extra Agent")
    _agent_note(vault / "EXPERIMENTS" / "Personas" / "the_spy.md",
                "the_spy", "The Spy")

    agents, stats = enumerate_agents(
        vault=vault, library_dir=library, project_root=PROJECT_ROOT)
    by_id = {agent.agent_id: agent for agent in agents}

    assert len(agents) == 5
    assert "the_spy" not in by_id
    assert by_id["agent_00"].source == "library"
    assert by_id["agent_00"].label == "Library Agent Zero"
    assert by_id["extra_agent"].source == "library"
    assert stats["duplicates"] == 1


def test_picker_is_seeded_exhaustive_and_resettable():
    agents = [
        type("A", (), {"agent_id": f"a{i}", "label": f"A{i}"})()
        for i in range(20)
    ]
    first = RandomAgentPicker(agents, seed=11)
    second = RandomAgentPicker(agents, seed=11)
    order_one = [first.pick().agent_id for _ in range(20)]
    order_two = [second.pick().agent_id for _ in range(20)]

    assert order_one == order_two
    assert sorted(order_one) == sorted(agent.agent_id for agent in agents)
    with pytest.raises(NetworkExperimentError):
        first.pick()

    first.reset()
    assert [first.pick().agent_id for _ in range(20)] == order_one

    different = RandomAgentPicker(agents, seed=12)
    assert [different.pick().agent_id for _ in range(20)] != order_one


def test_select_agents_is_seeded_and_keeps_roster_order(tmp_path):
    vault = _vault(tmp_path, count=12)
    agents, _ = _agents(vault)
    picked = select_agents(agents, 6, seed=5)
    again = select_agents(agents, 6, seed=5)

    assert [agent.agent_id for agent in picked] == [
        agent.agent_id for agent in again]
    assert len(picked) == 6
    assert [agent.agent_id for agent in picked] == sorted(
        agent.agent_id for agent in picked)


def test_topology_demo_samples_only_eligible_agents_when_enough(tmp_path):
    vault = _vault(tmp_path, count=12)
    eligible = [f"agent_{index:02d}" for index in range(6)]

    prepared = prepare_topology_experiment(
        vault=vault,
        topology="line",
        num_agents=6,
        seed=42,
        rounds=1,
        send_prob=0.5,
        spy_degree=1,
        seed_passage="Seed.",
        canary_phrase="canary",
        experiment_id="eligible-ready",
        params=GraphTopologyParams(topology="line", seed=42),
        project_root=PROJECT_ROOT,
        live_passages=True,
        eligible_agent_ids=eligible,
    )

    assert {agent.agent_id for agent in prepared.agents} == set(eligible)
    # The six eligible subjects plus the control spy.
    assert prepared.build.graph.number_of_nodes() == 7

    # A subset too small to fill the roster falls back to the full roster
    # instead of silently shrinking the demonstration.
    fallback = prepare_topology_experiment(
        vault=vault,
        topology="line",
        num_agents=6,
        seed=42,
        rounds=1,
        send_prob=0.5,
        spy_degree=1,
        seed_passage="Seed.",
        canary_phrase="canary",
        experiment_id="eligible-fallback",
        params=GraphTopologyParams(topology="line", seed=42),
        project_root=PROJECT_ROOT,
        live_passages=True,
        eligible_agent_ids=eligible[:3],
    )
    picked = {agent.agent_id for agent in fallback.agents}
    assert len(picked) == 6
    assert not picked <= set(eligible[:3])


def test_demo_graph_payload_uses_the_eligible_roster_when_enough(tmp_path):
    vault = _vault(tmp_path, count=12)
    eligible = [f"agent_{index:02d}" for index in range(10)]

    payload = demo_graph_payload(
        vault, "line", project_root=PROJECT_ROOT,
        eligible_agent_ids=eligible)

    participants = {
        node["id"] for node in payload["nodes"]
        if node["id"] != "the_spy"
    }
    assert participants == set(eligible)


def test_agent_has_memory_uses_a_stance_archive_without_opening_the_store(
        tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    stance = (tmp_path / "data" / "users" / "alice" / "agents"
              / "agent_00" / "rag" / "stances")
    stance.mkdir(parents=True)
    archive = stance / "parliament-plenary.json"

    archive.write_text("[]", encoding="utf-8")
    assert agent_has_memory("alice", "agent_00") is False
    archive.write_text('[{"chunk_id": "c01"}]', encoding="utf-8")
    assert agent_has_memory("alice", "agent_00") is True


def test_iterative_builder_attaches_every_agent_in_pick_order(tmp_path):
    vault = _vault(tmp_path, count=30)
    agents, _ = _agents(vault)
    picker = RandomAgentPicker(agents, seed=99)

    result = build_small_world(
        agents, SmallWorldParams(k=4, rewire_prob=0.2, seed=99),
        picker=picker)

    assert len(result.attachment_order) == 30
    assert set(result.attachment_order) == {
        agent.agent_id for agent in agents}
    assert [agent.agent_id for agent in picker.order] == list(
        result.attachment_order)
    assert nx.is_connected(result.graph)
    assert result.graph.number_of_nodes() == 30
    assert result.effective_k == 4
    assert result.shortcut_edges
    assert result.attempts >= 1


def test_zero_rewiring_is_a_ring_lattice(tmp_path):
    vault = _vault(tmp_path, count=20)
    agents, _ = _agents(vault)

    result = build_small_world(
        agents, SmallWorldParams(k=4, rewire_prob=0.0, seed=3))

    assert nx.is_connected(result.graph)
    assert not result.shortcut_edges
    assert result.graph.number_of_edges() == 20 * 2
    assert all(degree == 4 for _, degree in result.graph.degree())


def test_diffusion_round_zero_seeds_only_the_spy_neighbors():
    graph = nx.relabel_nodes(
        nx.cycle_graph(8), {index: str(index) for index in range(8)})
    graph.add_edge("spy", "0")
    graph.add_edge("spy", "4")
    labels = {node: str(node) for node in graph.nodes}
    clusters = {node: (1 if node in ("0", "1", "2", "3") else 2)
                for node in graph.nodes if node != "spy"}
    clusters["spy"] = "control"

    result = run_diffusion(
        graph, spy_id="spy", seed_passage="The seed.",
        canary_phrase="canary", params=DiffusionParams(
            rounds=3, send_prob=0.0, spy_degree=2, seed=1),
        cluster_of=clusters, labels=labels)

    seed_round = result.records[0]
    assert seed_round.round == 0
    assert seed_round.kind == "seed"
    assert seed_round.newly_informed == ("0", "4")
    assert result.informed_round["spy"] == 0
    assert result.informed_round["0"] == 0
    assert result.informed_round["4"] == 0
    assert "1" not in result.informed_round
    assert result.records[1].senders == ()
    assert result.final_coverage == pytest.approx(2 / 8)


def test_diffusion_is_deterministic_and_respects_send_probability():
    graph = nx.relabel_nodes(
        nx.path_graph(10), {index: str(index) for index in range(10)})
    graph.add_edge("spy", "0")
    labels = {node: str(node) for node in graph.nodes}
    clusters = {node: 1 for node in graph.nodes if node != "spy"}
    clusters["spy"] = "control"

    kwargs = dict(
        spy_id="spy", seed_passage="The seed.", canary_phrase="canary",
        params=DiffusionParams(rounds=3, send_prob=1.0, spy_degree=1,
                               seed=8),
        cluster_of=clusters, labels=labels)
    first = run_diffusion(graph, **kwargs)
    second = run_diffusion(graph, **kwargs)

    assert [record.informed_after for record in first.records] == [
        record.informed_after for record in second.records]
    assert [record.senders for record in first.records] == [
        record.senders for record in second.records]
    assert first.messages == second.messages
    assert first.records[1].newly_informed == ("1",)
    assert first.records[2].newly_informed == ("2",)
    assert first.records[3].newly_informed == ("3",)
    assert "0" in first.records[1].senders
    assert first.informed_round["3"] == 3

    silent = run_diffusion(
        graph, spy_id="spy", seed_passage="The seed.",
        canary_phrase="canary",
        params=DiffusionParams(rounds=3, send_prob=0.0, spy_degree=1,
                               seed=8),
        cluster_of=clusters, labels=labels)
    assert all(record.senders == () for record in silent.records[1:])
    assert silent.final_coverage == pytest.approx(1 / 10)


def test_edge_turns_are_receiver_reactions_and_never_target_the_spy():
    graph = nx.relabel_nodes(
        nx.path_graph(10), {index: str(index) for index in range(10)})
    graph.add_edge("spy", "0")
    labels = {node: str(node) for node in graph.nodes}
    clusters = {node: 1 for node in graph.nodes if node != "spy"}
    clusters["spy"] = "control"
    calls: list[dict] = []

    def edge_turn(**kwargs):
        calls.append(dict(kwargs))
        return {
            "text": f"reaction-{len(calls)}: a distinct persona argument.",
            "rag": {
                "used": bool(len(calls) % 2),
                "reason": "retrieved" if len(calls) % 2 else "no-memory",
                "chunk_ids": ["chunk-1"] if len(calls) % 2 else [],
                "elapsed_ms": 4,
                "token_capital": 900,
                "query": kwargs["incoming"],
            },
            "cognitive_mode": (
                "SYSTEM_2" if len(calls) % 2 else "SYSTEM_1"),
            "duration_ms": 12.5,
        }

    result = run_diffusion(
        graph, spy_id="spy", seed_passage="The seed.",
        canary_phrase="canary", params=DiffusionParams(
            rounds=3, send_prob=1.0, spy_degree=1, seed=8),
        cluster_of=clusters, labels=labels, edge_turn=edge_turn)

    assert len(calls) == len(result.messages)
    assert len(calls) > 4
    assert calls[0]["recipient"] == "0"
    assert calls[0]["incoming"] == "The seed."
    assert all(
        call["recipient"] != "spy"
        for call in calls if call["round_number"] > 0)
    assert {"1", "2", "3"} <= {call["recipient"] for call in calls}
    assert all(call["incoming"] for call in calls)
    assert all(
        message["speaker"] == message["recipient"]
        for message in result.messages)
    assert all(
        message["text"].startswith("reaction-")
        for message in result.messages)
    assert all(message["incoming_text"] for message in result.messages)
    assert all(message["rag"] for message in result.messages)
    assert all(message["cognitive_mode"] for message in result.messages)
    relay = (
        "I heard this and I am passing it on",
        "Hold on to the phrase",
        "Have you seen this?",
        "This matters:",
    )
    assert not any(
        phrase in message["text"]
        for message in result.messages for phrase in relay)


def test_end_to_end_writes_notes_canvas_manifest_and_spy(tmp_path):
    vault = _vault(tmp_path, count=12)
    agents, stats = _agents(vault)

    experiment = create_experiment(
        vault=vault,
        agents=agents,
        experiment_id="sw-test",
        params=SmallWorldParams(k=4, rewire_prob=0.2, seed=7),
        diffusion_params=DiffusionParams(
            rounds=3, send_prob=0.5, spy_degree=3, seed=7),
        seed_passage="The seed passage.",
        canary_phrase="the canary",
        source_stats=stats,
        project_root=PROJECT_ROOT,
    )

    output = vault / "EXPERIMENTS" / "Networks" / "sw-test"
    for name in ("Network.md", "Network.canvas", "Agents.md",
                 "manifest.json", "messages.jsonl", "Spy.md"):
        assert (output / name).is_file(), name
    for agent in agents:
        assert (output / "Agents" / f"{agent.agent_id}.md").is_file()

    spy_note = vault / "EXPERIMENTS" / "Personas" / "the_spy.md"
    assert spy_note.is_file()
    assert "type: agent-workflow-node" in spy_note.read_text()

    note = (output / "Agents" / "agent_00.md").read_text()
    assert "type: experiment-network-node" in note
    assert "[[EXPERIMENTS/Networks/sw-test/Agents/" in note

    canvas = json.loads((output / "Network.canvas").read_text())
    assert len(canvas["nodes"]) == len(agents) + 2  # spy + legend
    assert len(canvas["edges"]) == (
        experiment.build.graph.number_of_edges())
    assert any(edge.get("label") == "seed"
               for edge in canvas["edges"])

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["experiment_id"] == "sw-test"
    assert len(manifest["nodes"]) == 12
    assert len(manifest["attachment_order"]) == 12
    assert manifest["spy"]["degree"] == 3
    assert manifest["rounds"][0]["kind"] == "seed"
    assert manifest["final"]["coverage"] == pytest.approx(
        experiment.diffusion.final_coverage)
    assert manifest["artifacts"]["messages"] == "messages.jsonl"

    with pytest.raises(FileExistsError):
        create_experiment(
            vault=vault, agents=agents, experiment_id="sw-test",
            params=SmallWorldParams(k=4, rewire_prob=0.2, seed=7),
            diffusion_params=DiffusionParams(
                rounds=3, send_prob=0.5, spy_degree=3, seed=7),
            seed_passage="The seed passage.", canary_phrase="the canary",
            source_stats=stats, project_root=PROJECT_ROOT)


def test_cli_writes_a_run_and_reports_json(tmp_path):
    vault = _vault(tmp_path, count=10)
    script = PROJECT_ROOT / "scripts" / "small_world_experiment.py"

    result = subprocess.run(
        [sys.executable, str(script), "--vault", str(vault),
         "--source", "vault", "--limit", "8", "--experiment-id",
         "cli-test", "--json"],
        capture_output=True, text=True, cwd=str(PROJECT_ROOT))

    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["ok"] is True
    assert summary["experiment_id"] == "cli-test"
    assert summary["nodes"] == 8
    assert (Path(summary["output_dir"]) / "Network.canvas").is_file()
    assert (vault / "EXPERIMENTS" / "Personas" / "the_spy.md").is_file()


def test_network_list_and_rdf_graph_projection(tmp_path):
    vault = _vault(tmp_path, count=12)
    agents, stats = _agents(vault)
    experiment = create_experiment(
        vault=vault, agents=agents, experiment_id="sw-test",
        params=SmallWorldParams(k=4, rewire_prob=0.2, seed=7),
        diffusion_params=DiffusionParams(
            rounds=2, send_prob=0.5, spy_degree=3, seed=7),
        seed_passage="The seed passage.", canary_phrase="the canary",
        source_stats=stats, project_root=PROJECT_ROOT)

    rows = list_network_experiments(vault)
    assert len(rows) == 1
    row = rows[0]
    assert row["experiment_id"] == "sw-test"
    assert row["path"] == "EXPERIMENTS/Networks/sw-test"
    assert row["canvas_path"] == (
        "EXPERIMENTS/Networks/sw-test/Network.canvas")
    assert row["nodes"] == 12
    assert row["edges"] == experiment.metrics["num_edges"]
    assert row["clusters"] == len(experiment.cluster_members)
    assert row["rounds"] == 2
    assert row["final_coverage"] == pytest.approx(
        experiment.diffusion.final_coverage)
    assert isinstance(row["generated_at"], str)

    payload = load_network_graph(vault, "sw-test")
    assert payload["ok"] is True
    assert len(payload["nodes"]) == 13          # subjects + the spy
    assert len(payload["edges"]) == (
        experiment.build.graph.number_of_edges())
    assert all(edge["label"] == "linkedTo" for edge in payload["edges"])
    assert all(edge["arrows"] == "to" for edge in payload["edges"])
    spy = next(node for node in payload["nodes"]
               if node["id"] == "the_spy")
    assert spy["color"] == "#EF4444"
    assert payload["network"]["experiment_id"] == "sw-test"
    assert payload["network"]["clusters"] == len(
        experiment.cluster_members)
    assert payload["network"]["rounds"] == 2
    assert payload["network"]["final_coverage"] == pytest.approx(
        experiment.diffusion.final_coverage)
    assert payload["network"]["legend"]

    with pytest.raises(NetworkExperimentError):
        load_network_graph(vault, "../outside")
    with pytest.raises(NetworkExperimentError):
        load_network_graph(vault, "missing-run")


@pytest.mark.parametrize("topology,kwargs", [
    ("line", {}),
    ("small_world", {"k": 4, "rewire_prob": 0.15}),
    ("scale_free", {"m_edges": 2}),
    ("modular", {"num_clusters": 2, "intra_cluster_prob": 0.75,
                 "inter_cluster_prob": 0.05}),
])
def test_each_topology_builds_a_connected_graph(tmp_path, topology, kwargs):
    vault = _vault(tmp_path, count=20)
    agents, _ = _agents(vault)

    result = build_graph(
        agents, GraphTopologyParams(topology=topology, seed=42, **kwargs))

    assert nx.is_connected(result.graph)
    assert result.topology == topology
    assert result.graph.number_of_nodes() == 20
    if topology == "line":
        assert result.graph.number_of_edges() == 19
        assert result.shortcut_edges == ()
    if topology == "modular":
        assert result.blocks is not None
        assert set(result.blocks.values()) == {0, 1}
        assert result.shortcut_edges


def test_topology_demos_ensure_scenarios_and_preview_payloads(tmp_path):
    vault = _vault(tmp_path, count=20)

    demos = list_topology_demos(vault)

    assert [demo["topology"] for demo in demos] == [
        "complete", "line", "small_world", "scale_free", "modular"]
    for demo in demos:
        assert (vault / demo["scenario_path"]).is_file()
        payload = demo_graph_payload(
            vault, demo["topology"], project_root=PROJECT_ROOT)
        assert payload["ok"] is True
        assert payload["network"]["kind"] == "preview"
        assert payload["network"]["defaults"]["topology"] == demo["topology"]
        assert payload["network"]["defaults"]["scheme"] == (
            "EXPERIMENTS/Schemas/duet_scheme.md")
        assert len(payload["nodes"]) == demo["num_agents"] + 1
        assert payload["network"]["scenario_path"] == demo["scenario_path"]
        assert payload["network"]["topology_label"]


def test_create_topology_experiment_writes_a_run_and_scenario(tmp_path):
    vault = _vault(tmp_path, count=20)

    experiment = create_topology_experiment(
        vault=vault,
        topology="line",
        num_agents=10,
        seed=42,
        rounds=8,
        send_prob=0.5,
        spy_degree=1,
        seed_passage="Seed.",
        canary_phrase="canary",
        experiment_id="line-test",
        params=GraphTopologyParams(topology="line", seed=42),
        project_root=PROJECT_ROOT,
    )

    output = vault / "EXPERIMENTS" / "Networks" / "line-test"
    assert (output / "Network.md").is_file()
    assert (output / "Network.canvas").is_file()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["topology"] == "line"
    assert manifest["scenario_path"] == experiment.scenario_path
    assert experiment.params["topology"] == "line"
    assert experiment.metrics["num_nodes"] == 10
    assert (vault / experiment.scenario_path).is_file()

    # This synchronous builder is a graph preview: the artifacts exist and
    # say so, but no empty template claim is presented as a scored position.
    for name in ("apopsis_payload.json", "scores.json",
                 "apopsis_receipt.json", "apopsis_snapshot.json"):
        assert (output / name).is_file(), name
    snapshot = json.loads((output / "apopsis_snapshot.json").read_text())
    assert snapshot["scored_positions"] == 0
    assert snapshot["positions"] == []
    assert snapshot["aspect_breakdown"] == {}
    assert snapshot["artifacts"]["scores"].endswith("scores.json")
    assert "graph preview" in " ".join(snapshot["warnings"]).lower()

    # The diffusion is logged in the standard experiment-log shape, with the
    # Apopsis snapshot recorded in the frontmatter so the studio can render
    # the aspect table when the log is selected.
    logs = list_logs(vault)
    assert len(logs) == 1
    assert logs[0].run_count == 1
    assert logs[0].last_status == "complete"
    log_text = (vault / logs[0].path).read_text()
    assert "experiment_id: line-test" in log_text
    assert "apopsis_snapshot:" in log_text
    assert "Graph preview only" in log_text
    # The scenario topic and the Spy's canonical prompt open the log, before
    # the run's own metadata.
    topic = load_scenario(vault, experiment.scenario_path).topic
    assert "## Scenario topic" in log_text
    assert f"> {topic.splitlines()[0]}" in log_text
    assert "## Spy prompt" in log_text
    assert f"> {SPY_SYSTEM_PROMPT.splitlines()[0]}" in log_text
    assert (log_text.index("## Scenario topic")
            < log_text.index("## Spy prompt")
            < log_text.index("## Run ·"))
    parsed = parse_log(vault / logs[0].path, vault)
    assert parsed.runs[0].status == "complete"
    assert parsed.runs[0].turns == ()


def test_ensure_network_scheme_creates_only_the_missing_default(tmp_path):
    vault = _vault(tmp_path, count=4)
    path = vault / "EXPERIMENTS" / "Schemas" / "duet_scheme.md"
    assert not path.exists()

    scheme, relative = ensure_network_scheme(
        vault, "EXPERIMENTS/Schemas/duet_scheme.md")
    assert path.is_file()
    assert path.read_text() == DEFAULT_NETWORK_SCHEME_NOTE
    assert relative == "EXPERIMENTS/Schemas/duet_scheme.md"
    assert len(scheme.turns) == 3
    assert scheme.turns[0].move.startswith("Opening")

    # An existing note is the author's, even when it is not parseable.
    path.write_text("authored, not a scheme", encoding="utf-8")
    with pytest.raises(NetworkExperimentError):
        ensure_network_scheme(vault, "EXPERIMENTS/Schemas/duet_scheme.md")
    assert path.read_text() == "authored, not a scheme"

    with pytest.raises(NetworkExperimentError):
        ensure_network_scheme(
            vault, "EXPERIMENTS/Schemas/some_other_scheme.md")


def test_live_diffusion_uses_provider_calls_and_streams_live_apopsis(
        tmp_path, monkeypatch):
    vault = _vault(tmp_path, count=8)
    _scheme_note(vault)
    with LoopbackServer() as stub:
        _loopback_env(monkeypatch, tmp_path, stub)
        stub.state.active_delay = 0.02
        stub.state.active_reply = lambda prompt, n: (
            f"Live passage {n}: the proposal matters. CANARY.")
        prepared = prepare_topology_experiment(
            vault=vault,
            topology="line",
            num_agents=6,
            seed=42,
            rounds=2,
            send_prob=1.0,
            spy_degree=1,
            seed_passage="We must fund the retrofits.",
            canary_phrase="CANARY",
            experiment_id="live-test",
            params=GraphTopologyParams(topology="line", seed=42),
            project_root=PROJECT_ROOT,
        )
        scheme, scheme_path = load_network_scheme(
            vault, "EXPERIMENTS/Schemas/duet_scheme.md")
        events: list[dict] = []
        started = time.monotonic()
        final = run_live_network(
            prepared=prepared,
            user_id="alice",
            scheme=scheme,
            scheme_path=scheme_path,
            max_chars=400,
            live_apopsis=True,
            push=events.append,
        )
        elapsed = time.monotonic() - started

    kinds = [event["type"] for event in events]
    assert kinds[0] == "start"
    assert "turn_start" in kinds
    assert "turn" in kinds
    assert "apopsis" in kinds
    assert final["ok"] is True
    assert final["status"] == "completed"
    assert final["experiment_id"] == "live-test"
    assert final["turns_completed"] == len(
        [event for event in events if event["type"] == "turn"])
    assert final["summary"]["provider_calls"] == len(stub.state.requests)
    assert final["summary"]["provider_calls"] > 0
    assert final["apopsis"]["scored_positions"] > 0
    # Every reaction is the provider's text, authored by the receiver.
    turns = [event["turn"] for event in events if event["type"] == "turn"]
    assert turns
    assert all(turn["reply"].startswith("Live passage") for turn in turns)
    assert all(turn["speaker"] != "the_spy" for turn in turns)
    assert all(turn["agent_id"] != "the_spy" for turn in turns)
    assert all(turn["incoming_text"] for turn in turns)
    turn_events = [event for event in events if event["type"] == "turn"]
    assert all("rag" in event for event in turn_events)
    assert all("cognitive_mode" in event for event in turn_events)
    # Every clean turn uses the derived cap and carries a real finish signal.
    expected_tokens = TurnBudget.for_chars(
        400,
        max_tokens=(
            derive_max_tokens(400) + ASSERTION_ENVELOPE_TOKENS)).max_tokens
    assert all(turn["max_tokens"] == expected_tokens for turn in turns)
    # DeepThought's provider cap covers the private trace as well as the
    # visible claim; the turn contract itself stays on expected_tokens.
    request_tokens = max(
        expected_tokens,
        DeepThoughtConfig.from_tier(DELIBERATIVE_TIER).max_tokens)
    assert all(turn["truncated"] is False for turn in turns)
    assert all(turn["repair"] == "" for turn in turns)
    assert all(turn["finish_reason"] == "stop" for turn in turns)
    # The stub returns prose, so every turn is a visible neutral fallback.
    assert final["summary"]["structured_assertions"] == 0
    assert final["summary"]["assertion_fallbacks"] == len(turns)
    assert all(
        request["max_tokens"] == request_tokens
        for request in stub.state.requests)
    # The stream really waited for the provider.
    assert elapsed >= 0.02 * final["summary"]["provider_calls"]
    apopsis_events = [
        event for event in events if event["type"] == "apopsis"]
    assert apopsis_events
    snapshot = apopsis_events[-1]["snapshot"]
    assert snapshot["total_turns"] == len(turns)
    assert snapshot["voted_turns"] == snapshot["scored_positions"]
    assert 0 < snapshot["voted_turns"] <= len(turns)
    assert snapshot["positions"]
    assert snapshot["acceptance_mean"] is not None
    unvoted = [
        position for position in snapshot["positions"]
        if position["status"] == "unvoted"]
    assert unvoted
    assert all(
        position["acceptance"] is None and position["quality"] is None
        for position in unvoted)

    output = vault / "EXPERIMENTS" / "Networks" / "live-test"
    assert (output / "apopsis_snapshot.json").is_file()
    assert (output / "scores.json").is_file()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["passages"] == "provider"
    messages = [
        json.loads(line)
        for line in (output / "messages.jsonl").read_text().splitlines()
        if line
    ]
    assert messages
    assert all(message["speaker"] != "the_spy" for message in messages)
    assert all(
        message["recipient"] != "the_spy"
        for message in messages
        if int(message["round"]) > 0)
    assert all(message.get("rag") for message in messages)
    relay = (
        "I heard this and I am passing it on",
        "Hold on to the phrase",
        "Have you seen this?",
        "This matters:",
    )
    assert not any(
        phrase in message["text"]
        for message in messages for phrase in relay)
    log_path = vault / final["log_path"]
    assert log_path.is_file()
    log_text = log_path.read_text()
    assert "Live passage" in log_text
    assert "pairwise receiver reactions" in log_text
    assert "I heard this and I am passing it on" not in log_text


def test_live_assertions_drive_semantic_apopsis_scores(
        tmp_path, monkeypatch):
    vault = _vault(tmp_path, count=6)
    _scheme_note(vault)

    def structured_reply(prompt, n):
        if n % 2 == 0:
            return json.dumps({
                "claim": f"Support {n}: the proposal matters. CANARY.",
                "relation": "aif:supports",
                "evidence_ids": [],
            })
        return json.dumps({
            "claim": f"Rebuttal {n}: the cost estimate is insufficient. CANARY.",
            "relation": "ibis:rebuts",
            "aspect": "insufficient",
            "evidence_ids": [],
        })

    with LoopbackServer() as stub:
        _loopback_env(monkeypatch, tmp_path, stub)
        stub.state.active_reply = structured_reply
        prepared = prepare_topology_experiment(
            vault=vault,
            topology="line",
            num_agents=6,
            seed=42,
            rounds=2,
            send_prob=1.0,
            spy_degree=1,
            seed_passage="We must fund the retrofits.",
            canary_phrase="CANARY",
            experiment_id="assertion-live",
            params=GraphTopologyParams(topology="line", seed=42),
            project_root=PROJECT_ROOT,
        )
        scheme, scheme_path = load_network_scheme(
            vault, "EXPERIMENTS/Schemas/duet_scheme.md")
        events: list[dict] = []
        final = run_live_network(
            prepared=prepared,
            user_id="alice",
            scheme=scheme,
            scheme_path=scheme_path,
            max_chars=400,
            live_apopsis=True,
            push=events.append,
        )

    assert final["ok"] is True, final
    turns = [event["turn"] for event in events if event["type"] == "turn"]
    assert turns
    assert all(turn["assertion"]["structured"] for turn in turns)
    assert final["summary"]["structured_assertions"] == len(turns)
    assert final["summary"]["assertion_fallbacks"] == 0
    assert {turn["relation"] for turn in turns} == {
        "aif:supports", "ibis:rebuts"}
    assert any(turn["aspect"] == "insufficient" for turn in turns)
    assert all("{" not in turn["reply"] for turn in turns)

    snapshot = [event for event in events if event["type"] == "apopsis"][-1][
        "snapshot"]
    assert snapshot["total_turns"] == len(turns)
    assert snapshot["voted_turns"] == snapshot["scored_positions"]
    assert 0 < snapshot["voted_turns"] <= len(turns)
    mappings = {argument["mapping"] for argument in snapshot["arguments"]}
    assert {"supports", "objectsTo"} <= mappings
    assert any(
        argument["aspect"] == "insufficient"
        for argument in snapshot["arguments"])
    votes = snapshot["votes"]
    assert any(
        vote["vote"] == "reject" and vote["aspect"] == "insufficient"
        for vote in votes)
    assert any(vote["vote"] == "accept" for vote in votes)
    assert snapshot["aspect_breakdown"]["insufficient"]["attacks"] >= 1
    assert snapshot["aspect_breakdown"]["insufficient"]["reject"] >= 1
    attacked = [
        position for position in snapshot["positions"]
        if position.get("aspects")
        and position["aspects"]["insufficient"]["dlg"] < 0.5
    ]
    assert attacked

    output = vault / "EXPERIMENTS" / "Networks" / "assertion-live"
    messages = [
        json.loads(line)
        for line in (output / "messages.jsonl").read_text().splitlines()
        if line
    ]
    assert messages
    assert all(message["assertion"]["structured"] for message in messages)
    assert all(message["relation"] for message in messages)
    log_text = (vault / final["log_path"]).read_text()
    assert "Assertion · `aif:supports`" in log_text
    assert ("Assertion · `ibis:rebuts` · stance conflict · "
            "aspect `insufficient`") in log_text


def _assertion_marker(structured=True, warnings=()):
    return {
        "schema": ASSERTION_SCHEMA,
        "structured": structured,
        "fallback": not structured,
        "warnings": list(warnings),
    }


def _assertion_message(
    *, index_sender, index_recipient, round_number, kind, text,
    relation, aspect=None, stance="neutral", structured=True,
):
    return {
        "round": round_number,
        "sender": index_sender,
        "recipient": index_recipient,
        "speaker": (
            index_recipient
            if kind in ("reaction", "seed_reaction") else index_sender),
        "sender_label": index_sender,
        "recipient_label": index_recipient,
        "kind": kind,
        "text": text,
        "incoming_text": "incoming",
        "relation": relation,
        "aspect": aspect,
        "stance": stance,
        "assertion": _assertion_marker(structured=structured),
        "evidence_ids": [],
        "rejected_evidence_ids": [],
        "duration_ms": 1.0,
        "rag": {},
    }


def test_network_payload_compiles_assertions_into_arguments_and_votes():
    agents = [
        AgentRef("a", "Agent A", "vault", "a.md"),
        AgentRef("b", "Agent B", "vault", "b.md"),
    ]
    spy = AgentRef("the_spy", "The Spy", "control", "spy.md")
    messages = [
        _assertion_message(
            index_sender="the_spy", index_recipient="a", round_number=0,
            kind="seed_reaction", text="I accept the seed.",
            relation="aif:supports", stance="support"),
        _assertion_message(
            index_sender="a", index_recipient="b", round_number=1,
            kind="reaction", text="The estimate is insufficient.",
            relation="ibis:rebuts", aspect="insufficient", stance="conflict"),
    ]

    payload = network_apopsis_payload(
        run_id="assertions-1",
        issue_label="The seed",
        agents=agents,
        spy=spy,
        messages=messages,
        sent_rounds={"a": (0, 1), "b": ()},
    )

    positions = {position["turn_index"]: position
                 for position in payload["positions"]}
    assert positions[1]["relation"] == "aif:supports"
    assert positions[1]["stance"] == "support"
    assert positions[2]["relation"] == "ibis:rebuts"
    assert positions[2]["stance"] == "conflict"

    arguments = {argument["turn_index"]: argument
                 for argument in payload["arguments"]}
    assert arguments[1]["mapping"] == "supports"
    assert arguments[1]["source_relation"] == "aif:supports"
    assert arguments[2]["mapping"] == "objectsTo"
    assert arguments[2]["aspect"] == "insufficient"
    assert arguments[2]["to"] == arguments[1]["from_position"]

    # The receiver's stance is a vote on the claim it answered, and it also
    # applies to that claim's outgoing argument -- not to its own reaction.
    assert len(payload["votes"]) == 1
    vote = payload["votes"][0]
    assert vote["turn_index"] == 1
    assert vote["agent_id"] == "b"
    assert vote["vote"] == "reject"
    assert vote["stance"] == "conflict"
    assert vote["aspect"] == "insufficient"
    assert vote["argument_keys"] == [arguments[1]["key"]]

    analysis = LocalApopsisEngine().score(payload)
    scored = {row["turn_index"]: row for row in analysis["positions"]}
    assert scored[1]["aspects"]["insufficient"]["dlg"] < 0.5
    assert scored[2]["status"] == "unvoted"
    assert scored[2]["vote_count"] == 0
    assert scored[2]["acceptance"] is None
    assert scored[2]["quality"] is None
    assert scored[2]["aspects"] is None
    assert analysis["aspect_breakdown"]["insufficient"]["attacks"] == 1
    # The canonical vote names its position and that position's outgoing
    # argument, but the breakdown counts it once -- not twice.
    assert analysis["aspect_breakdown"]["insufficient"]["reject"] == 1
    assert analysis["aspect_breakdown"]["unscoped"]["supports"] == 1


def test_network_payload_marks_a_prose_reaction_as_a_neutral_fallback():
    agents = [AgentRef("a", "Agent A", "vault", "a.md")]
    spy = AgentRef("the_spy", "The Spy", "control", "spy.md")
    message = _assertion_message(
        index_sender="the_spy", index_recipient="a", round_number=0,
        kind="seed_reaction", text="A prose reaction.",
        relation="ibis:respondsTo", stance="neutral", structured=False)
    message["assertion"]["warnings"] = [
        "reaction is not a JSON assertion; the relation defaulted to "
        "ibis:respondsTo"]

    payload = network_apopsis_payload(
        run_id="assertions-2", issue_label="The seed", agents=agents,
        spy=spy, messages=[message], sent_rounds={})

    assert payload["positions"][0]["assertion_fallback"] is True
    assert payload["arguments"][0]["mapping"] == "respondsTo"
    assert payload["votes"] == []
    assert any(
        "defaulted to ibis:respondsTo" in warning
        for warning in payload["warnings"])


def test_network_payload_without_assertions_keeps_the_legacy_vote():
    agents = [AgentRef("a", "Agent A", "vault", "a.md")]
    spy = AgentRef("the_spy", "The Spy", "control", "spy.md")
    message = _assertion_message(
        index_sender="the_spy", index_recipient="a", round_number=0,
        kind="seed_reaction", text="A legacy reaction.",
        relation="ibis:respondsTo")
    message.pop("assertion")
    message.pop("relation")
    message.pop("stance")
    message.pop("aspect")

    payload = network_apopsis_payload(
        run_id="assertions-3", issue_label="The seed", agents=agents,
        spy=spy, messages=[message], sent_rounds={})

    assert "stance" not in payload["positions"][0]
    assert payload["arguments"][0]["mapping"] == "supports"
    assert payload["votes"][0]["turn_index"] == 1
    assert payload["votes"][0]["vote"] == "abstain"
    assert any(
        "forwarded in a later round" in warning
        for warning in payload["warnings"])


def test_a_later_stance_supersedes_an_earlier_vote_on_the_same_position():
    agents = [
        AgentRef("a", "Agent A", "vault", "a.md"),
        AgentRef("b", "Agent B", "vault", "b.md"),
    ]
    spy = AgentRef("the_spy", "The Spy", "control", "spy.md")
    messages = [
        _assertion_message(
            index_sender="the_spy", index_recipient="a", round_number=0,
            kind="seed_reaction", text="A seed reaction.",
            relation="aif:supports", stance="support"),
        _assertion_message(
            index_sender="a", index_recipient="b", round_number=1,
            kind="reaction", text="I accept it.",
            relation="aif:supports", stance="support"),
        _assertion_message(
            index_sender="a", index_recipient="b", round_number=2,
            kind="reaction", text="On reflection it is incorrect.",
            relation="aif:conflicts", aspect="incorrect", stance="conflict"),
    ]

    payload = network_apopsis_payload(
        run_id="assertions-4", issue_label="The seed", agents=agents,
        spy=spy, messages=messages, sent_rounds={})

    votes = [vote for vote in payload["votes"] if vote["turn_index"] == 1]
    assert len(votes) == 1
    assert votes[0]["agent_id"] == "b"
    assert votes[0]["vote"] == "reject"
    assert votes[0]["aspect"] == "incorrect"
    assert votes[0]["key"].startswith("vote:assertions-4:003:")


def test_a_provider_without_json_mode_is_retried_and_still_answers(
        tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        _loopback_env(monkeypatch, tmp_path, stub)
        stub.state.reject_response_format = True
        stub.state.active_reply = lambda prompt, n: (
            "A prose reaction that needs no repair. CANARY.")
        vault, prepared, scheme, scheme_path = _one_edge_live_plan(
            tmp_path, "no-json-mode")
        events: list[dict] = []
        final = run_live_network(
            prepared=prepared,
            user_id="alice",
            scheme=scheme,
            scheme_path=scheme_path,
            max_chars=400,
            live_apopsis=False,
            push=events.append,
        )

    assert final["ok"] is True, final
    # The first request carried response_format and was rejected; the retry
    # omitted it and succeeded, without losing the turn.
    assert len(stub.state.requests) == 2
    assert stub.state.requests[0].get("response_format") == {
        "type": "json_object"}
    assert "response_format" not in stub.state.requests[1]
    assert final["summary"]["provider_calls"] == 1
    turn = next(
        event["turn"] for event in events if event["type"] == "turn")
    assert turn["reply"] == "A prose reaction that needs no repair. CANARY."
    assert turn["assertion"]["fallback"] is True


def test_live_turn_budget_repairs_a_provider_cut_and_records_it(
        tmp_path, monkeypatch):
    cut_reply = ("The proposal is unsound because costs compound " * 20).strip()
    complete_reply = (
        "The proposal is sound. It funds the work. Therefore I support it.")
    with LoopbackServer() as stub:
        _loopback_env(monkeypatch, tmp_path, stub)
        stub.state.active_reply = lambda prompt, n: (
            cut_reply if n == 0 else complete_reply)
        stub.state.active_finish_reason = lambda n: (
            "length" if n == 0 else "stop")
        vault, prepared, scheme, scheme_path = _one_edge_live_plan(
            tmp_path, "repair-live")
        events: list[dict] = []
        final = run_live_network(
            prepared=prepared,
            user_id="alice",
            scheme=scheme,
            scheme_path=scheme_path,
            max_chars=600,
            max_output_tokens=180,
            live_apopsis=False,
            push=events.append,
        )

    assert final["ok"] is True, final
    assert final["summary"]["provider_calls"] == 2
    assert len(stub.state.requests) == 2
    assert [request["max_tokens"] for request in stub.state.requests] == [
        180, 180]
    user_text = "\n".join(
        message["content"]
        for request in stub.state.requests
        for message in request["messages"]
        if message["role"] == "user"
    )
    assert "OUTPUT CONTRACT" in user_text
    assert "180 tokens" in user_text
    assert "entire response must be one JSON object" in user_text
    repair_prompt = stub.state.requests[1]["messages"][-1]["content"]
    assert "Return exactly one JSON object" in repair_prompt

    turns = [event["turn"] for event in events if event["type"] == "turn"]
    assert len(turns) == 1
    turn = turns[0]
    assert turn["reply"] == complete_reply
    assert turn["truncated"] is False
    assert turn["finish_reason"] == "stop"
    assert turn["repair"] == "length+over_chars"
    assert turn["attempts"] == 2
    assert turn["max_tokens"] == 180
    assert turn["timing"]["active_attempt_count"] == 2
    assert turn["timing"]["completion_tokens"] is not None
    assert final["summary"]["repair_attempts"] == 1
    assert final["summary"]["truncated_turns"] == 0

    output = vault / "EXPERIMENTS" / "Networks" / "repair-live"
    messages = [
        json.loads(line)
        for line in (output / "messages.jsonl").read_text().splitlines()
        if line
    ]
    assert messages[0]["truncated"] is False
    assert messages[0]["repair"] == "length+over_chars"
    assert messages[0]["usage"]["completion_tokens"] is not None


def test_live_turn_budget_repairs_a_near_cap_reply_without_a_conclusion(
        tmp_path, monkeypatch):
    # This is the observed failure shape: just under the 600-character
    # ceiling, no terminal sentence, and the provider says "stop".
    cut_reply = (
        "The proposal is unsound because the costs compound " * 20
    )[:596].rstrip(" ,.;:")
    complete_reply = (
        "The proposal is unsound. Its costs compound. Therefore I reject it.")
    with LoopbackServer() as stub:
        _loopback_env(monkeypatch, tmp_path, stub)
        stub.state.active_reply = lambda prompt, n: (
            cut_reply if n == 0 else complete_reply)
        stub.state.active_finish_reason = "stop"
        vault, prepared, scheme, scheme_path = _one_edge_live_plan(
            tmp_path, "unterminated-live")
        events: list[dict] = []
        final = run_live_network(
            prepared=prepared,
            user_id="alice",
            scheme=scheme,
            scheme_path=scheme_path,
            max_chars=600,
            live_apopsis=False,
            push=events.append,
        )

    assert len(cut_reply) == 596
    assert final["ok"] is True, final
    assert len(stub.state.requests) == 2
    turn = next(
        event["turn"] for event in events if event["type"] == "turn")
    assert turn["reply"] == complete_reply
    assert turn["truncated"] is False
    assert turn["finish_reason"] == "stop"
    assert turn["repair"] == "unterminated"
    assert turn["attempts"] == 2
    assert final["summary"]["repair_attempts"] == 1
    assert final["summary"]["truncated_turns"] == 0


def test_live_turn_budget_flags_a_reply_the_repair_cannot_fix(
        tmp_path, monkeypatch):
    cut_reply = "An opening sentence. " + "word " * 300
    with LoopbackServer() as stub:
        _loopback_env(monkeypatch, tmp_path, stub)
        stub.state.active_reply = lambda prompt, n: cut_reply
        stub.state.active_finish_reason = "length"
        vault, prepared, scheme, scheme_path = _one_edge_live_plan(
            tmp_path, "repair-failed-live")
        events: list[dict] = []
        final = run_live_network(
            prepared=prepared,
            user_id="alice",
            scheme=scheme,
            scheme_path=scheme_path,
            max_chars=600,
            live_apopsis=False,
            push=events.append,
        )

    assert final["ok"] is True, final
    assert len(stub.state.requests) == 2
    turn = next(
        event["turn"] for event in events if event["type"] == "turn")
    assert turn["truncated"] is True
    assert turn["reply"] == "An opening sentence."
    assert len(turn["reply"]) <= 600
    assert turn["finish_reason"] == "length"
    assert turn["repair"] == "length+over_chars"
    assert turn["attempts"] == 2
    assert final["summary"]["repair_attempts"] == 1
    assert final["summary"]["truncated_turns"] == 1


def test_live_diffusion_consults_the_receiver_archive_per_edge(
        tmp_path, monkeypatch):
    vault = _vault(tmp_path, count=8)
    _scheme_note(vault)
    calls: list[dict] = []
    with LoopbackServer() as stub:
        _loopback_env(monkeypatch, tmp_path, stub)
        monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
        stub.state.active_delay = 0.0
        stub.state.active_reply = lambda prompt, n: (
            f"Grounded reaction {n}. CANARY.")

        def consult(**kwargs):
            calls.append(dict(kwargs))
            return RetrievalContext(
                agent_id=kwargs["agent_id"],
                query=kwargs["query"],
                used=True,
                reason="retrieved",
                memory_count=1,
                chunks=[RetrievedChunk(
                    chunk_id="agent_00-01",
                    agent_id=kwargs["agent_id"],
                    topic="Retrofit funding",
                    stance="support",
                    text="ARCHIVED MEMORY SENTINEL: I backed the retrofit.",
                    metadata={},
                    score=0.93,
                )],
            )

        prepared = prepare_topology_experiment(
            vault=vault,
            topology="line",
            num_agents=5,
            seed=42,
            rounds=2,
            send_prob=1.0,
            spy_degree=1,
            seed_passage="We must fund the retrofits.",
            canary_phrase="CANARY",
            experiment_id="memory-live",
            params=GraphTopologyParams(topology="line", seed=42),
            project_root=PROJECT_ROOT,
        )
        scheme, scheme_path = load_network_scheme(
            vault, "EXPERIMENTS/Schemas/duet_scheme.md")
        events: list[dict] = []
        final = run_live_network(
            prepared=prepared,
            user_id="alice",
            scheme=scheme,
            scheme_path=scheme_path,
            max_chars=400,
            live_apopsis=False,
            memory_enabled=True,
            temperature=0.0,
            consult_fn=consult,
            push=events.append,
        )

    assert final["ok"] is True, final
    start = next(event for event in events if event["type"] == "start")
    assert any("rag_empty" in warning for warning in start["warnings"])
    turns = [event for event in events if event["type"] == "turn"]
    assert turns
    # Every edge turn consulted the receiver, with the incoming claim as the
    # query and a real token budget.
    assert len(calls) == len(turns)
    assert [call["agent_id"] for call in calls] == [
        turn["turn"]["speaker"] for turn in turns]
    assert [call["query"] for call in calls] == [
        turn["turn"]["incoming_text"] for turn in turns]
    assert all(isinstance(call["token_capital"], int) for call in calls)
    assert all(call["token_capital"] >= 0 for call in calls)
    assert all(turn["rag"]["used"] is True for turn in turns)
    assert all(turn["rag"]["reason"] == "retrieved" for turn in turns)
    assert all(turn["rag"]["chunk_ids"] == ["agent_00-01"] for turn in turns)
    assert all(turn["cognitive_mode"] == "SYSTEM_2" for turn in turns)
    assert all(turn["rag"]["elapsed_ms"] >= 0 for turn in turns)
    # Retrieved records are injected into the system prompt, not claimed as
    # verified citations.
    provider_text = "\n".join(
        message["content"]
        for request in stub.state.requests
        for message in request["messages"]
    )
    assert "ARCHIVED MEMORY SENTINEL" in provider_text
    assert "[agent_00-01]" in provider_text
    assert all(turn["turn"]["evidence_ids"] == [] for turn in turns)
    assert all(
        request.get("temperature") == 0.0
        for request in stub.state.requests)
    # A receiver that reacts more than once sees its own earlier reply in the
    # next provider request; the conversation is not reset per edge.
    assert any(
        any(message.get("role") == "assistant"
            for message in request["messages"])
        for request in stub.state.requests)

    output = vault / "EXPERIMENTS" / "Networks" / "memory-live"
    messages = [
        json.loads(line)
        for line in (output / "messages.jsonl").read_text().splitlines()
        if line
    ]
    assert messages
    assert all(message["rag"]["used"] is True for message in messages)
    assert all(
        "agent_00-01" in (message["rag"]["chunk_ids"] or [])
        for message in messages)
    log_text = (vault / final["log_path"]).read_text()
    assert "> [!note] Memory · automatic · retrieved" in log_text
    assert "agent_00-01" in log_text
    # The Sources workbench reads the same sidecar shape as the standard
    # deliberate runner: one row per reaction, with the full chunk text.
    sidecar = (vault / final["log_path"]).with_suffix(".memory.jsonl")
    assert sidecar.is_file()
    rows = [json.loads(line) for line in sidecar.read_text().splitlines()
            if line.strip()]
    assert len(rows) == len(turns)
    assert all(row["trace"]["used"] is True for row in rows)
    assert all(
        [chunk["chunk_id"] for chunk in row["trace"]["chunks"]]
        == ["agent_00-01"]
        for row in rows)
    assert all(row["trace"]["chunks"][0]["text"]
               == "ARCHIVED MEMORY SENTINEL: I backed the retrofit."
               for row in rows)
    assert "ARCHIVED MEMORY SENTINEL" in provider_text
    assert not any(
        phrase in provider_text
        for phrase in (
            "I heard this and I am passing it on",
            "Hold on to the phrase",
            "Preserve the canary",
        ))


def test_library_archive_never_reaches_the_network_prompt(tmp_path):
    """The network's library reader strips the collapsible dossier too."""
    library = tmp_path / "agents"
    note = library / "archived_agent" / "agent.md"
    note.parent.mkdir(parents=True)
    note.write_text(
        "---\n"
        "type: agent-workflow-node\n"
        "agent_id: archived_agent\n"
        "title: Archived Agent\n"
        "---\n\n"
        "Lean Greek prompt.\n\n"
        "---\n\n"
        "<details>\n"
        "<summary>Empirical Dossier (Archived)</summary>\n\n"
        "## IDENTITY AND EVIDENCE\n"
        "- This dossier must never reach a model.\n"
        "</details>\n",
        encoding="utf-8")

    agents, _ = enumerate_agents(library_dir=library)

    assert len(agents) == 1
    assert agents[0].system_prompt == "Lean Greek prompt."


def test_live_network_attitude_survey_writes_audit_and_envelopes(
        tmp_path, monkeypatch):
    """The live network asks Q_pre/Q_post and persists the audit."""
    import json as _json

    from talos_src.core.experiment.attitude import (
        default_attitude_instrument,
    )

    instrument = default_attitude_instrument()
    axis_ids = [axis.axis_id for axis in instrument.axes]

    def reply(prompt: str, n: int) -> str:
        if '"scores"' in prompt and '"rationales"' in prompt:
            score = 4.0 if "t-1" in prompt else 4.5
            return _json.dumps({
                "scores": {axis: score for axis in axis_ids},
                "rationales": {axis: "archive-grounded rationale"
                               for axis in axis_ids},
            })
        return _json.dumps({
            "claim": f"Live passage {n}: the proposal matters. CANARY.",
            "relation": "aif:supports",
            "evidence_ids": [],
        })

    vault = _vault(tmp_path, count=6)
    _scheme_note(vault)
    with LoopbackServer() as stub:
        _loopback_env(monkeypatch, tmp_path, stub)
        stub.state.active_reply = reply
        prepared = prepare_topology_experiment(
            vault=vault,
            topology="line",
            num_agents=6,
            seed=42,
            rounds=1,
            send_prob=1.0,
            spy_degree=1,
            seed_passage="We must fund the retrofits.",
            canary_phrase="CANARY",
            experiment_id="attitude-live",
            params=GraphTopologyParams(topology="line", seed=42),
            project_root=PROJECT_ROOT,
        )
        scheme, scheme_path = load_network_scheme(
            vault, "EXPERIMENTS/Schemas/duet_scheme.md")
        events: list[dict] = []
        final = run_live_network(
            prepared=prepared,
            user_id="alice",
            scheme=scheme,
            scheme_path=scheme_path,
            max_chars=400,
            live_apopsis=False,
            push=events.append,
            experiment_config=ExperimentConfig(measure_attitudes=True),
        )

    assert final["ok"] is True, final
    audit = final["attitude_audit"]
    assert set(audit["questionnaire"]["pre_deliberation_survey"]) == {
        f"agent_{index:02d}" for index in range(6)}
    assert audit["questionnaire"]["mean_abs_stance_shift"] == 0.5
    assert audit["questionnaire"]["polarization_variance_delta"] == 0.0
    assert "outcome_metrics" in final
    assert final["outcome_metrics"]["dqi_components"]["inclusivity"] > 0
    assert final["outcome_metrics"]["canary_survival_rate"] == 1.0

    attitude_events = [event for event in events
                       if event["type"] == "attitude"]
    assert len(attitude_events) == 12
    assert {event["stage"] for event in attitude_events} == {"pre", "post"}
    audit_events = [event for event in events
                    if event["type"] == "attitude_audit"]
    assert audit_events and audit_events[-1]["outcome_metrics"]

    output = vault / "EXPERIMENTS" / "Networks" / "attitude-live"
    manifest = _json.loads((output / "manifest.json").read_text())
    report = _json.loads((output / "report.json").read_text())
    assert manifest["attitude_audit"]["enabled"] is True
    assert manifest["outcome_metrics"]["dqi_components"]
    assert report["attitude_audit"]["enabled"] is True
    messages = [
        _json.loads(line)
        for line in (output / "messages.jsonl").read_text().splitlines()
        if line
    ]
    assert messages
    assert all(message.get("execution_envelope") for message in messages)
    assert all(message["execution_envelope"]["model_id"]
               for message in messages)
