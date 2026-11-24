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
from talos_src.core.agent.turn_builder import AgentTurnBuilder  # noqa: E402
from talos_src.core.experiment.logbook import (  # noqa: E402
    list_logs,
    parse_log,
)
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
from talos_src.core.experiment.network import (  # noqa: E402
    DiffusionParams,
    GraphTopologyParams,
    NetworkExperimentError,
    RandomAgentPicker,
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
    prepare_topology_experiment,
    run_diffusion,
    select_agents,
)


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
        "line", "small_world", "scale_free", "modular"]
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

    # The run is scored by the local Apopsis engine and every artifact the log
    # points at is on disk.
    for name in ("apopsis_payload.json", "scores.json",
                 "apopsis_receipt.json", "apopsis_snapshot.json"):
        assert (output / name).is_file(), name
    snapshot = json.loads((output / "apopsis_snapshot.json").read_text())
    assert snapshot["scored_positions"] > 0
    assert snapshot["positions"]
    assert snapshot["aspect_breakdown"]
    assert snapshot["artifacts"]["scores"].endswith("scores.json")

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
    parsed = parse_log(vault / logs[0].path, vault)
    assert parsed.runs[0].turns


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
    # Every passage is the provider's text, not the offline template.
    turns = [event["turn"] for event in events if event["type"] == "turn"]
    assert turns
    assert all(turn["reply"].startswith("Live passage") for turn in turns)
    assert any(turn["speaker"] == "the_spy" for turn in turns)
    # The stream really waited for the provider.
    assert elapsed >= 0.02 * final["summary"]["provider_calls"]
    apopsis_events = [
        event for event in events if event["type"] == "apopsis"]
    assert apopsis_events
    assert apopsis_events[-1]["snapshot"]["scored_positions"] == len(turns)
    assert apopsis_events[-1]["snapshot"]["positions"]
    assert apopsis_events[-1]["snapshot"]["acceptance_mean"] is not None

    output = vault / "EXPERIMENTS" / "Networks" / "live-test"
    assert (output / "apopsis_snapshot.json").is_file()
    assert (output / "scores.json").is_file()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["passages"] == "provider"
    log_path = vault / final["log_path"]
    assert log_path.is_file()
    log_text = log_path.read_text()
    assert "Live passage" in log_text
    assert "provider-generated" in log_text
    assert "I heard this and I am passing it on" not in log_text


def test_live_diffusion_grounds_each_passage_in_the_agent_archive(
        tmp_path, monkeypatch):
    vault = _vault(tmp_path, count=8)
    _scheme_note(vault)
    with LoopbackServer() as stub:
        _loopback_env(monkeypatch, tmp_path, stub)
        monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
        stub.state.active_delay = 0.0
        stub.state.active_reply = lambda prompt, n: (
            f"Grounded passage {n}. CANARY.")

        def consult(**kwargs):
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

        builder = AgentTurnBuilder(
            user_id="alice", memory_enabled=True, consult_fn=consult)
        prepared = prepare_topology_experiment(
            vault=vault,
            topology="line",
            num_agents=5,
            seed=42,
            rounds=1,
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
            turn_builder=builder,
            push=events.append,
        )

    assert final["ok"] is True, final
    prompts = [
        request["messages"][-1]["content"]
        for request in stub.state.requests
    ]
    assert prompts
    assert any("ARCHIVED MEMORY SENTINEL" in prompt for prompt in prompts)
    assert any("[agent_00-01]" in prompt for prompt in prompts)
    turns = [event for event in events if event["type"] == "turn"]
    assert turns
    assert turns[0]["retrievals"][0]["retrieved_chunk_ids"] == [
        "agent_00-01"]
    # Retrieved, not verified: the sender was never asked to cite.
    assert turns[0]["turn"]["evidence_ids"] == []

    output = vault / "EXPERIMENTS" / "Networks" / "memory-live"
    messages = [
        json.loads(line)
        for line in (output / "messages.jsonl").read_text().splitlines()
        if line
    ]
    assert messages
    assert any(
        "agent_00-01" in (
            (message.get("retrieval") or {}).get("chunk_ids") or [])
        for message in messages)
    assert "Archive retrieved" in (vault / final["log_path"]).read_text()
