"""Mined persona metadata survives every loader, without breaking legacy notes."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.persona_prompt_compiler import (  # noqa: E402
    compile_or_legacy_prompt,
)
from talos_src.core.experiment.network import enumerate_agents  # noqa: E402
from talos_src.core.vault.agents import load_agent  # noqa: E402
from talos_src.core.vault.parser import ObsidianWorkflowParser  # noqa: E402

NOTE = """---
type: agent-workflow-node
agent_id: mined_agent
title: Original Greek Name
display_name: Mined Speaker
persona_anchor: A social democrat who argues from lived experience.
style_vector:
  combative_register: 4
  epistemic_grounding: 2
  figurative_concreteness: 5
  formality_syntax: 3
  emotional_temperature: 4
  deliberative_openness: 2
mining_provenance:
  train_chunks: 12
  held_out_chunks: 3
  split_seed: 20261125
  method: deterministic
model: default
temperature: 0.6
---

You are **Mined Speaker**, speaking in the first person.

---

<details>
<summary>Empirical Dossier (Archived)</summary>

## IDENTITY AND EVIDENCE

- Original dossier text.

</details>
"""


def _write_note(root: Path) -> Path:
    note = root / "mined_agent" / "agent.md"
    note.parent.mkdir(parents=True)
    note.write_text(NOTE, encoding="utf-8")
    return note


def test_parser_preserves_mined_metadata(tmp_path):
    _write_note(tmp_path)
    graph = ObsidianWorkflowParser(tmp_path).parse_workflow_graph()

    from talos_src.core.vault.parser import TALOS_WF

    node = TALOS_WF["mined_agent"]
    assert str(graph.value(node, TALOS_WF.displayName)) == "Mined Speaker"
    assert "social democrat" in str(
        graph.value(node, TALOS_WF.personaAnchor))
    assert "combative_register" in str(
        graph.value(node, TALOS_WF.styleVector))
    assert "train_chunks" in str(
        graph.value(node, TALOS_WF.miningProvenance))


def test_load_agent_reads_mined_metadata_and_strips_the_archive(tmp_path):
    _write_note(tmp_path)

    agent = load_agent(tmp_path, "mined_agent")

    assert agent is not None
    assert agent.display_name == "Mined Speaker"
    assert "social democrat" in agent.persona_anchor
    assert agent.style_vector is not None
    assert agent.style_vector.combative_register == 4
    assert agent.mining_provenance["train_chunks"] == 12
    assert "IDENTITY AND EVIDENCE" not in agent.system_prompt
    assert "<details>" not in agent.system_prompt


def test_network_loader_reads_the_same_mined_metadata(tmp_path):
    _write_note(tmp_path)

    agents, _ = enumerate_agents(library_dir=tmp_path)

    assert len(agents) == 1
    agent = agents[0]
    assert agent.display_name == "Mined Speaker"
    assert agent.style_vector is not None
    assert agent.style_vector.figurative_concreteness == 5
    assert agent.mining_provenance["held_out_chunks"] == 3
    assert "<details>" not in agent.system_prompt


def test_compile_or_legacy_uses_the_loaded_metadata(tmp_path):
    _write_note(tmp_path)
    agent = load_agent(tmp_path, "mined_agent")

    prompt = compile_or_legacy_prompt(
        agent_id=agent.agent_id,
        display_name=agent.display_name,
        persona_anchor=agent.persona_anchor,
        style_vector=agent.style_vector,
        system_prompt=agent.system_prompt,
        token_capital=500,
    )

    assert "You are **Mined Speaker**" in prompt
    assert "SYSTEM 2 (Reflective)" in prompt


def test_invalid_style_vector_is_treated_as_legacy(tmp_path):
    note = tmp_path / "legacy_agent" / "agent.md"
    note.parent.mkdir(parents=True)
    note.write_text(
        "---\n"
        "type: agent-workflow-node\n"
        "agent_id: legacy_agent\n"
        "title: Legacy Agent\n"
        "style_vector:\n"
        "  combative_register: 9\n"
        "---\n\n"
        "Legacy body.\n",
        encoding="utf-8")

    agent = load_agent(tmp_path, "legacy_agent")

    assert agent is not None
    assert agent.style_vector is None
    assert compile_or_legacy_prompt(
        agent_id=agent.agent_id,
        display_name=agent.display_name,
        persona_anchor=agent.persona_anchor,
        style_vector=agent.style_vector,
        system_prompt=agent.system_prompt,
        token_capital=500,
    ) == "Legacy body."
