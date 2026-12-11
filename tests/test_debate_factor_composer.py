"""Tests for the composable ARSM debate factor harness."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = (
    REPO_ROOT / "data" / "temporal_cutoff_20230509" / "data" / "users"
    / "Panos" / "projects" / "00.basline_experiment" / "notes"
)
COMMON_PATH = NOTES_DIR / "debate_pipeline_common.py"
COMPOSER_PATH = NOTES_DIR / "debate_factor_composer.py"
PIPELINE_PATH = NOTES_DIR / "run_debate_ablation_pipeline.py"

pytestmark = pytest.mark.skipif(
    not (COMMON_PATH.is_file() and COMPOSER_PATH.is_file()
         and PIPELINE_PATH.is_file()),
    reason="ERT factor harness is not present in this checkout",
)

if str(NOTES_DIR) not in sys.path:
    sys.path.insert(0, str(NOTES_DIR))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules():
    _load_module("debate_pipeline_common", COMMON_PATH)
    composer = _load_module("debate_factor_composer", COMPOSER_PATH)
    pipeline = _load_module(
        "run_debate_ablation_pipeline", PIPELINE_PATH
    )
    return composer, pipeline


AGENT = "alexis_tsipras_agent"
DISPLAY = "Αλέξης Τσίπρας"
STYLE = {
    "combative_register": 2,
    "epistemic_grounding": 1,
    "figurative_concreteness": 2,
    "formality_syntax": 3,
    "emotional_temperature": 5,
    "deliberative_openness": 3,
}
ANCHOR = (
    "Ρόλος και οπτική: Αλέξης Τσίπρας, βουλευτής του Ελληνικού "
    "Κοινοβουλίου, με θέσεις θεμελιωμένες στο προαποκομμένο αρχείο."
)


def _turn(turn_type: str = "primary") -> dict:
    return {
        "turn_id": "ert2023_r01_t008",
        "prompt_el": "Πώς θα μειώσετε τις τιμές των τροφίμων;",
        "cutoff_agent_id": AGENT,
        "speaker_el": DISPLAY,
        "turn_type": turn_type,
        "journalist": "Σία Κοσιώνη",
        "prior_round_turns": ["ert2023_r01_t001", "ert2023_r01_t002"],
    }


def _prior() -> list[dict]:
    return [
        {
            "turn_id": "ert2023_r01_t001",
            "speaker_id": "sia_kosioni",
            "speaker_el": "Σία Κοσιώνη",
            "text": "Κύριε Τσίπρα, ποιο είναι το σχέδιό σας;",
        },
        {
            "turn_id": "ert2023_r01_t002",
            "speaker_id": "alexis_tsipras",
            "speaker_el": DISPLAY,
            "text": "Ο Αλέξης Τσίπρας δεσμεύεται για μείωση του ΦΠΑ.",
        },
    ]


def _retrieval() -> dict:
    return {
        "retrieval_query": "τρόφιμα τιμές ΦΠΑ",
        "reason": "retrieved",
        "chunks": [
            {
                "chunk_id": "grpar-20220101-aaaa-t0001-c01-s01",
                "text": (
                    "[Speaker: alexis_tsipras_agent | Date: 2022-01-01] "
                    "Ο Αλέξης Τσίπρας μίλησε για μείωση του ΦΠΑ στα τρόφιμα."
                ),
                "metadata": {"topic": "Οικονομία", "sitting_date": "2022-01-01"},
            },
            {
                "chunk_id": "grpar-20230411-bbbb-t0002-c01-s01",
                "text": "[Date: 2023-04-11] ΣΥΡΙΖΑ: στήριξη νοικοκυριών.",
                "metadata": {"topic": "Κοινωνική πολιτική",
                             "sitting_date": "2023-04-11"},
            },
            {
                "chunk_id": "grpar-20230601-cccc-t0003-c01-s01",
                "text": "[Date: 2023-06-01] μεταγενέστερη τοποθέτηση",
                "metadata": {"sitting_date": "2023-06-01"},
            },
            {
                "chunk_id": "grpar-undated",
                "text": "χωρίς ημερομηνία",
                "metadata": {},
            },
        ],
    }


def _request(composer, bits: str, **overrides):
    turn_type = overrides.pop("turn_type", "primary")
    kwargs = {
        "anchor": ANCHOR,
        "display_name": DISPLAY,
        "style_vector": STYLE,
        "retrieve_fn": lambda **_: _retrieval(),
        "prior_turns": _prior(),
    }
    kwargs.update(overrides)
    return composer.build_factor_request(
        _turn(turn_type),
        composer.FactorConfig.from_bits(bits),
        **kwargs,
    )


def test_condition_mapping_is_a_complete_grid(modules):
    composer, _ = modules
    assert composer.bits_for_condition("P0_lean_baseline") == "0000"
    assert composer.bits_for_condition("G_0000") == "0000"
    assert composer.bits_for_condition("F1_anchor_only") == "1000"
    assert composer.bits_for_condition("F2_rag_only") == "0100"
    assert composer.bits_for_condition("F3_style_only") == "0010"
    assert composer.bits_for_condition("F4_rules_memory_only") == "0001"
    assert composer.bits_for_condition("G_1010") == "1010"
    assert composer.condition_for_bits("0000") == "P0_lean_baseline"
    assert composer.condition_for_bits("1000") == "F1_anchor_only"
    assert composer.condition_for_bits("1010") == "G_1010"

    grid = composer.all_grid_conditions()
    assert len(grid) == 16
    assert len(set(grid)) == 16
    assert set(composer.phase1_conditions()) == {
        "F1_anchor_only", "F2_rag_only", "F3_style_only",
        "F4_rules_memory_only",
    }
    remaining = composer.remaining_grid_conditions()
    assert len(remaining) == 11
    assert set(remaining).isdisjoint(composer.phase1_conditions())
    assert "P0_lean_baseline" not in remaining
    with pytest.raises(ValueError):
        composer.bits_for_condition("G_0002")


def test_p0_cell_is_byte_equivalent_to_the_lean_baseline(modules):
    composer, pipeline = modules
    request = composer.build_factor_request(
        _turn(), composer.FactorConfig.from_bits("0000")
    )
    lean = pipeline.build_p0_request(_turn())
    assert request["messages"] == lean["messages"]
    assert request["system_prompt"] == pipeline.SYSTEM_PROMPT
    assert request["user_prompt"] == _turn()["prompt_el"]
    assert request["rag_enabled"] is False
    assert request["rag_used"] is False
    assert request["prior_round_turns_used"] == []
    assert request["speaker_identity_used"] is False
    assert request["history_used"] is False


def test_factors_are_strictly_orthogonal(modules):
    composer, _ = modules
    calls: list[dict] = []

    def retriever(**kwargs):
        calls.append(kwargs)
        return _retrieval()

    for bits in ("0000", "1000", "0100", "0010", "0001",
                 "1010", "1100", "0101", "0111", "1111"):
        request = _request(composer, bits, retrieve_fn=retriever)
        config = composer.FactorConfig.from_bits(bits)
        system = request["system_prompt"]
        user = request["user_prompt"]
        if not config.anchor:
            for term in (DISPLAY, AGENT, "ΣΥΡΙΖΑ", "Τσίπρας"):
                assert term not in system
                assert term not in user
            assert request["anchor_used"] is False
            assert request["speaker_identity_used"] is False
        else:
            assert request["anchor_used"] is True
            assert DISPLAY in system
        if not config.rag:
            assert request["rag_enabled"] is False
            assert request["rag_used"] is False
            assert request["rag_context"] == ""
        else:
            assert request["rag_enabled"] is True
            assert request["rag_used"] is True
            assert request["rag_context"]
            assert "[grpar-" not in request["rag_context"]
            assert "[epar-" not in request["rag_context"]
            assert len(request["retrieved_chunk_ids"]) == 2
        if not config.style:
            assert "ΥΦΟΣ:" not in system
            assert request["style_used"] is False
        else:
            assert "ΥΦΟΣ:" in system
            assert request["style_used"] is True
        if not config.rules_memory:
            assert "ΚΑΝΟΝΕΣ ΜΙΚΡΟΦΩΝΟΥ" not in system
            assert user == _turn()["prompt_el"]
            assert request["history_used"] is False
            assert request["prior_round_turns_used"] == []
        else:
            assert "ΚΑΝΟΝΕΣ ΜΙΚΡΟΦΩΝΟΥ" in system
            assert "Σία Κοσιώνη" in system
            assert "ΙΣΤΟΡΙΚΟ ΠΡΟΗΓΟΥΜΕΝΩΝ" in user
            assert request["history_used"] is True
            assert request["prior_round_turns_used"] == [
                "ert2023_r01_t001", "ert2023_r01_t002",
            ]
    # RAG is called only by the five configurations that enable R.
    assert len(calls) == 5


def test_rag_is_top_two_pre_cutoff_and_id_free(modules):
    composer, _ = modules
    request = _request(composer, "0100")
    assert request["rag_used"] is True
    assert len(request["retrieved_chunk_ids"]) == 2
    assert request["rag_query"] == "τρόφιμα τιμές ΦΠΑ"
    assert "2023-06-01" not in request["rag_context"]
    assert "χωρίς ημερομηνία" not in request["rag_context"]
    assert "grpar-" not in request["rag_context"]
    assert request["rag_dropped_post_cutoff_or_undated"] == 2
    assert "Αλέξης Τσίπρας" not in request["rag_context"]
    assert "ΣΥΡΙΖΑ" not in request["rag_context"]


def test_style_vector_compiles_all_six_axes(modules):
    composer, _ = modules
    directives = composer.compile_style_directives(STYLE)
    assert directives.startswith("ΥΦΟΣ:")
    for axis in composer.AXIS_ORDER:
        assert composer.STYLE_DIRECTIVES_EL[axis][STYLE[axis]] in directives
    with pytest.raises(Exception):
        composer.compile_style_directives({**STYLE, "formality_syntax": 9})
    with pytest.raises(Exception):
        composer.compile_style_directives(
            {key: value for key, value in STYLE.items()
             if key != "emotional_temperature"}
        )


@pytest.mark.parametrize(
    "turn_type,phrase",
    [
        ("primary", "170–210 λέξεις"),
        ("followup", "85–110 λέξεις"),
        ("closing", "330–390 λέξεις"),
    ],
)
def test_rules_memory_uses_ert_word_budgets_and_history(
    modules, turn_type, phrase
):
    composer, _ = modules
    request = _request(composer, "0001", turn_type=turn_type)
    assert phrase in request["system_prompt"]
    assert "Απευθύνσου απευθείας στον δημοσιογράφο Σία Κοσιώνη." in (
        request["system_prompt"]
    )
    assert "Μην ανοίγεις με προσφώνηση προεδρείου" in request["system_prompt"]
    user = request["user_prompt"]
    assert "ΙΣΤΟΡΙΚΟ ΠΡΟΗΓΟΥΜΕΝΩΝ ΤΟΠΟΘΕΤΗΣΕΩΝ" in user
    # Own speaker identity, including inflected forms, is redacted (A=0).
    for term in ("Αλέξης", "Τσίπρ", "ΣΥΡΙΖ"):
        assert term not in user
    assert "Κύριε" in user
    assert "ert2023_r01_t001" not in user
    assert "ert2023_r01_t002" not in user


def test_studio_fallback_posts_the_expected_read_request(
    modules, monkeypatch
):
    composer, _ = modules
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "ok": True,
                "retrieval_query": "τρόφιμα τιμές",
                "reason": "retrieved",
                "chunks": [
                    {
                        "chunk_id": "grpar-x",
                        "text": "[Date: 2022-01-01] τεκμήριο",
                        "metadata": {"sitting_date": "2022-01-01"},
                    }
                ],
            }).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(composer.urllib.request, "urlopen", fake_urlopen)
    payload = composer._studio_search(
        studio_url="http://127.0.0.1:7862",
        user_id="Panos",
        agent_id=AGENT,
        query="Πώς θα μειώσετε τις τιμές;",
        top_k=2,
    )
    assert captured["url"] == "http://127.0.0.1:7862/api/rag/search"
    assert captured["body"] == {
        "user_id": "Panos",
        "agent_id": AGENT,
        "query": "Πώς θα μειώσετε τις τιμές;",
        "top_k": 2,
    }
    assert payload["retrieval_query"] == "τρόφιμα τιμές"


def test_default_retriever_filters_undated_and_post_cutoff(modules):
    composer, _ = modules
    captured = []

    def search_fn(**kwargs):
        captured.append(kwargs)
        return _retrieval()

    retrieve = composer.make_persona_rag_retriever(search_fn=search_fn)
    payload = retrieve(
        agent_id=AGENT, query="Πώς θα μειώσετε τις τιμές;"
    )
    assert captured[0]["top_k"] == 2
    assert captured[0]["user_id"] == "Panos"
    assert len(payload["chunks"]) == 2
    assert payload["dropped_post_cutoff_or_undated"] == 2
    assert all(chunk["date"] <= composer.CUTOFF_DATE
               for chunk in payload["chunks"])
