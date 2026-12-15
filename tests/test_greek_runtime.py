"""Greek-native runtime: language detection, RAG wrapper, compiler, retries."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.language import (  # noqa: E402
    foreign_latin_words,
    foreign_script_words,
    greek_ratio,
    normalize_greek_loanwords,
    resolve_prompt_language,
    retry_seed,
    strip_chunk_ids,
)
from talos_src.core.agent.persona_prompt_compiler import (  # noqa: E402
    PARAMETRIC_REPETITION_PENALTY,
    PersonaProfile,
    StyleVector,
    compile_parametric_system_prompt,
)
from talos_src.core.deliberation.prompts import (  # noqa: E402
    build_active_prompt,
    build_system_prompt,
)
from talos_src.core.deliberation.types import SchemeTurn  # noqa: E402
from talos_src.core.experiment.runner import _complete_guarded  # noqa: E402
from talos_src.core.rag.prompts import compose_system_prompt  # noqa: E402
from talos_src.core.rag.schemas import (  # noqa: E402
    RetrievalContext,
    RetrievedChunk,
)

VECTOR = StyleVector(
    combative_register=2, epistemic_grounding=4,
    figurative_concreteness=3, formality_syntax=3,
    emotional_temperature=3, deliberative_openness=3)


def test_auto_language_detection_and_override(monkeypatch):
    monkeypatch.delenv("TALOS_PROMPT_LANGUAGE", raising=False)
    assert resolve_prompt_language("Είσαι ο Κυριάκος και μιλάς στα ελληνικά.") == "el"
    assert resolve_prompt_language("You are a speaker in a debate.") == "en"
    monkeypatch.setenv("TALOS_PROMPT_LANGUAGE", "en")
    assert resolve_prompt_language("Είσαι ο Κυριάκος.") == "en"
    monkeypatch.setenv("TALOS_PROMPT_LANGUAGE", "el")
    assert resolve_prompt_language("You are a speaker.") == "el"


def test_greek_ratio_and_foreign_latin_words():
    assert greek_ratio("Καλημέρα κόσμε") > 0.9
    assert foreign_latin_words("Καλημέρα, this is here.") == (
        "this", "is", "here")
    assert foreign_latin_words("δες https://example.org/wealth now") == (
        "now",)
    assert foreign_latin_words("για jövő") == ("jövő",)
    assert foreign_latin_words("και trifft") == ("trifft",)
    assert foreign_latin_words("RAG και ΕΕ") == ()
    assert foreign_script_words("για 最后的资源") == ("最后的资源",)
    assert foreign_script_words("και ΕΕ") == ()
    assert retry_seed(None, 1) == 1
    assert retry_seed(7, 1) == 8


def _chunk(text="Αποθηκευμένο κείμενο.", chunk_id="grpar-20230101-x"):
    return RetrievedChunk(
        chunk_id=chunk_id, agent_id="a", topic="Οικονομία",
        stance="θέση", text=text,
        metadata={"sitting_date": "2022-07-06"}, score=0.7)


def test_greek_rag_block_omits_chunk_ids():
    context = RetrievalContext(
        agent_id="a", query="πληθωρισμός",
        chunks=[_chunk(text="Αποθηκευμένο κείμενο [grpar-inline-xyz].")],
        used=True, reason="retrieved", memory_count=1)
    prompt = compose_system_prompt(
        "Είσαι ο δοκιμαστικός ομιλητής.", context,
        tool_available=False, language="el")
    assert "[ΠΛΑΙΣΙΟ ΜΝΗΜΗΣ - ΑΝΑΚΤΗΜΕΝΑ ΤΕΚΜΗΡΙΑ]:" in prompt
    assert "[ΚΑΤΑΣΤΑΣΗ ΜΝΗΜΗΣ]:" in prompt
    assert "Αποθηκευμένο κείμενο." in prompt
    assert "grpar-20230101-x" not in prompt
    assert "grpar-inline-xyz" not in prompt
    assert "[SYSTEM CONTEXT" not in prompt


def test_english_rag_block_keeps_chunk_ids():
    context = RetrievalContext(
        agent_id="a", query="inflation", chunks=[_chunk()],
        used=True, reason="retrieved", memory_count=1)
    prompt = compose_system_prompt(
        "You are the test speaker.", context,
        tool_available=False, language="en")
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in prompt
    assert "[grpar-20230101-x]" in prompt


def test_greek_compiler_emits_greek_only_prompt():
    profile = PersonaProfile(
        agent_id="test_agent", language="el",
        display_name="Δοκιμαστικός Ομιλητής",
        persona_anchor="Ομιλεί υπέρ της δημοσιονομικής σταθερότητας.",
        style_vector=VECTOR, token_capital=500)
    prompt = compile_parametric_system_prompt(profile)
    assert "Είσαι ο/η **Δοκιμαστικός Ομιλητής**" in prompt
    assert "Απάντησε αποκλειστικά στα Ελληνικά" in prompt
    assert "Operate strictly in English" not in prompt
    assert "ΑΓΚΥΡΑ ΠΡΟΣΩΠΙΚΟΤΗΤΑΣ" in prompt


def test_greek_deliberation_protocol_keeps_json_contract():
    prompt = build_system_prompt(
        "Είσαι ο δοκιμαστικός ομιλητής.", 900, language="el")
    assert "ΠΑΡΑΤΗΡΗΤΗΣ" in prompt
    assert "ΟΜΙΛΗΤΗΣ" in prompt
    assert '"reply"' in prompt
    assert "ibis:rebuts" in prompt
    assert "You are one participant" not in prompt
    active = build_active_prompt(
        topic="Οικονομία", turn=SchemeTurn(
            index=1, speaker="test_agent", move="Θέση",
            target_concept="η ανάπτυξη", ontology_hint="ibis:Position"),
        total_turns=1, public_graph="[θέμα] Οικονομία",
        private_log="Δεν υπάρχουν σημειώσεις.",
        allowed_targets=["topic"], max_chars=900, language="el")
    assert active.startswith("ΛΕΙΤΟΥΡΓΙΑ: ΕΝΕΡΓΟΣ ΟΜΙΛΗΤΗΣ")
    assert "MODE: ACTIVE SPEAKER" not in active


class _FakeCompletions:
    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self._replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=content))],
            usage=None)


def test_greek_bleed_triggers_one_seeded_retry():
    completions = _FakeCompletions(["This is here.", "Καλημέρα, συνάδελφε."])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    result = _complete_guarded(
        client, "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM",
        "Σύστημα", "Ερώτηση", 0.0, time.monotonic, language="el", seed=None)
    assert result.ok
    assert result.text == "Καλημέρα, συνάδελφε."
    assert result.attempts == 2
    assert completions.calls[1]["seed"] == 1
    assert (completions.calls[0]["extra_body"]["repetition_penalty"]
            == PARAMETRIC_REPETITION_PENALTY)


def test_generated_text_sanitizer_removes_stored_record_ids():
    text = ("Κείμενο [grpar-20230207-1a91fa03-t0144-c01-s02] και "
            "[epar-20200101-abc]. Δεύτερη παράγραφος.")
    cleaned = strip_chunk_ids(text)
    assert "grpar-" not in cleaned
    assert "epar-" not in cleaned
    assert "Κείμενο και" in cleaned
    assert "Δεύτερη παράγραφος." in cleaned


def test_greek_loanword_normalizer_replaces_known_anglicisms():
    text = ("Η πολιτική Legitimacy της δημόσιας bad bank και τα funds "
            "αυξάνουν τα spreads. Το recovery fund και το fund βοηθούν.")
    cleaned = normalize_greek_loanwords(text)

    assert "Legitimacy" not in cleaned
    assert "bad bank" not in cleaned
    assert "funds" not in cleaned
    assert "spreads" not in cleaned
    assert "recovery" not in cleaned
    assert "fund" not in cleaned
    assert "νομιμοποίηση" in cleaned
    assert "εταιρεία διαχείρισης κόκκινων δανείων" in cleaned
    assert "ταμεία" in cleaned
    assert "περιθώρια" in cleaned
    assert "Ταμείο Ανάκαμψης" in cleaned
    assert "ταμείο" in cleaned
