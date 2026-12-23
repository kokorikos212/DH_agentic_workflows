"""Offline tests for RAG search, the 6-role runner, jobs and the API router."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from subprojects.plurals_voter_alignment.api.router import create_router
from subprojects.plurals_voter_alignment.config.settings import (
    Settings,
    load_leaders,
    resolve_leader,
)
from subprojects.plurals_voter_alignment.pipeline.job_manager import (
    QuestionnaireJobManager,
    chunk_id_hash,
)
from subprojects.plurals_voter_alignment.pipeline.plurals_runner import (
    PROMPT_FILES,
    STAGE_ORDER,
    load_prompt_templates,
    run_questionnaire,
    snap_evidence_quote,
)
from subprojects.plurals_voter_alignment.pipeline.rag_search import RagSearchClient
from subprojects.plurals_voter_alignment.schemas import (
    Questionnaire,
    ReverseQuestion,
    SpeechChunk,
)


# ── Prompt templates and real 6-role runner (mocked LLM) ─────────────────


def test_prompt_templates_cover_all_six_roles_and_contract():
    prompts = load_prompt_templates()
    assert set(prompts) == set(STAGE_ORDER) == set(PROMPT_FILES)
    assert all(text.strip() for text in prompts.values())
    assert all("May 10, 2023" not in text for text in prompts.values())
    assert "Reframer A" in prompts["reframer_a"]
    assert "explicit_positions" in prompts["reframer_a"]
    assert "Reframer B" in prompts["reframer_b"]
    assert "concessions" in prompts["reframer_b"]
    architect = prompts["question_architect"]
    assert "PAIR CONTRACT (q_pos / q_neg)" in architect
    assert "character-for-character" in architect
    assert "Never join two passages" in architect
    assert "Strip exact numbers" in architect
    assert "Self-containment" in architect
    assert "excluded_rhetorical_items" in architect
    assert "specific_details" in architect
    assert "Polarity Flip Test" in prompts["stance_coder"]
    assert "ideological_salience" in prompts["stance_coder"]
    assert "claim_category" in prompts["stance_coder"]
    assert "negated_question" in prompts["stance_coder"]
    assert "reconstruction" in prompts["reconstructor"]
    assert "faithfulness_score" in prompts["big_picture_auditor"]
    assert "excluded_rhetorical_items" in prompts["big_picture_auditor"]


def test_six_role_runner_produces_questionnaire_with_mocked_llm(
        varoufakis_fixture):
    from answer_reframing_pipeline.pipeline import build_dry_run_backend

    answer = varoufakis_fixture["text"]
    chunk = SpeechChunk(
        chunk_id="grpar-20230510-varoufakis-t052-c01",
        speaker_id="grpar-c52fa83c38",
        speaker_name="Γιάνης Βαρουφάκης",
        text=answer,
        session_id="debate-2023-05-10",
        date="2023-05-10",
        topic="Παιδεία – ιδιωτικά πανεπιστήμια",
        score=0.94,
    )
    backend = build_dry_run_backend(answer)
    stages: list[str] = []
    outputs: list[tuple[str, dict]] = []
    questionnaire = run_questionnaire(
        [chunk],
        job_id="va_test_job",
        backend=backend,
        model="dry-run-reverse-question",
        seed=20261221,
        on_stage=stages.append,
        on_stage_output=lambda stage, output: outputs.append((stage, output)),
    )
    assert isinstance(questionnaire, Questionnaire)
    assert questionnaire.job_id == "va_test_job"
    assert questionnaire.source_chunk_ids == [chunk.chunk_id]
    assert questionnaire.speaker_id == chunk.speaker_id
    assert questionnaire.created_at.tzinfo is not None
    assert 0.0 <= questionnaire.auditor_faithfulness <= 1.0
    assert stages == list(STAGE_ORDER)
    assert [stage for stage, _ in outputs] == list(STAGE_ORDER)
    output_by_stage = dict(outputs)
    assert "explicit_positions" in output_by_stage["reframer_a"]
    assert "concessions" in output_by_stage["reframer_b"]
    assert "sub_axes" in output_by_stage["question_architect"]
    assert "codings" in output_by_stage["stance_coder"]
    assert "reconstruction" in output_by_stage["reconstructor"]
    assert "faithfulness_score" in output_by_stage["big_picture_auditor"]
    assert len(questionnaire.questions) == 10
    by_id = {question.id: question for question in questionnaire.questions}
    assert set(by_id) == {f"Q{i}" for i in range(1, 11)}
    q1 = by_id["Q1"]
    assert q1.politician_stance == -1.0
    assert q1.ideological_salience == 0.1
    assert q1.claim_category == "biographical_demographic"
    assert q1.textual_evidence == "Δεν έχω διδάξει ποτέ σε ιδιωτικό πανεπιστήμιο."
    assert q1.q_pos.endswith(("?", ";"))
    assert q1.q_neg.endswith(("?", ";"))
    assert q1.q_pos != q1.q_neg
    assert "Δεν" in q1.q_neg
    assert "πολιτικ" not in q1.q_neg  # paired phrasing, not a different claim
    assert {item.category for item in questionnaire.excluded_rhetorical_items} == {
        "emotion", "identity_shift"}
    # Six LLM calls (one per role) through the existing Plurals Agent shim.
    assert len(backend.calls) == 6
    architect_calls = [
        call for call in backend.calls
        if "<!-- role: question_architect -->" in "\n".join(
            message["content"] for message in call["messages"]
            if message["role"] == "system")
    ]
    assert len(architect_calls) == 1
    assert "PAIR CONTRACT (q_pos / q_neg)" in "\n".join(
        message["content"] for message in architect_calls[0]["messages"])


def test_snap_evidence_quote_repairs_model_normalisation_and_ellipsis():
    answer = (
        "Δεν έχω διδάξει ποτέ σε ιδιωτικό πανεπιστήμιο. "
        "Μιλάω αυτή τη στιγμή σαν καθηγητής πανεπιστημίου, "
        "πραγματικά."
    )
    snapped = snap_evidence_quote(
        answer,
        "«Δεν εχω διδαξει ποτε σε ιδιωτικο πανεπιστημιο… "
        "μιλαω αυτη τη στιγμη σαν καθηγητης πανεπιστημιου»",
    )
    assert snapped is not None
    assert snapped in answer
    assert "Δεν έχω διδάξει ποτέ" in snapped
    assert "καθηγητής πανεπιστημίου" in snapped
    # Exact quotes are preserved; wrappers are stripped.
    assert snap_evidence_quote(
        answer, "«Μιλάω αυτή τη στιγμή σαν καθηγητής πανεπιστημίου»"
    ) == "Μιλάω αυτή τη στιγμή σαν καθηγητής πανεπιστημίου"
    # A dropped internal word still snaps to the minimal source span.
    dropped = snap_evidence_quote(
        answer, "Δεν έχω ποτέ σε ιδιωτικό πανεπιστήμιο"
    )
    assert dropped == "Δεν έχω διδάξει ποτέ σε ιδιωτικό πανεπιστήμιο"
    # A genuine paraphrase is not silently accepted.
    assert snap_evidence_quote(
        answer, "Δεν δίδαξα ποτέ σε ιδιωτικό πανεπιστήμιο"
    ) is None


def test_six_role_runner_repairs_non_verbatim_evidence_quotes(
        varoufakis_fixture):
    from answer_reframing_pipeline.pipeline import build_dry_run_backend

    answer = varoufakis_fixture["text"]
    chunk = SpeechChunk(
        chunk_id="grpar-20230510-varoufakis-t052-c01",
        speaker_id="grpar-c52fa83c38",
        speaker_name="Γιάνης Βαρουφάκης",
        text=answer,
        session_id="debate-2023-05-10",
        date="2023-05-10",
        topic="Παιδεία – ιδιωτικά πανεπιστήμια",
        score=0.94,
    )
    backend = build_dry_run_backend(answer)
    excluded = backend.payloads["question_architect"][
        "excluded_rhetorical_items"]
    quote_words = excluded[0]["evidence_quote"].split()
    assert len(quote_words) >= 4
    # Simulate a common model glitch: guillemets + an ellipsis joining two
    # fragments (dropping the middle words) + accent/case normalisation.
    excluded[0]["evidence_quote"] = (
        "«"
        + " ".join(quote_words[:2])
        + "…"
        + " ".join(quote_words[-2:])
        + "»"
    )
    coding = backend.payloads["stance_coder"]["codings"]
    coding[0]["evidence"] = (
        "«" + " ".join(coding[0]["evidence"].split()[:3]) + "»"
    )
    questionnaire = run_questionnaire(
        [chunk],
        job_id="va_repair_job",
        backend=backend,
        model="dry-run-reverse-question",
        seed=20261221,
    )
    assert questionnaire.job_id == "va_repair_job"
    assert len(questionnaire.questions) == 10
    assert len(backend.calls) == 6
    for item in questionnaire.excluded_rhetorical_items:
        assert item.evidence_quote in answer


# ── RAG search wrapper (mocked Qdrant store) ─────────────────────────────


class FakeRagStore:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.search_calls = []
        self.list_calls = []

    def search(self, query, *, agent_id, top_k=None, topic="", **kwargs):
        self.search_calls.append({
            "query": query,
            "agent_id": agent_id,
            "top_k": top_k,
            "topic": topic,
        })
        return self.chunks[:top_k]

    def list_chunks(self, agent_id):
        self.list_calls.append(agent_id)
        return list(self.chunks)


def _fake_chunk(chunk_id="grpar-1", speaker_id="grpar-93cf97c1bf",
                speaker_name="Κυριάκος Μητσοτάκης", topic="Παιδεία",
                text="Η δημόσια παιδεία χρειάζεται ενίσχυση.",
                session_date="2023-05-10", score=0.87):
    return SimpleNamespace(
        chunk_id=chunk_id,
        agent_id="kyriakos_mitsotakis_agent",
        topic=topic,
        stance="speech",
        text=text,
        metadata={
            "speaker_id": speaker_id,
            "speaker_name": speaker_name,
            "session_id": "sess-1",
            "session_date": session_date,
            "topic": topic,
        },
        score=score,
    )


def test_leaders_yaml_resolves_aliases_and_agent_ids():
    leaders = load_leaders()
    assert {"mitsotakis", "tsipras", "androulakis",
            "koutsoumpas", "velopoulos", "varoufakis"} <= set(leaders)
    assert resolve_leader("Μητσοτάκης").agent_id == "kyriakos_mitsotakis_agent"
    assert resolve_leader("kyriakos_mitsotakis_agent").key == "mitsotakis"
    assert resolve_leader("grpar-136724aef5").key == "tsipras"
    assert resolve_leader("unknown-person") is None


def test_rag_search_wraps_qdrant_by_speaker_topic_keyword():
    store = FakeRagStore([
        _fake_chunk(),
        _fake_chunk(
            chunk_id="grpar-2",
            text="Άλλη ομιλία για την οικονομία.",
            topic="Οικονομία",
            speaker_id="grpar-93cf97c1bf",
        ),
    ])
    seen_agent_ids = []
    client = RagSearchClient(
        user_id="Panos",
        store_factory=lambda agent_id: (
            seen_agent_ids.append(agent_id) or store),
    )
    chunks = client.search_speaker(
        "Μητσοτάκης",
        query="δημόσια παιδεία",
        topic="Παιδεία",
        keyword="παιδεία",
        top_k=3,
    )
    assert seen_agent_ids == ["kyriakos_mitsotakis_agent"]
    assert len(store.search_calls) == 1
    call = store.search_calls[0]
    assert call["agent_id"] == "kyriakos_mitsotakis_agent"
    assert call["query"] == "δημόσια παιδεία"
    assert call["topic"] == "Παιδεία"
    assert call["top_k"] == 20  # widened for lexical post-filtering
    assert len(chunks) == 1
    speech = chunks[0]
    assert speech.chunk_id == "grpar-1"
    assert speech.speaker_id == "grpar-93cf97c1bf"
    assert speech.speaker_name == "Κυριάκος Μητσοτάκης"
    assert speech.session_id == "sess-1"
    assert speech.date == "2023-05-10"
    assert speech.topic == "Παιδεία"
    assert speech.score == 0.87


def test_rag_search_lists_by_topic_and_filters_exact_corpus_speaker():
    store = FakeRagStore([
        _fake_chunk(),
        _fake_chunk(
            chunk_id="grpar-3",
            speaker_id="grpar-other",
            topic="Οικονομία",
            text="Κείμενο άλλου ομιλητή.",
        ),
    ])
    client = RagSearchClient(
        user_id="Panos", store_factory=lambda agent_id: store)

    listed = client.search_speaker("mitsotakis", topic="παιδ", top_k=5)
    assert store.list_calls == ["kyriakos_mitsotakis_agent"]
    assert [chunk.chunk_id for chunk in listed] == ["grpar-1"]

    exact = client.search_speaker(
        "grpar-93cf97c1bf", query="παιδεία", top_k=5)
    assert store.search_calls[-1]["agent_id"] == "kyriakos_mitsotakis_agent"
    assert [chunk.chunk_id for chunk in exact] == ["grpar-1"]

    with pytest.raises(ValueError):
        client.search_speaker("  ", query="x")
    with pytest.raises(ValueError):
        client.search_speaker("mitsotakis", query="x", top_k=0)


# ── Async job manager and API router ─────────────────────────────────────


def _sample_questionnaire(job_id: str) -> Questionnaire:
    return Questionnaire(
        job_id=job_id,
        source_chunk_ids=["chunk-1"],
        speaker_id="grpar-93cf97c1bf",
        questions=[
            ReverseQuestion(
                id="Q1",
                q_pos="Πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
                q_neg="Δεν πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
                politician_stance=1.0,
                ideological_salience=0.9,
                claim_category="ideological_policy",
                textual_evidence="Η ουσία εδώ είναι η ενίσχυση του Δημόσιου Πανεπιστημίου.",
            )
        ],
        excluded_rhetorical_items=[],
        auditor_faithfulness=0.9,
    )


def _sample_chunk() -> SpeechChunk:
    return SpeechChunk(
        chunk_id="chunk-1",
        speaker_id="grpar-93cf97c1bf",
        speaker_name="Κυριάκος Μητσοτάκης",
        text="Η ουσία εδώ είναι η ενίσχυση του Δημόσιου Πανεπιστημίου.",
        session_id="sess-1",
        date="2023-05-10",
        topic="Παιδεία",
        score=0.9,
    )


def test_api_lists_leaders_from_yaml():
    manager = QuestionnaireJobManager(
        runner=lambda chunks, *, job_id, on_stage: _sample_questionnaire(job_id),
        persist=False)
    app = FastAPI()
    app.include_router(create_router(job_manager=manager))
    try:
        with TestClient(app) as client:
            response = client.get("/api/v1/voter-alignment/leaders")
        assert response.status_code == 200
        by_key = {item["key"]: item for item in response.json()["leaders"]}
        assert "mitsotakis" in by_key
        assert by_key["mitsotakis"]["display_name"] == "Κυριάκος Μητσοτάκης"
        assert (
            by_key["mitsotakis"]["agent_id"]
            == "kyriakos_mitsotakis_agent"
        )
        assert "grpar-93cf97c1bf" in by_key["mitsotakis"]["speaker_ids"]
    finally:
        manager.shutdown(wait=True)


def test_settings_default_to_gemma_and_env_override(monkeypatch):
    monkeypatch.delenv("PLURALS_VOTER_LLM_PROFILE", raising=False)
    assert Settings.from_env().llm_profile == "gemma"
    monkeypatch.setenv("PLURALS_VOTER_LLM_PROFILE", "qwen")
    assert Settings.from_env().llm_profile == "qwen"


def test_api_template_preloaded_questionnaire_and_evaluate():
    app = FastAPI()
    app.include_router(create_router())
    with TestClient(app) as client:
        template = client.get("/api/v1/voter-alignment/template")
        assert template.status_code == 200
        body = template.json()
        questionnaire = body["questionnaire"]
        assert questionnaire["job_id"] == "va_template"
        assert len(questionnaire["questions"]) == 10
        assert len(body["source_chunks"]) == 1
        assert (
            body["source_chunks"][0]["chunk_id"]
            in questionnaire["source_chunk_ids"]
        )
        assert questionnaire["questions"][0]["id"] == "Q1"

        evaluated = client.post(
            "/api/v1/voter-alignment/template/evaluate",
            json={
                "answers": [
                    {"question_id": "Q1", "response": "NO"},
                    {"question_id": "Q2", "response": "YES"},
                    {"question_id": "Q3", "response": "SKIP"},
                ],
                "include_rationale_similarity": False,
            },
        )
        assert evaluated.status_code == 200
        metrics = evaluated.json()
        assert metrics["n_total"] == 10
        assert metrics["n_answered"] == 2
        assert metrics["n_skipped"] == 1
        assert metrics["n_missing"] == 7
        assert metrics["coverage"] == 0.2
        assert metrics["mae_w"] == 0.0
        assert metrics["a_idx"] == 100.0
        assert metrics["same_sign_polarity_agreement"] == 100.0


def test_job_manager_dedups_active_chunks_and_surfaces_stages():
    started = threading.Event()
    release = threading.Event()
    calls = []

    def runner(chunks, *, job_id, on_stage, on_stage_output=None):
        calls.append((job_id, [chunk.chunk_id for chunk in chunks]))
        on_stage("reframer_a")
        if on_stage_output is not None:
            on_stage_output("reframer_a", {"explicit_positions": []})
        started.set()
        if not release.wait(5.0):
            raise RuntimeError("test release timeout")
        on_stage("stance_coder")
        if on_stage_output is not None:
            on_stage_output("stance_coder", {"codings": []})
        return _sample_questionnaire(job_id)

    manager = QuestionnaireJobManager(runner=runner, persist=False)
    chunk = _sample_chunk()
    try:
        first = manager.submit([chunk])
        assert first.deduplicated is False
        assert first.job.status == "pending"
        assert started.wait(2.0)
        running = manager.get_job(first.job.job_id)
        assert running.status == "running"
        assert running.current_stage == "reframer_a"
        assert running.chunk_hash == chunk_id_hash([chunk])
        assert [item.stage for item in running.stage_outputs] == [
            "reframer_a"]
        assert running.stage_outputs[0].output == {"explicit_positions": []}
        assert running.stage_outputs[0].duration_ms is not None

        second = manager.submit([chunk.model_copy()])
        assert second.deduplicated is True
        assert second.job.job_id == first.job.job_id
        assert len(calls) == 1

        release.set()
        done = manager.wait(first.job.job_id, timeout=5.0)
        assert done.status == "completed"
        assert done.current_stage == "completed"
        assert done.questionnaire is not None
        assert done.questionnaire.job_id == first.job.job_id
        assert done.error is None
        assert [item.stage for item in done.stage_outputs] == [
            "reframer_a", "stance_coder"]

        # Terminal jobs release the dedup slot: a retry starts a new job.
        third = manager.submit([chunk])
        assert third.deduplicated is False
        assert third.job.job_id != first.job.job_id
        assert manager.wait(third.job.job_id, timeout=5.0).status == "completed"
        assert len(calls) == 2
    finally:
        release.set()
        manager.shutdown(wait=True)


def test_job_manager_records_failure_and_persists_terminal_jobs(tmp_path):
    def failing_runner(chunks, *, job_id, on_stage):
        on_stage("reframer_a")
        raise RuntimeError("LLM timeout")

    manager = QuestionnaireJobManager(runner=failing_runner, persist=False)
    try:
        submitted = manager.submit([_sample_chunk()])
        failed = manager.wait(submitted.job.job_id, timeout=5.0)
        assert failed.status == "failed"
        assert failed.current_stage == "failed"
        assert "LLM timeout" in (failed.error or "")
        assert failed.questionnaire is None
    finally:
        manager.shutdown(wait=True)

    def quick_runner(chunks, *, job_id, on_stage, on_stage_output=None):
        on_stage("reframer_a")
        if on_stage_output is not None:
            on_stage_output("reframer_a", {"explicit_positions": []})
        return _sample_questionnaire(job_id)

    jobs_dir = tmp_path / "jobs"
    first_manager = QuestionnaireJobManager(
        runner=quick_runner, jobs_dir=jobs_dir, persist=True)
    try:
        submitted = first_manager.submit([_sample_chunk()])
        completed = first_manager.wait(submitted.job.job_id, timeout=5.0)
        assert completed.status == "completed"
        assert (jobs_dir / f"{completed.job_id}.json").is_file()
    finally:
        first_manager.shutdown(wait=True)

    reloaded = QuestionnaireJobManager(
        jobs_dir=jobs_dir, persist=True, load_persisted=True)
    try:
        loaded = reloaded.get_job(completed.job_id)
        assert loaded.status == "completed"
        assert loaded.questionnaire is not None
        assert loaded.questionnaire.questions[0].id == "Q1"
        assert [item.stage for item in loaded.stage_outputs] == ["reframer_a"]
        with pytest.raises(KeyError):
            reloaded.get_job("does-not-exist")
    finally:
        reloaded.shutdown(wait=True)


def test_api_generate_returns_202_dedups_and_exposes_questionnaire():
    started = threading.Event()
    release = threading.Event()

    def runner(chunks, *, job_id, on_stage, on_stage_output=None):
        on_stage("reframer_a")
        if on_stage_output is not None:
            on_stage_output("reframer_a", {"explicit_positions": []})
        started.set()
        if not release.wait(5.0):
            raise RuntimeError("test release timeout")
        on_stage("stance_coder")
        if on_stage_output is not None:
            on_stage_output("stance_coder", {"codings": []})
        return _sample_questionnaire(job_id)

    manager = QuestionnaireJobManager(runner=runner, persist=False)
    fake_store = FakeRagStore([_fake_chunk()])
    search_client = RagSearchClient(
        user_id="Panos", store_factory=lambda agent_id: fake_store)
    app = FastAPI()
    app.include_router(create_router(
        job_manager=manager, search_client=search_client))
    chunk = _sample_chunk()
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/voter-alignment/generate",
                json={"chunk": chunk.model_dump(mode="json")},
            )
            assert response.status_code == 202
            payload = response.json()
            job_id = payload["job_id"]
            assert payload["status"] == "pending"
            assert payload["deduplicated"] is False

            duplicate = client.post(
                "/api/v1/voter-alignment/generate",
                json={"chunks": [chunk.model_dump(mode="json")]},
            )
            assert duplicate.status_code == 202
            assert duplicate.json()["job_id"] == job_id
            assert duplicate.json()["deduplicated"] is True

            assert started.wait(2.0)
            running = client.get(
                f"/api/v1/voter-alignment/jobs/{job_id}")
            assert running.status_code == 200
            assert running.json()["status"] == "running"
            assert running.json()["current_stage"] == "reframer_a"
            assert running.json()["questionnaire"] is None
            assert [
                item["stage"] for item in running.json()["stage_outputs"]
            ] == ["reframer_a"]

            release.set()
            manager.wait(job_id, timeout=5.0)
            finished = client.get(
                f"/api/v1/voter-alignment/jobs/{job_id}")
            assert finished.status_code == 200
            body = finished.json()
            assert body["status"] == "completed"
            assert body["current_stage"] == "completed"
            assert [
                item["stage"] for item in body["stage_outputs"]
            ] == ["reframer_a", "stance_coder"]
            assert body["stage_outputs"][0]["output"] == {
                "explicit_positions": []}
            assert body["questionnaire"]["job_id"] == job_id
            assert body["questionnaire"]["questions"][0]["id"] == "Q1"

            missing = client.get(
                "/api/v1/voter-alignment/jobs/va_missing")
            assert missing.status_code == 404

            search = client.post("/api/v1/voter-alignment/search", json={
                "speaker_id": "mitsotakis",
                "query": "δημόσια παιδεία",
                "top_k": 3,
            })
            assert search.status_code == 200
            assert search.json()["count"] == 1
            assert search.json()["chunks"][0]["chunk_id"] == "grpar-1"

            evaluated = client.post(
                "/api/v1/voter-alignment/evaluate",
                json={
                    "job_id": job_id,
                    "answers": [
                        {"question_id": "Q1", "response": "YES"},
                    ],
                },
            )
            assert evaluated.status_code == 200
            metrics = evaluated.json()
            assert metrics["n_total"] == 1
            assert metrics["n_answered"] == 1
            assert metrics["coverage"] == 1.0
            assert metrics["mae_w"] == 0.0
            assert metrics["a_idx"] == 100.0
            assert metrics["rationale_evidence_similarity"] is None
    finally:
        release.set()
        manager.shutdown(wait=True)
