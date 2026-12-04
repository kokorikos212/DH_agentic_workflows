"""European Parliament client, chunking and lock-aware ingestion tests.

Everything is offline: ``httpx.MockTransport`` stands in for the EP API and a
fake store stands in for Qdrant, so the suite never downloads a speech or
loads an embedding model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds the talos_src alias
from talos_src.core.parliament.europarl_client import (  # noqa: E402
    EuroparlApiClient,
    EuroparlDateError,
    parse_xml_fragment,
    validate_iso_date,
)
from talos_src.core.parliament.europarl_ingest import (  # noqa: E402
    agent_store_path_for,
    chunks_for_speech,
    ingest_europarl_speaker,
    store_is_locked,
)
from talos_src.core.rag.settings import RagSettings  # noqa: E402

ACTIVITY_ID = "MTG-PL-2021-09-14-OTH-20860000"

FRAGMENT = (
    '<oralStatements><speech>'
    '<from xml:lang="el" xml:space="preserve">'
    '<person refersTo="epdata:person/125110">Νίκος Ανδρουλάκης</person>'
    '(<organization>S&amp;D</organization>).</from>'
    '<blockContainer>'
    '<p xml:space="preserve">Κύριε Πρόεδρε, η κλιματική αλλαγή απαιτεί '
    'ευρωπαϊκή πολιτική προστασία.</p>'
    '<p>Η Ελλάδα χρειάζεται ένα σύγχρονο σχέδιο αποκατάστασης.</p>'
    '</blockContainer></speech></oralStatements>'
)

MEP_PAYLOAD = {
    "data": [
        {
            "id": "person/125110",
            "identifier": "125110",
            "label": "Nikos ANDROULAKIS",
            "familyName": "Androulakis",
            "givenName": "Nikos",
            "sortLabel": "ANDROULAKIS",
            "officialFamilyName": "Ανδρουλάκης",
            "officialGivenName": "Νίκος",
        },
        {
            "id": "person/999999",
            "identifier": "999999",
            "label": "Other PERSON",
            "familyName": "Person",
            "givenName": "Other",
        },
    ]
}

LIST_PAYLOAD = {
    "data": [
        {
            "id": f"eli/dl/event/{ACTIVITY_ID}",
            "activity_id": ACTIVITY_ID,
            "activity_date": "2021-09-14",
            "activity_label": {
                "en": "Natural disasters and EU civil protection (debate)"
            },
            "had_activity_type": "def/ep-activities/PLENARY_DEBATE_SPEECH",
            "recorded_in_a_realization_of": [{
                "identifier": "CRE-9-2021-09-14-OTH-20860000",
                "originalLanguage": [
                    "http://publications.europa.eu/resource/authority/"
                    "language/ELL"
                ],
            }],
        }
    ]
}

DETAIL_PAYLOAD = {
    "data": [{
        "activity_id": ACTIVITY_ID,
        "activity_date": "2021-09-14",
        "activity_label": {"el": "Φυσικές καταστροφές (συζήτηση)"},
        "had_activity_type": "def/ep-activities/PLENARY_DEBATE_SPEECH",
        "recorded_in_a_realization_of": [{
            "identifier": "CRE-9-2021-09-14-OTH-20860000",
            "originalLanguage": [
                "http://publications.europa.eu/resource/authority/language/ELL"
            ],
            "api:xmlFragment": {"el": FRAGMENT},
        }],
    }]
}


class FakeApi:
    def __init__(self, *, list_payload=None, detail_payload=None):
        self.list_payload = list_payload or LIST_PAYLOAD
        self.detail_payload = detail_payload or DETAIL_PAYLOAD
        self.calls: List[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.calls.append(path)
        if path.endswith("/meps"):
            return httpx.Response(200, json=MEP_PAYLOAD)
        if path.endswith("/speeches"):
            return httpx.Response(200, json=self.list_payload)
        if "/speeches/" in path:
            return httpx.Response(200, json=self.detail_payload)
        return httpx.Response(404, json={"error": "not found"})


def _client(tmp_path: Path, fake: FakeApi) -> EuroparlApiClient:
    return EuroparlApiClient(
        cache_dir=tmp_path,
        transport=httpx.MockTransport(fake.handler),
        min_interval_sec=0,
        max_retries=0,
    )


def test_strict_dates_reject_undated_and_impossible_values():
    assert validate_iso_date("2021-09-14") == "2021-09-14"
    with pytest.raises(EuroparlDateError):
        validate_iso_date("2021-9-14")
    with pytest.raises(EuroparlDateError):
        validate_iso_date("2021-02-30")
    with pytest.raises(EuroparlDateError):
        validate_iso_date("")


def test_parse_xml_fragment_keeps_text_and_provenance():
    text, speaker, party = parse_xml_fragment(FRAGMENT)
    assert "κλιματική αλλαγή" in text
    assert "σχέδιο αποκατάστασης" in text
    assert "organization" not in text
    assert speaker == "Νίκος Ανδρουλάκης"
    assert party == "S&D"


def test_resolve_mep_folds_names_and_caches(tmp_path):
    fake = FakeApi()
    client = _client(tmp_path, fake)
    try:
        candidates = client.resolve_mep("Nikos Androulakis")
        assert candidates[0]["person_id"] == "125110"
        assert candidates[0]["label"] == "Nikos ANDROULAKIS"
        assert len(fake.calls) == 1
        # The second lookup is served from meps.json.
        client.resolve_mep("Ανδρουλάκης")
        assert len(fake.calls) == 1
    finally:
        client.close()


def test_iter_speeches_fetches_text_and_reuses_cache(tmp_path):
    fake = FakeApi()
    client = _client(tmp_path, fake)
    try:
        first = list(client.iter_speeches(
            "125110", date_start="2021-01-01", date_end="2021-12-31",
            cache_key="agent"))
        assert len(first) == 1
        speech = first[0]
        assert speech["sitting_date"] == "2021-09-14"
        assert speech["original_language"] == "el"
        assert speech["party"] == "S&D"
        assert speech["chamber"] == "European Parliament"
        assert speech["record_id"].startswith("epar-20210914-")
        assert "κλιματική αλλαγή" in speech["text"]
        detail_calls = [path for path in fake.calls if "/speeches/" in path]
        assert len(detail_calls) == 1

        second = list(client.iter_speeches(
            "125110", date_start="2021-01-01", date_end="2021-12-31",
            cache_key="agent"))
        assert second == first
        assert fake.calls.count("/api/v2/speeches") == 1
        assert [path for path in fake.calls if "/speeches/" in path] == \
            detail_calls
    finally:
        client.close()


def test_date_scoped_iteration_does_not_prune_the_cache(tmp_path):
    second_id = "MTG-PL-2022-09-14-OTH-99999999"
    list_payload = {"data": [
        dict(LIST_PAYLOAD["data"][0]),
        {
            **LIST_PAYLOAD["data"][0],
            "id": f"eli/dl/event/{second_id}",
            "activity_id": second_id,
            "activity_date": "2022-09-14",
        },
    ]}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/speeches"):
            return httpx.Response(200, json=list_payload)
        if path.endswith(ACTIVITY_ID) or path.endswith(second_id):
            detail = json.loads(json.dumps(DETAIL_PAYLOAD))
            detail["data"][0]["activity_id"] = path.rsplit("/", 1)[-1]
            detail["data"][0]["activity_date"] = (
                "2021-09-14" if path.endswith(ACTIVITY_ID) else "2022-09-14")
            return httpx.Response(200, json=detail)
        return httpx.Response(404, json={"error": "not found"})

    client = EuroparlApiClient(
        cache_dir=tmp_path,
        transport=httpx.MockTransport(handler),
        min_interval_sec=0,
        max_retries=0,
    )
    try:
        first = list(client.iter_speeches(
            "125110", date_start="2020-01-01", date_end="2022-12-31",
            cache_key="agent"))
        assert len(first) == 2
        later = list(client.iter_speeches(
            "125110", date_start="2023-01-01", date_end="2023-12-31",
            cache_key="agent"))
        assert later == []
        cached = [json.loads(line) for line in
                  (tmp_path / "agent.jsonl").read_text(
                      encoding="utf-8").splitlines() if line.strip()]
        assert len(cached) == 2
        # A bounded cache cannot answer an unbounded request as if the
        # person had no earlier speeches.
        blank = list(client.iter_speeches("125110", cache_key="agent"))
        assert len(blank) == 2
    finally:
        client.close()


def test_iter_speeches_skips_undated_and_procedural_records(tmp_path):
    undated = {
        "data": [
            {
                "activity_id": "MTG-PL-2021-09-14-OTH-UNDATED",
                "activity_date": "",
                "activity_label": {"en": "Undated"},
                "had_activity_type": "def/ep-activities/PLENARY_DEBATE_SPEECH",
            },
            {
                "activity_id": "MTG-PL-2021-09-14-OTH-CHAIR",
                "activity_date": "2021-09-14",
                "activity_label": {"en": "Chair"},
                "had_activity_type": "def/ep-activities/MEETING_NAME_CHAIR",
            },
        ]
    }
    fake = FakeApi(list_payload=undated)
    client = _client(tmp_path, fake)
    try:
        rows = list(client.iter_speeches("125110", cache_key="agent"))
        assert rows == []
        assert not [path for path in fake.calls if "/speeches/" in path]
    finally:
        client.close()


def test_chunking_uses_stable_ep_ids_and_metadata():
    speech = {
        "record_id": "epar-20210914-abcdef12",
        "base_chunk_id": "epar-20210914-abcdef12",
        "activity_id": ACTIVITY_ID,
        "person_id": "125110",
        "sitting_date": "2021-09-14",
        "debate_title": "Natural disasters and EU civil protection",
        "text": ("Η κλιματική αλλαγή απαιτεί ευρωπαϊκή πολιτική προστασία. "
                 * 40),
        "source_uri": "https://data.europarl.europa.eu/api/v2/speeches/x",
        "original_language": "el",
        "speaker_name": "Nikos Androulakis",
        "party": "S&D",
        "stance": "speech",
    }
    chunks = chunks_for_speech(speech, "nikolaos_androulakis_agent")
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "epar-20210914-abcdef12-c001"
    assert chunks[1].chunk_id == "epar-20210914-abcdef12-c002"
    metadata = chunks[0].metadata
    assert metadata["chamber"] == "European Parliament"
    assert metadata["sitting_date"] == "2021-09-14"
    assert metadata["ep_person_id"] == "125110"
    assert metadata["debate_title"] == speech["debate_title"]
    assert metadata["parent_chunk_id"] == speech["record_id"]
    assert metadata["context_prefix"].startswith("[Speaker: Nikos Androulakis")
    assert "Η κλιματική" in chunks[0].text


def test_store_lock_probe_detects_an_open_writer(tmp_path):
    import fcntl

    store = tmp_path / "rag" / "qdrant"
    store.mkdir(parents=True)
    lock = store / ".lock"
    lock.write_text("tmp lock file", encoding="utf-8")
    assert store_is_locked(store) is False
    with lock.open("r+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert store_is_locked(store) is True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    assert store_is_locked(store) is False


class FakeStore:
    def __init__(self):
        self.merged = 0
        self.closed = False

    def merge_agent(self, agent_id, chunks, *, batch_size=64):
        self.merged = len(chunks)
        return len(chunks)

    def count(self, agent_id=""):
        return self.merged

    def close(self):
        self.closed = True


def _speech() -> Dict[str, Any]:
    return {
        "record_id": "epar-20210914-abcdef12",
        "base_chunk_id": "epar-20210914-abcdef12",
        "activity_id": ACTIVITY_ID,
        "person_id": "125110",
        "sitting_date": "2021-09-14",
        "debate_title": "Natural disasters and EU civil protection",
        "text": "Η κλιματική αλλαγή απαιτεί ευρωπαϊκή πολιτική προστασία. " * 20,
        "source_uri": "https://data.europarl.europa.eu/api/v2/speeches/x",
        "original_language": "el",
        "speaker_name": "Nikos Androulakis",
        "party": "S&D",
        "stance": "speech",
    }


class FakeSpeechClient:
    def iter_speeches(self, person_id, **kwargs):
        yield _speech()


def test_ingest_merges_into_the_supplied_store(tmp_path):
    project = tmp_path / "data" / "users" / "alice" / "projects" / "pilot"
    project.mkdir(parents=True)
    store = FakeStore()
    result = ingest_europarl_speaker(
        agent_id="nikolaos_androulakis_agent",
        person_id="125110",
        project_dir=project,
        user_id="alice",
        client=FakeSpeechClient(),
        store=store,
        settings=RagSettings(),
        write_project_store=False,
        index_for_search=False,
    )
    assert result["ok"] is True
    assert result["stored"] == result["chunks"] >= 1
    assert result["staged"] is False
    assert "raw/europarl" in result["raw_jsonl"]
    assert Path(result["raw_jsonl"]).is_file()
    assert Path(result["stance_archive"]).is_file()
    store_path = agent_store_path_for(project, "alice", "nikolaos_androulakis_agent")
    assert str(store_path).endswith("agents/nikolaos_androulakis_agent/rag/qdrant")


def test_ingest_stages_when_store_is_locked(tmp_path, monkeypatch):
    project = tmp_path / "data" / "users" / "alice" / "projects" / "pilot"
    project.mkdir(parents=True)
    monkeypatch.setattr(
        "talos_src.core.parliament.europarl_ingest.store_is_locked",
        lambda path: True,
    )
    result = ingest_europarl_speaker(
        agent_id="nikolaos_androulakis_agent",
        person_id="125110",
        project_dir=project,
        user_id="alice",
        client=FakeSpeechClient(),
        settings=RagSettings(),
        index_for_search=False,
    )
    assert result["ok"] is True
    assert result["staged"] is True
    staged = Path(result["staged_chunks"])
    assert staged.is_file()
    assert staged.name == "nikolaos_androulakis_agent_staged.jsonl"
    assert "scripts/ingest_europarl_staged.py" in result["next_command"]
    assert "--user alice" in result["next_command"]


def test_prefer_language_keeps_original_and_selects_greek_text(tmp_path):
    list_payload = json.loads(json.dumps(LIST_PAYLOAD))
    detail_payload = json.loads(json.dumps(DETAIL_PAYLOAD))
    for payload in (list_payload["data"][0], detail_payload["data"][0]):
        payload["recorded_in_a_realization_of"][0]["originalLanguage"] = [
            "http://publications.europa.eu/resource/authority/language/ENG"
        ]
    fake = FakeApi(list_payload=list_payload, detail_payload=detail_payload)
    client = _client(tmp_path, fake)
    try:
        rows = list(client.iter_speeches(
            "125110", prefer_language="el", cache_key="pref"))
        assert len(rows) == 1
        assert rows[0]["original_language"] == "en"
        assert rows[0]["text_language"] == "el"
        assert rows[0]["preferred_language"] == "el"
        assert "κλιματική αλλαγή" in rows[0]["text"]
    finally:
        client.close()
