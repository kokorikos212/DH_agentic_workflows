"""Saving a reviewed Turtle graph into the user's sandbox ``graphs/`` folder."""

import shutil
import sys
from pathlib import Path

from src.config import config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds engine roots + loads talos_src
from app import talos_src  # noqa: E402,F401

TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:P1 a ibis:Position ; rdfs:label "Fund the plan" .
"""


def _user_dir(user_id: str):
    return config.project_root / "data" / "users" / user_id


def _make_user(user_id: str) -> None:
    (_user_dir(user_id) / "graphs").mkdir(parents=True, exist_ok=True)


def _cleanup(user_id: str) -> None:
    shutil.rmtree(_user_dir(user_id), ignore_errors=True)


class TestSaveUserGraph:
    def test_ttl_lands_in_the_users_graphs_folder(self):
        from talos_src.core.discourse_graph import save_user_graph

        _make_user("save-test-user")
        try:
            result = save_user_graph(
                "save-test-user", "assembly_deliberation", TTL)
            assert result["ok"] is True
            assert result["rel_path"].startswith("graphs/")
            saved = _user_dir("save-test-user") / result["rel_path"]
            assert saved.read_text(encoding="utf-8") == TTL
        finally:
            _cleanup("save-test-user")

    def test_filename_names_the_project(self):
        from talos_src.core.discourse_graph import save_user_graph

        _make_user("save-test-user")
        try:
            result = save_user_graph(
                "save-test-user", "assembly_deliberation", TTL)
            assert "assembly_deliberation" in result["rel_path"]
        finally:
            _cleanup("save-test-user")

    def test_repeated_saves_do_not_overwrite(self):
        from talos_src.core.discourse_graph import save_user_graph

        _make_user("save-test-user")
        try:
            first = save_user_graph("save-test-user", "proj", TTL)
            second = save_user_graph("save-test-user", "proj", TTL)
            assert first["ok"] and second["ok"]
            assert first["rel_path"] != second["rel_path"]
            assert len(list((_user_dir("save-test-user") / "graphs").glob("*.ttl"))) == 2
        finally:
            _cleanup("save-test-user")

    def test_unknown_user_folder_is_not_created(self):
        from talos_src.core.discourse_graph import save_user_graph

        result = save_user_graph("no-such-user", "proj", TTL)
        assert result["ok"] is False
        assert not _user_dir("no-such-user").exists()

    def test_traversal_user_id_is_rejected(self):
        from talos_src.core.discourse_graph import save_user_graph

        result = save_user_graph("../escape", "proj", TTL)
        assert result["ok"] is False
        assert not (config.project_root / "data" / "escape").exists()

    def test_empty_ttl_is_rejected(self):
        from talos_src.core.discourse_graph import save_user_graph

        _make_user("save-test-user")
        try:
            result = save_user_graph("save-test-user", "proj", "   ")
            assert result["ok"] is False
            assert not list((_user_dir("save-test-user") / "graphs").glob("*.ttl"))
        finally:
            _cleanup("save-test-user")


class TestRevealUserGraph:
    """The Save button's second half: show the folder that received the file."""

    def _save(self, user_id: str = "reveal-test-user"):
        from talos_src.core.discourse_graph import save_user_graph

        _make_user(user_id)
        return save_user_graph(user_id, "assembly_deliberation", TTL)

    def test_opens_the_folder_that_holds_the_saved_graph(self, monkeypatch):
        import talos_src.core.discourse_graph.storage as storage

        try:
            saved = self._save()
            opened = []
            monkeypatch.setattr(
                storage, "open_folder",
                lambda path: (opened.append(path), (True, ""))[1])
            result = storage.reveal_user_graph(
                "reveal-test-user", saved["rel_path"])
            assert result["ok"] is True
            assert opened == [(_user_dir("reveal-test-user") / "graphs").resolve()]
        finally:
            _cleanup("reveal-test-user")

    def test_reports_an_opener_failure_without_losing_the_save(self, monkeypatch):
        import talos_src.core.discourse_graph.storage as storage

        try:
            saved = self._save()
            monkeypatch.setattr(
                storage, "open_folder",
                lambda path: (False, "xdg-open is not installed"))
            result = storage.reveal_user_graph(
                "reveal-test-user", saved["rel_path"])
            assert result == {
                "ok": False, "error": "xdg-open is not installed"}
            assert (_user_dir("reveal-test-user") / saved["rel_path"]).exists()
        finally:
            _cleanup("reveal-test-user")

    def test_rejects_a_path_outside_graphs(self, monkeypatch):
        import talos_src.core.discourse_graph.storage as storage

        _make_user("reveal-test-user")
        try:
            opened = []
            monkeypatch.setattr(
                storage, "open_folder",
                lambda path: (opened.append(path), (True, ""))[1])
            result = storage.reveal_user_graph(
                "reveal-test-user", "documents/transcript.md")
            assert result["ok"] is False
            assert not opened
        finally:
            _cleanup("reveal-test-user")

    def test_rejects_traversal_in_the_graph_path(self, monkeypatch):
        import talos_src.core.discourse_graph.storage as storage

        _make_user("reveal-test-user")
        try:
            opened = []
            monkeypatch.setattr(
                storage, "open_folder",
                lambda path: (opened.append(path), (True, ""))[1])
            result = storage.reveal_user_graph(
                "reveal-test-user", "graphs/../../escape.ttl")
            assert result["ok"] is False
            assert not opened
        finally:
            _cleanup("reveal-test-user")

    def test_unknown_user_is_rejected_without_creating_a_folder(self, monkeypatch):
        import talos_src.core.discourse_graph.storage as storage

        opened = []
        monkeypatch.setattr(
            storage, "open_folder",
            lambda path: (opened.append(path), (True, ""))[1])
        result = storage.reveal_user_graph(
            "reveal-no-such-user", "graphs/whatever.ttl")
        assert result["ok"] is False
        assert not opened
        assert not _user_dir("reveal-no-such-user").exists()

    def test_missing_graph_is_rejected(self, monkeypatch):
        import talos_src.core.discourse_graph.storage as storage

        _make_user("reveal-test-user")
        try:
            opened = []
            monkeypatch.setattr(
                storage, "open_folder",
                lambda path: (opened.append(path), (True, ""))[1])
            result = storage.reveal_user_graph(
                "reveal-test-user", "graphs/never_saved.ttl")
            assert result["ok"] is False
            assert not opened
        finally:
            _cleanup("reveal-test-user")


class TestSaveGraphEndpoint:
    def test_endpoint_saves_the_graph(self):
        from fastapi.testclient import TestClient

        import app as studio

        _make_user("save-test-user")
        try:
            client = TestClient(studio.app)
            response = client.post("/api/graphs/save", json={
                "user_id": "save-test-user",
                "project_id": "assembly_deliberation",
                "ttl": TTL,
            })
            body = response.json()
            assert response.status_code == 200
            assert body["ok"] is True
            assert body["rel_path"].startswith("graphs/")
            saved = _user_dir("save-test-user") / body["rel_path"]
            assert saved.read_text(encoding="utf-8") == TTL
        finally:
            _cleanup("save-test-user")

    def test_endpoint_reports_a_missing_graph_as_json(self):
        from fastapi.testclient import TestClient

        import app as studio

        _make_user("save-test-user")
        try:
            client = TestClient(studio.app)
            response = client.post("/api/graphs/save", json={
                "user_id": "save-test-user", "project_id": "proj", "ttl": ""})
            assert response.status_code == 200
            assert response.json()["ok"] is False
            assert response.json()["error"]
        finally:
            _cleanup("save-test-user")


class TestRevealGraphEndpoint:
    def test_endpoint_opens_the_folder_after_a_save(self, monkeypatch):
        from fastapi.testclient import TestClient

        import app as studio
        import talos_src.core.discourse_graph.storage as storage

        _make_user("reveal-test-user")
        try:
            client = TestClient(studio.app)
            saved = client.post("/api/graphs/save", json={
                "user_id": "reveal-test-user",
                "project_id": "assembly_deliberation",
                "ttl": TTL,
            }).json()
            opened = []
            monkeypatch.setattr(
                storage, "open_folder",
                lambda path: (opened.append(path), (True, ""))[1])
            response = client.post("/api/graphs/reveal", json={
                "user_id": "reveal-test-user",
                "rel_path": saved["rel_path"],
            })
            body = response.json()
            assert response.status_code == 200
            assert body["ok"] is True
            assert opened == [(_user_dir("reveal-test-user") / "graphs").resolve()]
        finally:
            _cleanup("reveal-test-user")

    def test_endpoint_reports_a_refused_path_as_json(self):
        from fastapi.testclient import TestClient

        import app as studio

        _make_user("reveal-test-user")
        try:
            client = TestClient(studio.app)
            response = client.post("/api/graphs/reveal", json={
                "user_id": "reveal-test-user",
                "rel_path": "documents/transcript.md",
            })
            assert response.status_code == 200
            body = response.json()
            assert body["ok"] is False
            assert body["error"]
        finally:
            _cleanup("reveal-test-user")
