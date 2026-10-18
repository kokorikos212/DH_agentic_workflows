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
