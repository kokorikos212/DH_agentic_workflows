"""Sandboxed document read + the ingest → synthesis staging contract.

Covers the two halves of the hand-off between the Ingest Wing and the Graph
Canvas: the traversal-guarded ``GET /api/files/read`` primitive, and the
``rel_path`` document handle that ``persist_transcript`` attaches to an
ingested transcript. Without both, a finished transcription cannot be staged
for synthesis from the UI.

The traversal cases are the security-relevant ones — they assert the read
endpoint cannot be walked out of the caller's project sandbox.
"""

import sys
import shutil
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from starlette.testclient import TestClient  # noqa: E402

from talos_src.core.ingestion.service import (  # noqa: E402
    persist_transcript,
    read_sandbox_file,
)

client = TestClient(app.app)

# Deliberately distinctive ids: the suite creates a real project sandbox under
# Digital_Humanities/data/users/ and removes it again at teardown.
USER_ID = "_staging_test_user"
PROJECT_ID = "_staging_probe"
TRANSCRIPT = "Maya: Housing insecurity is the top priority.\nAlex: Rebuts."


@pytest.fixture(scope="module", autouse=True)
def sandbox():
    """Create a project sandbox with one transcript, removed afterwards."""
    from src.config import resolve_project_dir

    project_dir = resolve_project_dir(USER_ID, PROJECT_ID)
    # Written through the production helper so the test pins the real naming
    # convention rather than a hand-rolled filename.
    rel_path = persist_transcript(USER_ID, PROJECT_ID, "vidKtJZAJEtfmk",
                                  TRANSCRIPT)
    assert rel_path, "fixture transcript was not persisted"
    yield project_dir
    # Remove only the throwaway user dir this fixture created, and verify the
    # path before touching it — it is derived from a helper's return value.
    user_dir = project_dir.parent.parent
    assert user_dir.name == USER_ID, f"refusing to remove unexpected path {user_dir}"
    shutil.rmtree(user_dir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════════
# The document handle — persist_transcript
# ═══════════════════════════════════════════════════════════════════════════════


class TestPersistTranscript:
    def test_writes_document_and_returns_relative_handle(self, sandbox):
        rel_path = persist_transcript(USER_ID, PROJECT_ID, "vidKtJZAJEtfmk",
                                      TRANSCRIPT)
        assert rel_path == "documents/vidKtJZAJEtfmk_transcript.md"
        assert (sandbox / rel_path).read_text(encoding="utf-8") == TRANSCRIPT

    def test_strips_extension_before_suffixing(self, sandbox):
        """The engine appends ``_transcript.md`` to the stem, not the name."""
        rel_path = persist_transcript(USER_ID, PROJECT_ID, "clip.mp3", TRANSCRIPT)
        assert rel_path == "documents/clip_transcript.md"
        assert not (sandbox / "documents" / "clip.mp3_transcript.md").exists()

    @pytest.mark.parametrize("text", ["", "   ", "\n\t "])
    def test_empty_transcript_yields_no_handle(self, text):
        """Nothing is written, so no handle may be advertised for it."""
        assert persist_transcript(USER_ID, PROJECT_ID, "empty", text) is None

    @pytest.mark.parametrize("user,project", [("", PROJECT_ID), (USER_ID, "")])
    def test_missing_scope_yields_no_handle(self, user, project):
        assert persist_transcript(user, project, "vid", TRANSCRIPT) is None


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/files/read — serving documents out of the sandbox
# ═══════════════════════════════════════════════════════════════════════════════


def _read(rel_path: str, user_id: str = USER_ID,
          project_id: str = PROJECT_ID) -> dict:
    r = client.get("/api/files/read", params={
        "user_id": user_id, "project_id": project_id, "rel_path": rel_path})
    assert r.status_code == 200, f"expected 200, got {r.status_code}"
    return r.json()


class TestReadEndpoint:
    def test_serves_sandboxed_document(self):
        res = _read("documents/vidKtJZAJEtfmk_transcript.md")
        assert res["ok"] is True
        assert res["content"] == TRANSCRIPT
        assert res["rel_path"] == "documents/vidKtJZAJEtfmk_transcript.md"

    def test_missing_document_reports_error_not_exception(self):
        res = _read("documents/no_such_file.md")
        assert res["ok"] is False
        assert "no_such_file.md" in res["error"]

    def test_directory_is_refused(self):
        """documents/ is a directory, not a document to serve."""
        res = _read("documents")
        assert res["ok"] is False
        assert "directory" in res["error"]

    @pytest.mark.parametrize("rel_path", ["", "   "])
    def test_empty_rel_path_is_refused(self, rel_path):
        res = _read(rel_path)
        assert res["ok"] is False
        assert "rel_path" in res["error"]

    @pytest.mark.parametrize("user_id,project_id", [("", PROJECT_ID),
                                                    (USER_ID, "")])
    def test_missing_scope_is_refused(self, user_id, project_id):
        res = _read("documents/x.md", user_id, project_id)
        assert res["ok"] is False


class TestTraversalIsRejected:
    """A crafted rel_path must never reach the host filesystem."""

    @pytest.mark.parametrize("rel_path", [
        "../secret.md",
        "../../../../etc/passwd",
        "documents/../../../../../etc/passwd",
        "documents/../.env",
        "..",
        "./../..",
        "documents/./../../etc/hostname",
    ])
    def test_relative_escapes_are_refused(self, rel_path):
        res = _read(rel_path)
        assert res["ok"] is False, f"{rel_path!r} escaped the sandbox!"
        assert "sandbox" in res["error"] or "No such file" in res["error"]

    @pytest.mark.parametrize("rel_path", [
        "/etc/passwd",
        "/etc/hostname",
        "/",
        "//etc/passwd",
    ])
    def test_absolute_paths_are_refused(self, rel_path):
        res = _read(rel_path)
        assert res["ok"] is False, f"{rel_path!r} was treated as sandbox-relative!"
        assert "relative" in res["error"]

    def test_symlink_escape_is_refused(self, sandbox, tmp_path):
        """A symlink inside the sandbox pointing out of it is still an escape."""
        outside = tmp_path / "outside_secret.md"
        outside.write_text("host filesystem content", encoding="utf-8")
        link = sandbox / "documents" / "escape_link.md"
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("symlinks unsupported on this filesystem")
        res = _read("documents/escape_link.md")
        assert res["ok"] is False, "symlink escaped the sandbox!"
        assert res["ok"] is False and "sandbox" in res["error"]

    def test_traversal_guard_holds_under_normalization(self):
        """A path that normalizes back inside the sandbox is still served."""
        res = _read("documents/../documents/vidKtJZAJEtfmk_transcript.md")
        assert res["ok"] is True
        assert res["content"] == TRANSCRIPT

    def test_other_projects_are_not_reachable(self):
        """Escaping sideways into another project's sandbox is an escape too."""
        res = _read("../_other_project/documents/secret.md")
        assert res["ok"] is False


# ═══════════════════════════════════════════════════════════════════════════════
# The listing the Studio stages from
# ═══════════════════════════════════════════════════════════════════════════════


class TestDocumentsListing:
    def test_documents_dir_lists_the_transcript(self):
        """GET /api/files?rel_path=documents — what the Screen 3 selector reads.

        The root listing is non-recursive, so the transcripts only appear when
        documents/ is requested explicitly.
        """
        r = client.get("/api/files", params={
            "user_id": USER_ID, "project_id": PROJECT_ID,
            "rel_path": "documents"})
        assert r.status_code == 200
        body = r.json()
        names = [row[0] for row in body["rows"]]
        assert "vidKtJZAJEtfmk_transcript.md" in names
        assert "Relative Path" in body["columns"]

    def test_traversal_in_listing_is_confined(self):
        """list_project_directory clamps an escaping rel_path to the root."""
        r = client.get("/api/files", params={
            "user_id": USER_ID, "project_id": PROJECT_ID,
            "rel_path": "../../../.."})
        assert r.status_code == 200
        names = [row[0] for row in r.json()["rows"]]
        assert "etc" not in names and "passwd" not in names

    def test_root_listing_is_non_recursive(self):
        """Pins the contract that forces the extra documents/ query."""
        r = client.get("/api/files", params={
            "user_id": USER_ID, "project_id": PROJECT_ID})
        names = [row[0] for row in r.json()["rows"]]
        assert "documents" in names
        assert "vidKtJZAJEtfmk_transcript.md" not in names


# ═══════════════════════════════════════════════════════════════════════════════
# Service-level unit tests for the same primitive
# ═══════════════════════════════════════════════════════════════════════════════


class TestReadSandboxFileService:
    def test_returns_content_and_normalized_rel_path(self):
        res = read_sandbox_file(USER_ID, PROJECT_ID,
                                "documents/./vidKtJZAJEtfmk_transcript.md")
        assert res["ok"] is True
        assert res["content"] == TRANSCRIPT
        assert res["rel_path"] == "documents/vidKtJZAJEtfmk_transcript.md"

    def test_does_not_raise_on_hostile_input(self):
        for probe in ["\x00", "documents/\x00.md", "a" * 5000, "~/x", "-rf"]:
            res = read_sandbox_file(USER_ID, PROJECT_ID, probe)
            assert res["ok"] is False, f"{probe!r} unexpectedly succeeded"


# ═══════════════════════════════════════════════════════════════════════════════
# The producers of the handle: upload ASR and the channel worker
# ═══════════════════════════════════════════════════════════════════════════════


class TestUploadPersistsTranscript:
    """A local audio upload must leave a document behind, not just response text.

    Whisper itself is stubbed — the point is the persistence + handle contract
    the router now owns, not the ASR engine.
    """

    FAKE = "Stubbed ASR output: the council debated housing and compute labs."

    def _upload(self, monkeypatch, filename: str = "council_clip.mp3") -> dict:
        monkeypatch.setattr(
            "talos_src.routers.ingest.transcribe_local_audio",
            lambda path, language, model=None: {"ok": True, "text": self.FAKE,
                                                "engine": "stub"},
        )
        r = client.post("/api/ingest/upload",
                        files={"file": (filename, b"not-really-audio", "audio/mpeg")},
                        data={"mode": "audio", "user_id": USER_ID,
                              "project_id": PROJECT_ID})
        assert r.status_code == 200
        return r.json()

    def test_response_carries_text_and_handle(self, sandbox, monkeypatch):
        res = self._upload(monkeypatch)
        assert res["ok"] is True
        assert res["text"] == self.FAKE
        assert res["rel_path"] == "documents/council_clip_transcript.md"

    def test_document_is_written_to_disk(self, sandbox, monkeypatch):
        res = self._upload(monkeypatch)
        written = sandbox / res["rel_path"]
        assert written.is_file(), "upload did not persist a transcript document"
        assert written.read_text(encoding="utf-8") == self.FAKE

    def test_handle_is_immediately_stageable(self, sandbox, monkeypatch):
        """The whole chain: upload → handle → read → ready for synthesis."""
        res = self._upload(monkeypatch)
        read = _read(res["rel_path"])
        assert read["ok"] is True
        assert read["content"] == self.FAKE

    def test_failed_asr_yields_no_handle(self, sandbox, monkeypatch):
        """No transcript means no document, so no handle may be advertised."""
        monkeypatch.setattr(
            "talos_src.routers.ingest.transcribe_local_audio",
            lambda path, language, model=None: {"ok": False,
                                                "error": "no speech detected"},
        )
        r = client.post("/api/ingest/upload",
                        files={"file": ("silent.mp3", b"x", "audio/mpeg")},
                        data={"mode": "audio", "user_id": USER_ID,
                              "project_id": PROJECT_ID})
        res = r.json()
        assert res["ok"] is False
        assert "rel_path" not in res
        assert not (sandbox / "documents" / "silent_transcript.md").exists()


class TestChannelPayloadCarriesHandles:
    """`processed[]` must carry a rel_path per video — the handle Screen 2 reads.

    Harvest and ASR are stubbed; this pins the completion-payload contract.
    """

    VIDEOS = [{"id": "vidAAAAAAAAA", "title": "Session 1"},
              {"id": "vidBBBBBBBBB", "title": "Session 2"}]

    def _run(self, monkeypatch, asr_text: str = "Deliberation transcript."):
        from talos_src.core.ingestion import service as ingest_service

        monkeypatch.setattr(ingest_service, "ingest_stream",
                            lambda url, fmt, u, p: {"ok": True,
                                                    "file_path": "/tmp/fake.mp3"})
        monkeypatch.setattr(ingest_service, "transcribe_local_audio",
                            lambda path, lang: {"ok": True, "text": asr_text})
        return ingest_service.process_channel_videos(
            self.VIDEOS, USER_ID, PROJECT_ID, None, None)

    def test_each_processed_video_carries_its_document_path(self, monkeypatch):
        processed = self._run(monkeypatch)
        assert len(processed) == len(self.VIDEOS)
        assert [p["rel_path"] for p in processed] == [
            "documents/vidAAAAAAAAA_transcript.md",
            "documents/vidBBBBBBBBB_transcript.md",
        ]

    def test_declared_handles_all_exist_on_disk(self, sandbox, monkeypatch):
        """The UI offers synthesis from these paths, so they must be real."""
        for entry in self._run(monkeypatch):
            assert (sandbox / entry["rel_path"]).is_file(), \
                f"{entry['rel_path']} was advertised but never written"

    def test_empty_transcript_omits_the_handle(self, sandbox, monkeypatch):
        """Whisper returns '' for silence — that must not become a dead link."""
        processed = self._run(monkeypatch, asr_text="   ")
        assert len(processed) == len(self.VIDEOS)
        assert all("rel_path" not in p for p in processed)
        assert all(p["transcript_chars"] == 3 for p in processed)

