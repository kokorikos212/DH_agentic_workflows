"""
Test suite for batch workspace architecture.

Covers:
1. Isolation — ``create_batch_workspace()`` produces collision-free dirs + valid manifest.
2. Retrieval & packaging — ``get_batch_manifest()``, ``package_batch_zip()``.
3. Path-sandboxing guards — ``delete_batch()`` rejects traversal sequences.
4. Listing — ``list_project_batches()`` enumerates existing batches.
"""

from __future__ import annotations

import json
import shutil
import pytest
from pathlib import Path

# These are mirrors of the Digital_Humanities engine tests: they exercise
# DH's own data/ layout relative to the current directory, so run them with
# cwd = Digital_Humanities (monkeypatch restores it after every test).
_DH_SRC = Path(__file__).resolve().parent.parent.parent / "Digital_Humanities"


@pytest.fixture(autouse=True)
def _dh_workspace_cwd(monkeypatch):
    monkeypatch.chdir(_DH_SRC)


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.fixture(autouse=True)
def cleanup_test_users():
    """Remove test user data between tests to ensure isolation."""
    yield
    test_dir = Path("data/users/testuser")
    if test_dir.exists():
        shutil.rmtree(test_dir)


@pytest.fixture
def batch_workspace():
    """Create a batch workspace and return (batch_id, batch_dir)."""
    from src.ingestion import create_batch_workspace
    batch_id, batch_dir = create_batch_workspace("testuser", "testproj")
    return batch_id, batch_dir


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Isolation Tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestBatchWorkspaceIsolation:
    """Collision-safe directory creation and manifest integrity."""

    def test_creates_unique_ids(self):
        """Two consecutive calls produce different batch IDs."""
        from src.ingestion import create_batch_workspace

        id1, _ = create_batch_workspace("testuser", "testproj")
        id2, _ = create_batch_workspace("testuser", "testproj")
        assert id1 != id2

    def test_batch_id_format(self, batch_workspace):
        """Batch ID follows the BATCH_YYYYMMDD_HHHH format."""
        bid, _ = batch_workspace
        parts = bid.split("_")
        assert len(parts) == 3
        assert parts[0] == "BATCH"
        assert len(parts[1]) == 8  # YYYYMMDD
        assert len(parts[2]) == 4  # 4-char hex
        assert all(c in "0123456789ABCDEF" for c in parts[2])

    def test_creates_subdirectories(self, batch_workspace):
        """All expected subdirectories exist after creation."""
        _, bdir = batch_workspace
        for sub in ("raw_transcripts", "rdf", "graphs", "notes", "stats"):
            assert (bdir / sub).is_dir(), f"Missing subdirectory: {sub}"

    def test_writes_valid_manifest(self, batch_workspace):
        """manifest.json contains the expected schema."""
        bid, bdir = batch_workspace
        manifest_path = bdir / "manifest.json"
        assert manifest_path.exists()

        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert m["batch_id"] == bid
        assert m["status"] == "INITIALIZED"
        assert m["total_inputs"] == 0
        assert isinstance(m["completed_files"], list)
        assert isinstance(m["failed_files"], list)
        assert isinstance(m["outputs"], dict)
        assert "created_at" in m

    def test_custom_prefix(self):
        """batch_prefix parameter changes the ID prefix."""
        from src.ingestion import create_batch_workspace

        bid, _ = create_batch_workspace("testuser", "testproj", batch_prefix="OCR")
        assert bid.startswith("OCR_")

    def test_isolated_directories(self, batch_workspace):
        """Each batch workspace is inside the correct project sandbox."""
        bid, bdir = batch_workspace
        expected_root = Path("data/users/testuser/projects/testproj/batches")
        assert str(bdir).startswith(str(expected_root.resolve()))
        assert bdir.name == bid


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Retrieval & Packaging Tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestBatchRetrievalPackaging:
    """Manifest retrieval, batch listing, and zip packaging."""

    def test_get_manifest_returns_correct_batch_id(self, batch_workspace):
        """get_batch_manifest() returns the correct batch_id."""
        bid, _ = batch_workspace
        from src.tools.file_manager import get_batch_manifest

        m = get_batch_manifest("testuser", "testproj", bid)
        assert m["batch_id"] == bid

    def test_get_manifest_missing_batch(self):
        """Non-existent batch returns an error dict."""
        from src.tools.file_manager import get_batch_manifest

        m = get_batch_manifest("testuser", "testproj", "BATCH_00000000_XXXX")
        assert "error" in m

    def test_list_batches_includes_created(self, batch_workspace):
        """list_project_batches() includes the batch we just created."""
        bid, _ = batch_workspace
        from src.tools.file_manager import list_project_batches

        batches = list_project_batches("testuser", "testproj")
        ids = [b["batch_id"] for b in batches]
        assert bid in ids

    def test_package_zip_creates_file(self, batch_workspace):
        """package_batch_zip() returns a .zip file path."""
        bid, _ = batch_workspace
        from src.tools.file_manager import package_batch_zip

        zip_path = package_batch_zip("testuser", "testproj", bid)
        assert zip_path.exists()
        assert zip_path.suffix == ".zip"
        assert zip_path.stat().st_size > 0

    def test_package_zip_missing_batch_raises(self):
        """Packaging a non-existent batch raises InvalidParameterError."""
        from src.tools.file_manager import package_batch_zip
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError):
            package_batch_zip("testuser", "testproj", "BATCH_00000000_XXXX")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Path-Sandboxing Guard Tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestBatchPathSandboxing:
    """Traversal sequences are rejected before any filesystem access."""

    def test_delete_batch_rejects_dot_dot_slash(self):
        """'../../' in batch_id raises InvalidParameterError."""
        from src.tools.file_manager import delete_batch
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError, match="illegal path"):
            delete_batch("testuser", "testproj", "../../etc")

    def test_delete_batch_rejects_forward_slash(self):
        """'/' in batch_id raises InvalidParameterError."""
        from src.tools.file_manager import delete_batch
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError, match="illegal path"):
            delete_batch("testuser", "testproj", "foo/bar")

    def test_delete_batch_rejects_backslash(self):
        r"""'\\\\' in batch_id raises InvalidParameterError."""
        from src.tools.file_manager import delete_batch
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError, match="illegal path"):
            delete_batch("testuser", "testproj", "foo\\bar")

    def test_delete_batch_valid_id_succeeds(self, batch_workspace):
        """A legitimate batch ID deletes successfully and returns True."""
        bid, bdir = batch_workspace
        from src.tools.file_manager import delete_batch

        assert bdir.exists()
        result = delete_batch("testuser", "testproj", bid)
        assert result is True
        assert not bdir.exists()

    def test_delete_batch_nonexistent_returns_false(self):
        """Deleting a non-existent batch returns False (no exception)."""
        from src.tools.file_manager import delete_batch

        result = delete_batch("testuser", "testproj", "BATCH_00000000_DEAD")
        assert result is False
