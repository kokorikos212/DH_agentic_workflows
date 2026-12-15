"""
File manager tests — directory listing and safe deletion.
"""

import shutil
from pathlib import Path

from src.config import resolve_project_dir, config
from src.tools.file_manager import list_project_directory, delete_project_item


class TestFileManager:
    """Verify file manager listing and deletion."""

    def test_list_new_project_is_empty_and_creates_nothing(self):
        """A new project has no scaffolded skeleton; listing stays pure."""
        proj = resolve_project_dir("fm_user", "fm_proj")
        df = list_project_directory("fm_user", "fm_proj", "")
        assert df.empty
        assert not proj.exists()

    def test_listing_shows_only_the_folders_the_user_created(self):
        proj = resolve_project_dir("fm_user", "fm_proj")
        (proj / "documents").mkdir(parents=True)
        (proj / "documents" / "sample.txt").write_text("hello")
        df = list_project_directory("fm_user", "fm_proj", "")
        assert list(df["Name"].values) == ["documents"]
        shutil.rmtree(config.project_root / "data" / "users" / "fm_user", ignore_errors=True)

    def test_delete_file(self):
        """Deleting a file returns success and removes it."""
        proj = resolve_project_dir("fm_user", "fm_proj")
        proj.mkdir(parents=True)
        (proj / "test_delete.txt").write_text("bye")
        result = delete_project_item("fm_user", "fm_proj", "test_delete.txt")
        assert "Deleted" in result
        assert not (proj / "test_delete.txt").exists()
        shutil.rmtree(config.project_root / "data" / "users" / "fm_user", ignore_errors=True)

    def test_zip_download_folder(self):
        """Downloading a folder creates a valid .zip inside the sandbox."""
        import zipfile
        proj = resolve_project_dir("fm_user", "fm_proj")
        sub = proj / "test_zip"
        sub.mkdir(parents=True)
        (sub / "a.txt").write_text("hello")
        (sub / "b.md").write_text("world")

        from src.tools.file_manager import prepare_download
        result = prepare_download("fm_user", "fm_proj", "test_zip")
        assert result.endswith(".zip")
        assert Path(result).exists()

        with zipfile.ZipFile(result, "r") as zf:
            names = zf.namelist()
            assert "a.txt" in names
            assert "b.md" in names

        shutil.rmtree(config.project_root / "data" / "users" / "fm_user", ignore_errors=True)

    def test_download_single_file(self):
        """Downloading a single file returns its path directly."""
        proj = resolve_project_dir("fm_user", "fm_proj")
        proj.mkdir(parents=True)
        (proj / "single.txt").write_text("data")

        from src.tools.file_manager import prepare_download
        result = prepare_download("fm_user", "fm_proj", "single.txt")
        assert result.endswith("single.txt")
        assert Path(result).exists()

        shutil.rmtree(config.project_root / "data" / "users" / "fm_user", ignore_errors=True)

    def test_delete_nonexistent(self):
        """Deleting a non-existent path returns error."""
        result = delete_project_item("fm_user", "fm_proj", "ghost.txt")
        assert "does not exist" in result
        shutil.rmtree(config.project_root / "data" / "users" / "fm_user", ignore_errors=True)

    def test_delete_outside_sandbox_blocked(self):
        """Attempting to delete outside project root is blocked."""
        result = delete_project_item("fm_user", "fm_proj", "../../../etc/passwd")
        assert "Cannot delete" in result
        shutil.rmtree(config.project_root / "data" / "users" / "fm_user", ignore_errors=True)
