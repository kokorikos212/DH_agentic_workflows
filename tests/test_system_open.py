"""Opening a server-side folder in the host's file manager.

The Save button cannot use a browser API for this: an http page may not
navigate to ``file://``. The backend bridge is therefore exercised as a real
subprocess against a stand-in ``xdg-open`` on ``PATH``, not by mocking
``subprocess`` itself.
"""

import sys

import pytest


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="the stand-in opener is a shell script")
class TestOpenFolder:
    def test_runs_the_opener_with_the_resolved_folder(self, tmp_path, monkeypatch):
        from talos_src.core.system_open import open_folder

        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        recorded = tmp_path / "opened.txt"
        opener = bin_dir / "xdg-open"
        opener.write_text(
            "#!/bin/sh\nprintf '%s' \"$1\" > \"$TALOS_OPENED_FILE\"\n",
            encoding="utf-8")
        opener.chmod(0o755)
        monkeypatch.setenv("PATH", str(bin_dir))
        monkeypatch.setenv("TALOS_OPENED_FILE", str(recorded))

        target = tmp_path / "graphs"
        target.mkdir()
        ok, error = open_folder(target)

        assert ok, error
        assert recorded.read_text(encoding="utf-8") == str(target.resolve())

    def test_reports_a_missing_opener(self, tmp_path, monkeypatch):
        from talos_src.core.system_open import open_folder

        empty = tmp_path / "empty-bin"
        empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))

        ok, error = open_folder(tmp_path)

        assert ok is False
        assert "xdg-open" in error

    def test_reports_a_missing_directory(self, tmp_path):
        from talos_src.core.system_open import open_folder

        ok, error = open_folder(tmp_path / "does-not-exist")

        assert ok is False
        assert "Not a directory" in error
