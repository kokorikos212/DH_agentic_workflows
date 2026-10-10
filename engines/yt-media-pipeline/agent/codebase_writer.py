"""Self-modification engine for the agentic harness.

Gives the agent filesystem write access through a guarded interface:

- every path is resolved and confined to the project root (no escapes);
- every mutation is backed up first, so any edit can be rolled back;
- ``run_tests`` executes the project's pytest suite and reports pass/fail,
  which the harness uses to validate (and roll back) code changes.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
import subprocess
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

# Project root: parent of the agent/ package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAX_TEST_OUTPUT_CHARS = 6000


class EditRecord(BaseModel):
    """One recorded mutation, sufficient to roll it back."""

    path: str
    backup_path: str
    timestamp: str
    action: str  # "write" | "edit"


class TestResult(BaseModel):
    """Outcome of one pytest run."""

    passed: bool
    exit_code: int
    output: str
    test_path: Optional[str] = None


class CodebaseWriter:
    """Reads files, applies edits, runs tests, and rolls back on failure."""

    def __init__(self, root: Path | str = PROJECT_ROOT):
        self.root = Path(root).resolve()
        self.backup_dir = self.root / ".agent_backups"
        self.backup_dir.mkdir(exist_ok=True)
        self.history: list[EditRecord] = []

    # ------------------------------------------------------------------ #
    # Path safety
    # ------------------------------------------------------------------ #

    def _resolve(self, path: str) -> Path:
        """Resolve `path` and require it to live inside the project root."""
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError(
                f"Path '{path}' escapes the project root; refusing to touch it."
            )
        return target

    def _backup(self, target: Path) -> Path:
        """Copy `target` into the backup dir (timestamped)."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
        backup = self.backup_dir / f"{stamp}_{target.name}"
        shutil.copy2(target, backup)
        return backup

    # ------------------------------------------------------------------ #
    # Read / write / edit
    # ------------------------------------------------------------------ #

    def read_file(self, path: str, with_line_numbers: bool = False) -> str:
        """Return the contents of a file inside the project.

        With ``with_line_numbers``, lines are prefixed ``N<TAB>``.
        """
        target = self._resolve(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {target}")
        text = target.read_text(encoding="utf-8")
        if with_line_numbers:
            text = "\n".join(
                f"{i}\t{line}"
                for i, line in enumerate(text.splitlines(), start=1)
            )
        return text

    def write_file(self, path: str, content: str) -> EditRecord:
        """Create or overwrite a file (backing up any existing content)."""
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        backup = self._backup(target) if target.exists() else None
        target.write_text(content, encoding="utf-8")
        record = EditRecord(
            path=str(target),
            backup_path=str(backup) if backup else "",
            timestamp=datetime.now(timezone.utc).isoformat(),
            action="write",
        )
        self.history.append(record)
        return record

    def apply_edit(self, path: str, old_string: str,
                   new_string: str) -> EditRecord:
        """Replace one exact occurrence of ``old_string`` in a file.

        Refuses to edit when the string is absent or ambiguous, so a failed
        edit can never silently corrupt a file.
        """
        target = self._resolve(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {target}")
        content = target.read_text(encoding="utf-8")
        occurrences = content.count(old_string)
        if occurrences == 0:
            raise ValueError(
                f"old_string not found in {target}; nothing was changed."
            )
        if occurrences > 1:
            raise ValueError(
                f"old_string appears {occurrences} times in {target}; "
                "provide a longer, unique string."
            )
        backup = self._backup(target)
        target.write_text(content.replace(old_string, new_string, 1),
                          encoding="utf-8")
        record = EditRecord(
            path=str(target),
            backup_path=str(backup),
            timestamp=datetime.now(timezone.utc).isoformat(),
            action="edit",
        )
        self.history.append(record)
        return record

    # ------------------------------------------------------------------ #
    # Test execution & rollback
    # ------------------------------------------------------------------ #

    def run_tests(self, test_path: Optional[str] = None,
                  timeout_seconds: int = 300) -> TestResult:
        """Run the project's pytest suite (or a single test path).

        Uses the project virtualenv's pytest when available, falling back to
        the system pytest.
        """
        pytest_candidates = [
            str(self.root / ".venv" / "bin" / "pytest"),
            "pytest",
        ]
        test_path = str(test_path) if test_path else None
        last_output = "pytest not found on PATH; install it with: pip install pytest"
        for pytest_bin in pytest_candidates:
            try:
                command = [pytest_bin, "-q", "--tb=short"]
                if test_path:
                    command.append(test_path)
                proc = subprocess.run(
                    command, cwd=self.root, capture_output=True,
                    text=True, timeout=timeout_seconds,
                )
                output = proc.stdout + proc.stderr
                return TestResult(
                    passed=proc.returncode == 0,
                    exit_code=proc.returncode,
                    output=output[-MAX_TEST_OUTPUT_CHARS:],
                    test_path=test_path,
                )
            except FileNotFoundError:
                last_output = f"pytest not found at '{pytest_bin}'."
                continue
            except subprocess.TimeoutExpired:
                return TestResult(
                    passed=False, exit_code=-1,
                    output=f"Test run timed out after {timeout_seconds}s.",
                    test_path=test_path,
                )
        return TestResult(passed=False, exit_code=-1, output=last_output,
                          test_path=test_path)

    def rollback(self, count: int = 1) -> list[Path]:
        """Restore the most recent ``count`` mutated files from backup.

        Returns the list of restored paths (most recent first).
        """
        restored: list[Path] = []
        for record in reversed(self.history[-count:]):
            backup = Path(record.backup_path) if record.backup_path else None
            target = Path(record.path)
            if backup and backup.exists():
                shutil.copy2(backup, target)
                backup.unlink(missing_ok=True)
                restored.append(target)
            elif not backup:
                # The file did not exist before a `write`; remove it again.
                target.unlink(missing_ok=True)
                restored.append(target)
        self.history = self.history[:-count]
        return restored

    def rollback_last_failed(self, result: TestResult) -> list[Path]:
        """Convenience: roll back the most recent mutation if tests failed."""
        if result.passed:
            return []
        return self.rollback(count=1)
