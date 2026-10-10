"""Proposal staging: agent-invented features go to proposals/ for review.

When the agent is asked to create NEW capability, it must stage the work
here — code, an isolated test, and a description — instead of writing
directly into core/ or analytics/. A human reviews `PROPOSAL.md` and
promotes the proposal with `python cli.py promote-proposal`.
"""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import re
import subprocess
import sys

from agent.codebase_writer import PROJECT_ROOT
from agent.registry import tool

logger = logging.getLogger(__name__)

PROPOSALS_ROOT = PROJECT_ROOT / "proposals"

TEST_TIMEOUT_SECONDS = 120


def _sanitize_feature_name(feature_name: str) -> str:
    """Lowercase, keep only [a-z0-9_-]; never empty, never path-like."""
    sanitized = re.sub(r"[^a-z0-9_-]+", "_", feature_name.lower()).strip("_")
    return sanitized[:60] or "unnamed"


def _display_path(path: Path) -> Path:
    """Project-relative path when possible, absolute otherwise."""
    try:
        return path.relative_to(PROJECT_ROOT)
    except ValueError:
        return path


def _write_proposal_files(proposal_dir: Path, feature_name: str,
                          description: str, python_code: str,
                          test_code: str) -> tuple[Path, Path, Path]:
    """Write implementation.py, test_proposal.py and PROPOSAL.md.

    Returns the three written paths.
    """
    impl_path = proposal_dir / "implementation.py"
    test_path = proposal_dir / "test_proposal.py"
    doc_path = proposal_dir / "PROPOSAL.md"

    impl_path.write_text(python_code, encoding="utf-8")
    test_path.write_text(test_code, encoding="utf-8")
    doc_path.write_text(
        f"""# Proposal: {feature_name}
**Created:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Status:** 🟡 Pending Human Review

## Description
{description}

## Files
- `implementation.py` — the proposed code
- `test_proposal.py` — isolated unit test

## Verification Instructions
Run the isolated test suite:

```bash
pytest {_display_path(test_path)}
```

## Isolated Test Output
_(populated after the staging test run)_
""",
        encoding="utf-8",
    )
    return impl_path, test_path, doc_path


def _run_isolated_tests(test_path: Path) -> tuple[bool, str]:
    """Run pytest against the staged test file only.

    Returns (passed, output). The run is time-boxed and uses the current
    interpreter so venv-only pytest installs work.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", str(test_path), "-q"],
            capture_output=True,
            text=True,
            timeout=TEST_TIMEOUT_SECONDS,
            cwd=str(PROJECT_ROOT),
        )
        passed = proc.returncode == 0
        output = (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return False, (f"Test run timed out after {TEST_TIMEOUT_SECONDS}s.")
    except FileNotFoundError:
        return False, "pytest is not installed in the current environment."
    return passed, output.strip() or "(no output)"


@tool()
def propose_feature(feature_name: str, description: str,
                    python_code: str, test_code: str) -> str:
    """Stage a NEW feature proposal for human review instead of editing
    core/ directly. Writes an isolated proposal directory under proposals/
    (implementation.py, test_proposal.py, PROPOSAL.md), runs the isolated
    pytest suite, and reports the result. The human promotes it later with
    `python cli.py promote-proposal <folder> <target_module>`."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"{timestamp}_{_sanitize_feature_name(feature_name)}"
    proposal_dir = PROPOSALS_ROOT / folder_name
    proposal_dir.mkdir(parents=True, exist_ok=True)

    try:
        _, test_path, doc_path = _write_proposal_files(
            proposal_dir, feature_name, description, python_code, test_code)
    except Exception as e:  # noqa: BLE001 — surfaced to the model
        return f"Error: could not write proposal files: {e}"

    passed, output = _run_isolated_tests(test_path)

    # Reflect the test outcome in PROPOSAL.md.
    status = "✅ PASSED — 🟢 Ready for human review" if passed else \
        "❌ FAILED — 🔴 Needs fixes before review"
    doc_text = doc_path.read_text(encoding="utf-8")
    doc_text = doc_text.replace(
        "**Status:** 🟡 Pending Human Review",
        f"**Status:** {status}",
    ).replace(
        "_(populated after the staging test run)_",
        f"```\n{output[:4000]}\n```",
    )
    doc_path.write_text(doc_text, encoding="utf-8")

    logger.info("Proposal staged at %s (tests %s)",
                proposal_dir, "passed" if passed else "failed")
    return (
        f"Proposal successfully staged at `{_display_path(proposal_dir)}`.\n"
        f"Isolated Test Status: {'✅ PASSED' if passed else '❌ FAILED'}\n"
        f"Review `{_display_path(doc_path)}` and "
        f"`{_display_path(proposal_dir)}/implementation.py` "
        "before merging into core."
    )


__all__ = ["PROPOSALS_ROOT", "propose_feature"]
