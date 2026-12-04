"""Process-wide CPU budget for the local inference stack.

The Studio serves several researchers from one Python process.  Left alone,
every ``sentence-transformers``/``stanza`` call lets PyTorch claim every core
on the box, so four concurrent queries produce four full-width thread pools
fighting over the same 16-40 cores.  The result is slower than a single query
and load averages that make the machine look broken.

Two levers are applied here, deliberately before ``torch`` is imported:

* ``OMP_NUM_THREADS``/``MKL_NUM_THREADS``/``OPENBLAS_NUM_THREADS`` are given a
  small default so the native BLAS pools never fan out to the whole machine.
* ``TALOS_TORCH_THREADS`` (with ``TORCH_NUM_THREADS`` as an alias) is read by
  :func:`apply_torch_threads`, which calls ``torch.set_num_threads`` once the
  model loaders have imported torch.

An explicit value in the environment always wins.  ``configure_cpu_threads``
is idempotent, cheap, and safe to call from every entry point (``app.py``,
the MCP server, scripts and tests): the first call installs defaults, later
calls only report the budget.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

#: Per-process intra-op thread budget when nothing else is configured.
DEFAULT_TORCH_THREADS = 4

#: Environment variables that may name the budget, in priority order.
_THREAD_BUDGET_KEYS = ("TALOS_TORCH_THREADS", "TORCH_NUM_THREADS")

#: Native libraries that read their pool size at import time.
_NATIVE_THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_ENV_BOOTSTRAPPED = False


def _project_root() -> Path:
    """The checkout root, independent of sys.path aliases."""
    configured = (os.environ.get("TALOS_PROJECT_ROOT")
                  or os.environ.get("TALOS_OPERATOR_ROOT"))
    if configured and configured.strip():
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def _export_thread_env_from_dotenv() -> None:
    """Publish thread-budget keys from ``.env`` before BLAS is imported.

    The engine's ``.env`` loader parses the file by hand for LLM keys and
    deliberately does not export it.  Thread variables are different: they
    are read by native libraries at import time, so a value in ``.env`` must
    reach ``os.environ`` before ``configure_cpu_threads`` installs defaults.
    Only the known keys are exported, once, with ``setdefault``.
    """
    global _ENV_BOOTSTRAPPED
    if _ENV_BOOTSTRAPPED:
        return
    _ENV_BOOTSTRAPPED = True
    keys = set(_THREAD_BUDGET_KEYS) | set(_NATIVE_THREAD_KEYS)
    try:
        lines = (_project_root() / ".env").read_text(
            encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    for line in lines:
        text = line.strip()
        if "=" not in text:
            continue
        key, _, value = text.partition("=")
        key = key.strip()
        if key in keys:
            os.environ.setdefault(key, value.strip())


def _positive_int(raw: str | None) -> int | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def configured_threads(default: int = DEFAULT_TORCH_THREADS) -> int:
    """The thread budget requested by the environment, bounded by the CPU.

    Priority: ``TALOS_TORCH_THREADS``/``TORCH_NUM_THREADS``, then an explicit
    ``OMP_NUM_THREADS``, then *default*.  ``.env`` values participate (see
    :func:`_export_thread_env_from_dotenv`).  The result is at least one and
    never exceeds :func:`os.cpu_count`.
    """
    _export_thread_env_from_dotenv()
    cpu_count = max(1, os.cpu_count() or 1)
    for key in _THREAD_BUDGET_KEYS:
        value = _positive_int(os.environ.get(key))
        if value is not None:
            return max(1, min(value, cpu_count))
    value = _positive_int(os.environ.get("OMP_NUM_THREADS"))
    if value is not None:
        return max(1, min(value, cpu_count))
    return max(1, min(int(default), cpu_count))


def configure_cpu_threads(default: int = DEFAULT_TORCH_THREADS) -> int:
    """Install native thread-pool defaults and return the chosen budget.

    ``setdefault`` semantics: an operator who exported any of these variables
    keeps their value.  Callers should run this before importing torch, which
    is why ``src/__init__.py`` invokes it as soon as the package loads.
    """
    budget = configured_threads(default)
    for key in _NATIVE_THREAD_KEYS:
        os.environ.setdefault(key, str(budget))
    # The tokenizer pool forks per call and is a known source of warnings and
    # duplicate work under FastAPI's threadpool.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Name the same budget for our own loaders and for anything that reads the
    # conventional variable.  Defaults, not overrides.
    os.environ.setdefault("TORCH_NUM_THREADS", str(budget))
    return budget


def apply_torch_threads(threads: int | None = None) -> int:
    """Apply the budget to an already-imported torch; never import it here.

    Model loaders call this after ``import torch`` (through
    sentence-transformers or stanza).  When torch is not loaded yet the
    environment variables installed by :func:`configure_cpu_threads` govern
    the next import, so this remains a no-op.
    """
    budget = int(threads) if threads is not None else configured_threads()
    budget = max(1, budget)
    torch = sys.modules.get("torch")
    if torch is None:
        return budget
    setter = getattr(torch, "set_num_threads", None)
    if callable(setter):
        try:
            setter(budget)
        except (RuntimeError, ValueError):  # pragma: no cover - defensive
            pass
    return budget
