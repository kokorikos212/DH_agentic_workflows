#!/usr/bin/env bash
#
# Talos notebook launcher — one entry point for the .ipynb experiments on the
# project venv.
#
#   ./scripts/notebook.sh                 status: interpreter, kernel, notebooks
#   ./scripts/notebook.sh lab [nb]        JupyterLab server rooted at the repo
#   ./scripts/notebook.sh run [nb ...]    execute headlessly, keep the output
#   ./scripts/notebook.sh html [nb]       execute and export a shareable .html
#   ./scripts/notebook.sh check           backend imports + execute every notebook
#   ./scripts/notebook.sh env             interpreter, kernel and suite versions
#   ./scripts/notebook.sh kernel [venv|user]
#                                         (re)register the kernel — in venv/ by
#                                         default, or user-wide for every client
#
# NOTE ON ACTIVATION: none of this requires `source venv/bin/activate`, and that
# is deliberate. Every command below invokes the venv's own binaries by absolute
# path, so the caller's PATH — conda's python3, nvm's node, a venv left active in
# another tab — cannot change which interpreter runs. `activate` only edits PATH
# in the current shell, which a background server or a re-run from a fresh shell
# does not inherit anyway. Same reasoning as the talos() function in ~/.bashrc,
# which activates inside a subshell so the caller's shell is left untouched.
#
# See app_uses/full_project_schema/VENV_LIBRARY_SCHEMA.md for what is installed
# and why.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
VENV_PY="$REPO_ROOT/venv/bin/python"
KERNEL="talos-backend"
KERNEL_DISPLAY="Talos Backend (venv)"
OUT_DIR="$REPO_ROOT/.nbexec"

# ── Helpers ──────────────────────────────────────────────────────────────────
die() { printf '%s\n' "$*" >&2; exit 1; }
hr()  { printf '\n── %s\n' "$*"; }

require_venv() {
  [ -x "$VENV_PY" ] || die "No venv at $REPO_ROOT/venv
Create it first:
  /usr/bin/python3 -m venv venv
  venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  venv/bin/python -m pip install -r requirements-notebook.txt"
}

kernel_installed() {
  "$VENV_PY" - <<'PY' >/dev/null 2>&1
import sys
from jupyter_client.kernelspec import KernelSpecManager
sys.exit(0 if "talos-backend" in KernelSpecManager().find_kernel_specs() else 1)
PY
}

ensure_kernel() {
  kernel_installed && return 0
  printf 'Kernel "%s" is not registered — registering it in venv/ now.\n' "$KERNEL"
  "$VENV_PY" -m ipykernel install --prefix venv --name "$KERNEL" \
      --display-name "$KERNEL_DISPLAY" >/dev/null
}

# All notebooks in the repo, excluding tooling and build output.
find_notebooks() {
  find "$REPO_ROOT" \
      \( -name .git -o -name venv -o -name node_modules -o -name .nbexec \) -prune -o \
      -name '*.ipynb' -print 2>/dev/null | sort
}

# Resolve an argument to an absolute notebook path, accepting a bare name/glob.
resolve_notebook() {
  local want="$1" hit
  case "$want" in
    /*) [ -f "$want" ] && { printf '%s' "$want"; return 0; } ;;
    *)  hit="$(find_notebooks | grep -E "(^|/)$(printf '%s' "$want" | sed 's/[.[\*^$]/\\&/g')(\.ipynb)?$" | head -1 || true)"
        [ -n "$hit" ] && { printf '%s' "$hit"; return 0; } ;;
  esac
  return 1
}

# Execute one notebook headlessly; print a per-cell verdict. Returns nbconvert's
# exit code, so a failing cell fails the script.
execute_nb() {
  local nb="$1" name
  name="$(basename "$nb" .ipynb)"
  mkdir -p "$OUT_DIR"
  printf '  executing %s … ' "${nb#"$REPO_ROOT"/}"
  if "$VENV_PY" -m nbconvert --to notebook --execute \
        --ExecutePreprocessor.kernel_name="$KERNEL" \
        --ExecutePreprocessor.timeout=900 \
        --output-dir "$OUT_DIR" "$nb" >"$OUT_DIR/$name.log" 2>&1; then
    printf 'OK'
    "$VENV_PY" - "$OUT_DIR/$name.ipynb" <<'PY'
import sys, nbformat
nb = nbformat.read(sys.argv[1], as_version=4)
cells = [c for c in nb.cells if c.cell_type == "code"]
imgs = sum(1 for c in cells for o in c.outputs
           if o.output_type in ("display_data", "execute_result") and "image/png" in o.get("data", {}))
print(f"  ({len(cells)} cells, {imgs} figure{'s' if imgs != 1 else ''})")
PY
    return 0
  fi
  printf 'FAILED\n'
  "$VENV_PY" - "$OUT_DIR/$name.ipynb" <<'PY' 2>/dev/null || true
import sys, os, nbformat
path = sys.argv[1]
if not os.path.exists(path):
    sys.exit(0)
for i, c in enumerate(nbformat.read(path, as_version=4).cells):
    for o in c.get("outputs", []):
        if o.output_type == "error":
            print(f"    cell {i}: {o.ename}: {o.evalue.splitlines()[0]}")
PY
  # nbconvert stops at the first failure and writes nothing, so the log is the
  # only place the traceback survives.
  grep -E 'Error|error' "$OUT_DIR/$name.log" | tail -3 | sed 's/^/    /' || true
  return 1
}

# ── Commands ─────────────────────────────────────────────────────────────────
cmd_status() {
  require_venv
  hr "Interpreter"
  printf '  %s\n' "$("$VENV_PY" -c 'import sys; print(sys.executable)')"
  printf '  Python %s\n' "$("$VENV_PY" -c 'import platform; print(platform.python_version())')"
  printf '  %s packages installed\n' "$("$VENV_PY" -m pip list 2>/dev/null | tail -n +3 | wc -l)"

  hr "Kernel"
  if kernel_installed; then
    printf '  %s — registered\n' "$KERNEL"
  else
    printf '  %s — NOT registered (run: %s kernel)\n' "$KERNEL" "$0"
  fi
  if "$VENV_PY" -c 'import jupyterlab' 2>/dev/null; then
    printf '  jupyterlab %s — `lab` is available\n' "$("$VENV_PY" -c 'import jupyterlab; print(jupyterlab.__version__)')"
  else
    printf '  jupyterlab — not installed; `lab` will offer to add it\n'
  fi

  hr "Notebooks"
  local nb
  while IFS= read -r nb; do
    printf '  %s\n' "${nb#"$REPO_ROOT"/}"
  done < <(find_notebooks)
  printf '\nRun `%s check` to execute them all.\n' "$0"
}

cmd_env() {
  require_venv
  "$VENV_PY" - <<PY
import sys
from pathlib import Path
print("repo root  :", Path("$REPO_ROOT"))
print("interpreter:", sys.executable)
print("python     :", sys.version.split()[0])
print()
print("key versions:")
import importlib
for name in ("pandas", "numpy", "rdflib", "seaborn", "matplotlib",
             "ipykernel", "nbclient", "nbconvert", "torch", "spacy"):
    try:
        m = importlib.import_module(name)
        print(f"  {name:12s} {getattr(m, '__version__', '—')}")
    except Exception as exc:
        print(f"  {name:12s} !! {type(exc).__name__}")
PY
}

cmd_run() {
  require_venv; ensure_kernel
  local targets=()
  if [ $# -eq 0 ]; then
    mapfile -t targets < <(find_notebooks)
  else
    local arg
    for arg in "$@"; do
      local nb
      nb="$(resolve_notebook "$arg")" || die "No notebook matching '$arg'."
      targets+=("$nb")
    done
  fi
  [ ${#targets[@]} -gt 0 ] || die "No .ipynb files found under $REPO_ROOT."

  hr "Executing ${#targets[@]} notebook(s) on $KERNEL"
  local rc=0 nb
  for nb in "${targets[@]}"; do
    execute_nb "$nb" || rc=1
  done
  printf '\nOutput notebooks: %s\n' "${OUT_DIR#"$REPO_ROOT"/}/"
  return $rc
}

cmd_check() {
  require_venv; ensure_kernel
  local rc=0

  hr "Backend imports (the engines must stay importable)"
  if "$VENV_PY" "$REPO_ROOT/scripts/verify_backend_imports.py" 2>&1 | tail -8; then
    printf '  → ok\n'
  else
    printf '  → FAILED\n'; rc=1
  fi

  hr "Notebooks"
  local nb
  while IFS= read -r nb; do
    execute_nb "$nb" || rc=1
  done < <(find_notebooks)

  hr "Result"
  if [ $rc -eq 0 ]; then
    printf '  All checks passed.\n'
  else
    printf '  Something failed — see above, and %s/*.log\n' "${OUT_DIR#"$REPO_ROOT"/}"
  fi
  return $rc
}

cmd_html() {
  require_venv; ensure_kernel
  local arg="${1:-EDA}"
  local nb; nb="$(resolve_notebook "$arg")" || die "No notebook matching '$arg'."
  mkdir -p "$OUT_DIR"
  hr "Executing and exporting $(basename "$nb")"
  "$VENV_PY" -m nbconvert --to html --execute \
      --ExecutePreprocessor.kernel_name="$KERNEL" \
      --ExecutePreprocessor.timeout=900 \
      --output-dir "$OUT_DIR" "$nb"
  printf '\nWrote %s\n' "${OUT_DIR#"$REPO_ROOT"/}/$(basename "$nb" .ipynb).html"
}

cmd_lab() {
  require_venv; ensure_kernel
  if ! "$VENV_PY" -c 'import jupyterlab' 2>/dev/null; then
    printf 'JupyterLab is not installed in venv/ (31 packages, ~40 MB).\n'
    printf 'Install it with:\n\n  %s -m pip install jupyterlab\n\n' "$VENV_PY"
    printf 'Or open the notebook in VS Code instead — the "%s" kernel is\n' "$KERNEL_DISPLAY"
    printf 'already registered, so no server is needed.\n'
    [ -t 0 ] || exit 1
    read -r -p "Install JupyterLab now? [y/N] " reply
    case "$reply" in
      [yY]*) "$VENV_PY" -m pip install jupyterlab ;;
      *) exit 1 ;;
    esac
  fi
  local dir="$REPO_ROOT"
  if [ $# -gt 0 ]; then
    local nb; nb="$(resolve_notebook "$1")" || die "No notebook matching '$1'."
    dir="$(dirname "$nb")"
    shift
  fi
  hr "JupyterLab — kernel '$KERNEL', notebook dir ${dir#"$REPO_ROOT"/}"
  exec "$REPO_ROOT/venv/bin/jupyter" lab --notebook-dir="$dir" "$@"
}

cmd_kernel() {
  require_venv
  case "${1:-venv}" in
    venv)
      # Lives inside venv/, so only processes started from this venv see it.
      # Enough for `notebook.sh run`/`check`, which is what uses it.
      "$VENV_PY" -m ipykernel install --prefix venv --name "$KERNEL" \
          --display-name "$KERNEL_DISPLAY"
      printf '\nRegistered inside venv/. For VS Code, prefer selecting the\n'
      printf 'interpreter directly: Python Environments -> ./venv/bin/python\n'
      printf 'If the kernel must appear in every Jupyter client, use: %s kernel user\n' "$0"
      ;;
    user)
      # The escape hatch: a kernelspec in ~/.local/share/jupyter is visible to
      # any Jupyter client regardless of which interpreter launched it, which is
      # what VS Code's picker needs when it does not surface the venv itself.
      "$VENV_PY" -m ipykernel install --user --name "$KERNEL" \
          --display-name "$KERNEL_DISPLAY"
      printf '\nRegistered user-wide — "%s" now appears in every kernel picker.\n' \
          "$KERNEL_DISPLAY"
      ;;
    *) die "usage: $0 kernel [venv|user]" ;;
  esac
}

usage() {
  sed -n '3,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# ── Dispatch ─────────────────────────────────────────────────────────────────
case "${1:-status}" in
  status|"")  cmd_status ;;
  env)        cmd_env ;;
  run)        shift; cmd_run "$@" ;;
  check)      cmd_check ;;
  html)       shift; cmd_html "$@" ;;
  lab)        shift; cmd_lab "$@" ;;
  kernel)     shift; cmd_kernel "$@" ;;
  -h|--help|help) usage ;;
  *)          usage; exit 2 ;;
esac
