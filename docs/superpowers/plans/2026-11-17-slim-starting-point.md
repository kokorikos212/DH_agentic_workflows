# Slim Starting Point Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the copied checkout at `/mnt/myssd/ISL-CTU/DH_agentic_workflows` into a working, pruned base: venv bound to the new path, vendored engines restored, dead files removed, docs/config corrected, verified by the real test suite and a server boot, then committed.

**Architecture:** In-place repair of the copied environment plus deletion of files proven to have no importer or runtime role. No feature removal and no runtime-data deletion. The old checkout at `/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows` is both the test baseline and the recovery copy.

**Tech Stack:** Python 3.10 venv (`/usr/bin/python3`, not conda), pytest, FastAPI + uvicorn, vendored Digital_Humanities / yt-media-pipeline engines, git.

**Spec:** `docs/superpowers/specs/2026-11-17-slim-starting-point-design.md`

## Global Constraints

- Work only in `/mnt/myssd/ISL-CTU/DH_agentic_workflows` (same tree as `~/Desktop/myssd/ISL-CTU/DH_agentic_workflows`).
- Use `venv/bin/python`; never `python3` (conda 3.14 is first on PATH).
- Do not recreate the venv; repoint it in place.
- Do not delete or modify runtime/user data: `data/users/`, `db/`, `dist/`, `frontend/node_modules/`, `tests/fixtures/`.
- Do not touch the 7 experiment WIP files: `frontend/src/api.ts`, `frontend/src/components/ExperimentConsole.tsx`, `frontend/src/components/ExperimentLauncher.tsx`, `src/core/experiment/logbook.py`, `src/routers/experiment.py`, `tests/test_experiment_creation_api.py`, `tests/test_experiment_logbook.py`.
- Keep `00.control_pannel/`, `docs/978-3-319-69459-7_16.pdf`, `graphify-out/`, and the benchmark harness (`scripts/benchmark_deliberation.py` + its tests).
- No feature removal, no history rewrite, no push.
- Commit only after every verification step passes. Report failures honestly; do not paper over them.

## Review Focus

- A console script keeps the old venv path and silently runs the old environment — pinned by `venv/bin/pip --version` and a zero-hit grep in Task 1.
- Engine imports fail because `engines/` is still absent or the wrong subset was restored — pinned by `import core.audio` and pytest collection in Task 2.
- A pruned module is still imported dynamically somewhere — pinned by `import app`, pytest collection, and the full suite in Tasks 3 and 5.
- Pre-existing suite failures are mistaken for cleanup regressions — pinned by the old-checkout baseline diff in Task 5.
- The app boots but serves no SPA or fails an endpoint — pinned by the `/api/health` and `/` curls plus `verify_backend_imports.py` in Task 6.
- The commit unexpectedly includes WIP edits or local untracked material — pinned by the exact `git status` assertions in Task 7.

---

### Task 0: Capture the old-checkout test baseline

**Files:**
- Read: `/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/`
- Write: `/tmp/talos-baseline.txt`, `/tmp/talos-baseline.rc` (outside the repo)

**Interfaces:**
- Produces: the pass/fail/error baseline that Task 5 compares against.

- [ ] **Step 1: Confirm the old venv is the old path**

Run:
```bash
cd /home/thinpan/Desktop/py/portfolio/DH_agentic_workflows
venv/bin/python -c 'import sys; print(sys.prefix)'
```
Expected: `/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/venv`

- [ ] **Step 2: Start the full suite in the background**

Run:
```bash
cd /home/thinpan/Desktop/py/portfolio/DH_agentic_workflows
venv/bin/python -m pytest tests -q > /tmp/talos-baseline.txt 2>&1; echo $? > /tmp/talos-baseline.rc
```
Run it detached/background (the suite takes several minutes). Do not block Task 1 on it.

- [ ] **Step 3: Confirm it started**

Run: `sleep 2; head -3 /tmp/talos-baseline.txt`
Expected: pytest collecting or running; no `error: unrecognized arguments`.

---

### Task 1: Repoint the venv to the new path

**Files:**
- Modify: every file under `venv/` containing `/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/venv` (expected 77 files: `venv/bin/activate*`, console-script shebangs in `venv/bin/`, `venv/share/jupyter/kernels/talos-backend/kernel.json`)
- Not tracked by git (venv is gitignored) — no commit.

**Interfaces:**
- Produces: `sys.prefix == /mnt/myssd/ISL-CTU/DH_agentic_workflows/venv`; every console script executes the new interpreter.

- [ ] **Step 1: Reproduce the defect**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
venv/bin/pip --version
grep -rIl '/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/venv' venv | wc -l
```
Expected: pip reports `/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/venv/lib/...` and the count is `77`.

- [ ] **Step 2: Rewrite the hardcoded path**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
OLD=/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/venv
NEW=/mnt/myssd/ISL-CTU/DH_agentic_workflows/venv
grep -rIl -- "$OLD" venv | xargs -r sed -i "s|$OLD|$NEW|g"
```

- [ ] **Step 3: Verify no old path remains and scripts run the new venv**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
grep -rIl '/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/venv' venv | wc -l
venv/bin/pip --version
venv/bin/python -c 'import sys, fastapi; print(sys.prefix); print(sys.executable)'
venv/bin/pytest --version
```
Expected: count `0`; pip reports `/mnt/myssd/ISL-CTU/DH_agentic_workflows/venv/...`; prefix and executable both under `/mnt/myssd/ISL-CTU/DH_agentic_workflows/venv`; pytest prints its version without a missing-interpreter error.

---

### Task 2: Restore vendored engines; keep benchmark fixtures deleted

**Files:**
- Restore: `engines/**` from `HEAD`
- Delete: `engines/Digital_Humanities/assets/precomputed/bench_1_1_rebuttal/`, `engines/Digital_Humanities/assets/precomputed/bench_1_2_escalation/`

**Interfaces:**
- Produces: importable `core.*` and engine `src.*` packages; pytest collection no longer dies in `tests/conftest.py`.

- [ ] **Step 1: Reproduce the missing-engine failure**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
venv/bin/python -c 'import app; import core.audio' 2>&1 | tail -3
venv/bin/python -m pytest tests --collect-only -q 2>&1 | tail -6
```
Expected: `ModuleNotFoundError: No module named 'core'` and a conftest collection error importing `core.audio`.

- [ ] **Step 2: Restore the engine tree from HEAD**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
git checkout HEAD -- engines
```

- [ ] **Step 3: Re-delete the two benchmark fixture folders**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
rm -rf engines/Digital_Humanities/assets/precomputed/bench_1_1_rebuttal \
       engines/Digital_Humanities/assets/precomputed/bench_1_2_escalation
```

- [ ] **Step 4: Confirm only benchmark fixtures remain deleted**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
git status --porcelain engines
```
Expected: exactly 7 lines, all ` D engines/Digital_Humanities/assets/precomputed/bench_1_1_rebuttal/...` or `bench_1_2_escalation/...`. No other engine path appears.

- [ ] **Step 5: Verify engine imports and test collection**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
venv/bin/python -c 'import app; import core.audio, src.config; print("engines ok")'
venv/bin/python -m pytest tests --collect-only -q 2>&1 | tail -1
```
Expected: `engines ok`; the last line reports `1727 tests collected` (or the exact count recorded by Task 0's baseline).

---

### Task 3: Prune dead files and caches

**Files:**
- Delete: `dd`
- Delete: `scripts/legacy/` (whole directory)
- Delete: `.nbexec/`, `.pytest_cache/`, every `__pycache__/` and `*.pyc` outside `venv/` and `frontend/node_modules/`
- Delete: `COMPACT_SUMMARY.md`, `.superpowers/`, `.dockerignore`
- Delete: `src/core/discourse_graph/EXPERIMENTS/`
- Delete: `src/audio.py`

**Interfaces:**
- Produces: a tree with no retired entry points, caches, session notes, or unused shim; `import app` still succeeds.

- [ ] **Step 1: Confirm the deletions have no importers**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
grep -rIn --exclude-dir=venv --exclude-dir=.git --exclude-dir=node_modules --exclude-dir=dist \
  -E 'talos_src\.audio|scripts\.legacy|from \.audio import' \
  src app.py scripts tests frontend/src | grep -v '^src/audio.py'
grep -rIn --exclude-dir=venv --exclude-dir=.git --exclude-dir=node_modules --exclude-dir=dist \
  'parliament_scraper' src tests scripts | grep -v '^src/core/discourse_graph/EXPERIMENTS'
```
Expected: no output (docs references are handled in Task 4).

- [ ] **Step 2: Delete the files and caches**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
rm -f dd COMPACT_SUMMARY.md .dockerignore
rm -rf scripts/legacy .nbexec .pytest_cache .superpowers
rm -rf src/core/discourse_graph/EXPERIMENTS
rm -f src/audio.py
find . \( -path ./venv -o -path ./frontend/node_modules -o -path ./.git \) -prune \
  -o -type d -name __pycache__ -prune -exec rm -rf {} +
find . \( -path ./venv -o -path ./frontend/node_modules -o -path ./.git \) -prune \
  -o -type f -name '*.pyc' -delete
```

- [ ] **Step 3: Verify the removals**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
for p in dd scripts/legacy .nbexec .pytest_cache COMPACT_SUMMARY.md .superpowers .dockerignore \
         src/core/discourse_graph/EXPERIMENTS src/audio.py; do
  [ ! -e "$p" ] || echo "STILL PRESENT: $p"
done
find . \( -path ./venv -o -path ./frontend/node_modules -o -path ./.git \) -prune \
  -o -type d -name __pycache__ -print
```
Expected: no `STILL PRESENT` lines and no `__pycache__` paths.

- [ ] **Step 4: Verify the app and collection still work**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
venv/bin/python -c 'import app; print("app import ok")'
venv/bin/python -m pytest tests --collect-only -q 2>&1 | tail -1
```
Expected: `app import ok`; the same collected count as Task 2 Step 5.

---

### Task 4: Update stale docs and config

**Files:**
- Modify: `.gitignore:17-24`
- Modify: `docs/README.md:36` and the `legacy/` line at `docs/README.md:54`
- Modify: `docs/EXPLAINABILITY_GRAPH.md:546-547`
- Modify: `requirements-notebook.txt:14`
- Modify: `docs/VENDORED.md:23-43` (relocation note), `:52`, `:276-278` (moke references)

**Interfaces:**
- Produces: no doc/config reference to `src/audio.py`, `scripts/legacy`, `data/moke.json`, or `app_uses/full_project_schema`.

- [ ] **Step 1: Update `.gitignore`**

Replace:
```gitignore
# Sandbox runtime data: user settings, project sandboxes, downloaded corpora.
# Everything under data/ is ignored except the two small files the runtime
# reads as configuration — the channel roster `harvest` crawls and the offline
# mock set. (`data/*` rather than `data/` so the file-level negations apply:
# git never descends into an excluded directory, which would silently ignore
# them. Everything else in here stays ignored, `images/` included.)
data/*
!data/channel_ids.json
!data/moke.json
```
with:
```gitignore
# Sandbox runtime data: user settings, project sandboxes, downloaded corpora.
# Everything under data/ is ignored except the channel roster `harvest` crawls.
# (`data/*` rather than `data/` so the file-level negation applies: git never
# descends into an excluded directory, which would silently ignore it.
# Everything else in here stays ignored, `images/` included.)
data/*
!data/channel_ids.json
```

- [ ] **Step 2: Update `docs/README.md`**

Remove this line from the `src/` tree:
```text
  audio.py                Re-export shim → `core.audio` (engines/yt-media-pipeline)
```
Remove this line from the `engines/` tree:
```text
  legacy/                 Retired entry points (see scripts/legacy/README.md)
```

- [ ] **Step 3: Update `docs/EXPLAINABILITY_GRAPH.md`**

Remove these three lines from the Related section:
```markdown
- [`scripts/legacy/README.md`](../scripts/legacy/README.md) — retired entry
  points, including the old `validate_pipeline.py`
```

- [ ] **Step 4: Update `requirements-notebook.txt`**

Replace:
```text
# See app_uses/full_project_schema/VENV_LIBRARY_SCHEMA.md for what each one is for.
```
with:
```text
# See 00.control_pannel/full_project_schema/VENV_LIBRARY_SCHEMA.md for what each one is for.
```

- [ ] **Step 5: Update `docs/VENDORED.md`**

Insert after the "It sits **beside** the engines..." paragraph (after the three-item list ending with the shim bullet), before `## What is vendored`:
```markdown
> **Relocated 2026-11-17.** This checkout now lives at
> `/mnt/myssd/ISL-CTU/DH_agentic_workflows`; the layout above records where it
> sat when the engines were vendored. The vendored copies under `engines/`
> moved with it. The canonical engine checkouts named above are not present on
> this machine, so a future re-sync needs them restored first.
```
Then replace:
```text
The channel roster (`data/{channel_ids,moke}.json`) is **not** vendored under
```
with:
```text
The channel roster (`data/channel_ids.json`) is **not** vendored under
```
Replace the table row:
```markdown
| `data/{channel_ids,moke}.json` | `yt-media-pipeline/data/` | Channel roster, offline mock set |
```
with:
```markdown
| `data/channel_ids.json` | `yt-media-pipeline/data/` | Channel roster |
```
Replace:
```text
The two roster files are the exception to the data ignore rules: they are small,
needed at runtime, and committed — see the negations in `.gitignore`.
```
with:
```text
The roster file is the exception to the data ignore rules: it is small, needed
at runtime, and committed — see the negation in `.gitignore`.
```

- [ ] **Step 6: Verify no stale references remain**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
grep -rIn --exclude-dir=venv --exclude-dir=.git --exclude-dir=node_modules \
  -E 'scripts/legacy|src/audio\.py|moke\.json|app_uses/full_project_schema' \
  .gitignore docs/README.md docs/EXPLAINABILITY_GRAPH.md requirements-notebook.txt docs/VENDORED.md
```
Expected: no output.

---

### Task 5: Run the new tree's full suite and compare with the baseline

**Files:**
- Write: `/tmp/talos-new.txt`, `/tmp/talos-new.rc`, `/tmp/base-fails`, `/tmp/new-fails`

**Interfaces:**
- Consumes: Task 0's `/tmp/talos-baseline.txt` and `/tmp/talos-baseline.rc`.
- Produces: evidence that the cleanup introduced no new failures.

- [ ] **Step 1: Confirm the baseline finished**

Run:
```bash
cat /tmp/talos-baseline.rc; tail -3 /tmp/talos-baseline.txt
```
Expected: an exit code (`0` for all-pass, `1` for failures) and pytest's final summary line. If the baseline is still running, wait for it before continuing.

- [ ] **Step 2: Run the new tree's suite**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
venv/bin/python -m pytest tests -q > /tmp/talos-new.txt 2>&1; echo $? > /tmp/talos-new.rc
```
Expected: completes with the same summary counts as the baseline.

- [ ] **Step 3: Diff the failure sets**

Run:
```bash
grep -E '^(FAILED|ERROR)' /tmp/talos-baseline.txt | sort > /tmp/base-fails
grep -E '^(FAILED|ERROR)' /tmp/talos-new.txt | sort > /tmp/new-fails
diff -u /tmp/base-fails /tmp/new-fails
echo "rc: $(cat /tmp/talos-new.rc)"; tail -3 /tmp/talos-new.txt
```
Expected: empty diff (or only path differences that name the same tests), and the same final summary counts as the baseline. If a new failure appears, stop and investigate before Task 6; do not commit.

---

### Task 6: Boot the app and verify the SPA and engines

**Files:**
- Write: `/tmp/talos-boot.log`, `/tmp/talos-boot.pid`

**Interfaces:**
- Consumes: the repaired venv (Task 1) and restored engines (Task 2).

- [ ] **Step 1: Run the engine import/render checks**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
venv/bin/python scripts/verify_backend_imports.py
```
Expected: exit code `0` and its check summary reports no failures.

- [ ] **Step 2: Start the server on a free port**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
if ss -ltn 'sport = :7860' | grep -q LISTEN; then PORT=7861; else PORT=7860; fi
if [ "$PORT" = 7860 ]; then
  venv/bin/python app.py > /tmp/talos-boot.log 2>&1 &
else
  venv/bin/python -c "import uvicorn, app; uvicorn.run(app.app, host='127.0.0.1', port=7861)" \
    > /tmp/talos-boot.log 2>&1 &
fi
echo $! > /tmp/talos-boot.pid
echo "port=$PORT"
```

- [ ] **Step 3: Poll the health endpoint and fetch the SPA**

Run:
```bash
for i in $(seq 1 60); do
  curl -sf "http://127.0.0.1:${PORT:-7860}/api/health" && break
  sleep 1
done
curl -sf "http://127.0.0.1:${PORT:-7860}/" | head -c 120; echo
```
Expected: `{"ok":true,"backends":["digital-humanities","yt-media-pipeline"],...}` and an HTML document (`<!doctype html>` …) from `dist/`.

- [ ] **Step 4: Stop the server**

Run:
```bash
kill "$(cat /tmp/talos-boot.pid)" 2>/dev/null || true
sleep 1
ps -p "$(cat /tmp/talos-boot.pid)" >/dev/null 2>&1 && echo "STILL RUNNING" || echo "stopped"
```
Expected: `stopped`.

---

### Task 7: Commit the cleanup

**Files:**
- Stage: all cleanup changes, the design doc, and this plan
- Leave unstaged: the 7 WIP experiment files, `00.control_pannel/`, `docs/978-3-319-69459-7_16.pdf`

**Interfaces:**
- Produces: one commit on `feat/turn-exhaustive-dialogue`; the WIP files remain in the working tree.

- [ ] **Step 1: Stage everything, then unstage what must not be committed**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
git add -A
git restore --staged \
  frontend/src/api.ts \
  frontend/src/components/ExperimentConsole.tsx \
  frontend/src/components/ExperimentLauncher.tsx \
  src/core/experiment/logbook.py \
  src/routers/experiment.py \
  tests/test_experiment_creation_api.py \
  tests/test_experiment_logbook.py \
  00.control_pannel \
  docs/978-3-319-69459-7_16.pdf
```

- [ ] **Step 2: Review the staged set**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
git status --short
git diff --cached --stat | tail -20
```
Expected: staged deletions for `assets/`, `app_uses/`, `engines/.../bench_*`, `data/moke.json`, `scripts/legacy/`, `.superpowers/sdd/.gitignore`, `.dockerignore`, `src/audio.py`, `src/core/discourse_graph/EXPERIMENTS/`; staged additions for the design and plan docs; staged modifications only to `.gitignore`, `docs/README.md`, `docs/EXPLAINABILITY_GRAPH.md`, `requirements-notebook.txt`, `docs/VENDORED.md`. Unstaged: exactly the 7 WIP files. Untracked: `00.control_pannel/` and the PDF.

- [ ] **Step 3: Commit**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
git commit -m "chore: repair copied checkout and prune dead code

- repoint venv scripts and Jupyter kernel to the new checkout path (local, gitignored)
- restore vendored engines; keep benchmark fixture folders deleted
- remove retired scripts, caches, session notes and stale configs
- update docs/config references left by the move

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

- [ ] **Step 4: Confirm the post-commit state**

Run:
```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
git status --short
git log -1 --oneline
git log -1 --stat | tail -15
```
Expected: `git status` shows only the 7 WIP files modified and the two untracked local paths; `git log -1` is the cleanup commit; the stat shows the deletions/additions described in Step 2.
