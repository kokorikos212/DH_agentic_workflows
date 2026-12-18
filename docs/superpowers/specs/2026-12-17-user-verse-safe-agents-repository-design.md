# User Verse Safe, Screen 1 Configuration and Dynamic Repository Design

Date: 2026-12-17

## Intent and why

A researcher should be able to bring their own working data into Talos and
keep using it under their account. Today persona resolution is tied to a
project folder (`<project>/Verse/02.research_vault`). A project without that
folder (for example `Panos/projects/baseline`) shows "Vault unavailable" in
Screen 4 with no way to bring in agents from the researcher's machine.

The structural change introduces a per-user storage area ("the Verse safe")
that receives files uploaded from the researcher's own computer, and moves
its selection/configuration to **Screen 1 (Workspace Gateway)**. The safe is
the user's Verse repository: persona consumers across the system read from
it through dynamic configuration rather than hardcoded project paths. An
expanded version of the "User Database Files" table is added to Screen 1 and
becomes the surface for configuring and managing the Verse; the existing
read-only table stays on Screen 2.

## Goals

- One account-level safe per user, named `<username>_Verse`, quota **5 GiB
  per user** (server-enforced).
- Screen 1 is the single place to configure the user's Verse: upload a
  folder/files from the local computer via the OS folder chooser, browse the
  account data, manage the safe, and choose/clear the active agents
  repository.
- Add an expanded version of the Screen 2 "User Database Files" table and
  its browse/preview/download functions to Screen 1, adapting it into the
  Verse configuration surface. **Screen 2 keeps its existing read-only
  User Database Files tab unchanged.**
- Active repository configuration is persisted server-side and is the dynamic
  input for every hardcoded vault path: Screen 4, experiments (network,
  campaign), deliberation, canvas, peer messaging, dialogue experiments and
  agent tools resolve the configured Verse root instead of
  `<project>/Verse/02.research_vault`.
- Any folder structure inside the repository works: persona notes are found
  recursively wherever they sit.
- Existing project-vault workflows keep working when no safe repository is
  configured.
- Remove the "Talos Namespace Color Tokens" panel from Screen 1.

## Non-goals

- No Screen 2 bulk-link upload UI yet; the safe and generic upload endpoint
  are designed so it can reuse them later.
- No pointer/reference to folders outside Talos: files are copied into the
  system.
- No change to the canonical agent library precedence
  (`data/users/<user>/agents/<id>/agent.md` still overlays vault notes).
- No sharing of one user's safe with another user.
- No safe-entry rename/move UI in this change (delete and create-folder are
  included; rename can come later).
- No automatic migration of existing project vaults into the safe; they stay
  untouched and remain the fallback.

## Approaches considered

1. **Browser folder/file picker + account-level safe + Screen 1 management
   (selected).** The hidden `<input type="file" webkitdirectory multiple>`
   opens the browser's native OS folder dialog; files arrive with relative
   paths and are stored in the user's safe. Screen 1 owns configuration;
   every backend vault consumer resolves the configured root.
2. **Server-side OS dialog copying from an absolute path.** Rejected: only
   works with a desktop session on the backend host, disabled in public
   mode, harder to test.
3. **Project-scoped import inside the project sandbox.** Rejected: does not
   match the requested account-level safe, duplicates storage per project,
   and cannot be a single dynamic input for the whole system.

## Screen 1 experience (Verse configuration and account files)

Screen 1 gains an expanded, full-size **User Verse Safe & Account Files**
workspace below the existing workspace / Key Enclave split (keeping the
existing project sandbox terminal and project Files Table for project-scoped
files). The account/Verse browser is not a compact card: it uses the full
available width, tall list and preview panes, and an **Expand / Fullscreen**
control (matching the terminal's fullscreen affordance) so the account file
database is browsed and configured comfortably. The section contains:

1. **Summary bar**
   - Safe name badge (`<user>_Verse`, e.g. `Panos_Verse`) and quota meter:
     used bytes / 5 GiB with percentage and progress bar (amber above 80%).
   - Active agents repository chip (`Panos_Verse/my_agents`) or "Not set —
     using project vault fallback".
   - Buttons: **Import folder from computer** (primary, OS folder chooser),
     **Upload files**, and **Clear active repository** when one is set.
   - Short explanatory copy: the repository is account-wide and used by
     Screen 4, experiments, deliberation and peer messaging across projects;
     existing project vaults stay on disk untouched.

2. **Agents repositories list**
   - Detected repositories (safe folders directly containing persona notes,
     plus the active folder even if it has zero) with persona count and an
     "Active" badge; each has **Use as agents repository**.
   - Changing the repository calls the API, shows a notice, and refreshes
     the list. Screen 4/experiments pick it up on their next load.

3. **Expanded account file browser** (an expanded version of the Screen 2
   User Database Files table, added here and adapted)
   - Same two-pane layout (list + preview/download) and filter, rooted at
     `data/users/<user>`, with shortcuts `agents/`, `projects/`, `data/`
     and `<user>_Verse/` (safe highlighted).
   - **Outside the safe** (agents, projects, data, etc.) the browser stays
     read-only with the existing "Read-only" cue; credential-bearing files
     stay hidden and refused.
   - **Inside the safe** users are trusted (manual authentication) and may
     store any kind of file/name, including `.env`, `settings.json`,
     `.credentials.json` and binaries; those are listed, previewed/downloaded
     and deleted normally inside `<user>_Verse`. The browser becomes writable:
     toolbar actions
     **Upload folder**, **Upload files**, **New folder**; row/preview actions
     **Use as agents repository** (directories), **Delete** (with
     confirmation; refuses the safe root). Deleting a folder that contains
     the active repository clears the active setting with an explicit
     warning in the confirm dialog.
   - Repository folders are badged with persona count and "Active".
   - Upload target: when browsing inside the safe the upload lands in the
     current safe folder (selected folder name preserved beneath it); when
     browsing outside the safe the import still targets the safe root with a
     visible note saying so. After upload the browser navigates to/refreshes
     the uploaded folder, shows `Uploaded N files (X MB)` and quota usage.
   - If an upload detects a repository and no active repository is set, it is
     selected automatically with a notice; if one is already active, show a
     **Use as agents repository** action instead of silently switching.
   - Collision UX: server returns 409 with colliding paths; the UI asks
     "N files already exist — replace them?" and retries with
     `overwrite=true`. Quota UX: 413 shows remaining vs needed bytes; no
     partial files are written.
   - Loading/error/empty states carry over from the old component with copy
     updated to "Verse safe" wording; existing "Read-only user database"
     footer changes to reflect the writable-inside-safe rule.

4. **Screen 2 stays as-is**
   - Keep the "User Database Files" tab and `UserDatabaseBrowser` render in
     `IngestionSearchTabs.tsx` unchanged (read-only account browser).
   - Share the existing account browser code between Screen 2 (read-only
     mode) and the new expanded Screen 1 Verse-management workspace (writable
     inside the safe); existing `/api/user/files` read endpoints keep
     working for both.

5. **Namespace tokens removal**
   - Delete the "Talos Namespace Color Tokens" card from the Screen 1 Key
     Enclave column (and its standalone startup telemetry line if it only
     served that legend).

### Adoption and first-time UX

- Legacy users with project vaults and no active safe repository see no
  behavior change: the resolver falls back to `<project>/Verse/02.research_vault`
  and existing experiments/Screen 4 keep working.
- `GET /api/user/verse` creates the `<user>_Verse` folder if missing (so it
  appears in the account browser immediately), with zero usage.
- First time a repository is activated, the UI states that it becomes the
  account-wide Verse root across projects; project vaults remain untouched.
- Old `localStorage` persona-folder selections in Screen 4 are ignored: the
  server-side Screen 1 configuration is authoritative.

## Screen 4 behavior

- Screen 4 reads the configured repository through the backend; it no longer
  owns upload or safe-repository selection. Its persona-folder dropdown and
  import button are removed.
- It shows a read-only indicator of the repository in use (or "project vault
  fallback"). On "Vault unavailable" it renders a clear explanation and a
  **Configure Verse in Screen 1** button that switches to Screen 1.
- Legacy `folder` / `persona_folder` request parameters remain supported by
  the backend for compatibility and tests; project-relative folder discovery
  stays available server-side though Screen 4 no longer presents the picker.

## Backend design

### Safe storage, quota and uploads

- New core module `src/core/verse_safe.py` owning:
  - `verse_safe_dir(user_id)` = `<project_root>/data/users/<user>/<user>_Verse`
    (validates the user id; creates on demand for `GET`/upload/mkdir).
  - Quota: default `5 * 1024^3` bytes, overridable by
    `TALOS_VERSE_SAFE_QUOTA_BYTES` read at request time.
  - Safe-relative path validation (structural containment only: no
    absolute/`..`/NUL/backslash, no symlink traversal; any filename allowed
    inside the safe), used bytes calculation, staging upload/move.
  - Audit module `src/core/verse_audit.py`: appends one JSON line per action
    (upload, mkdir, delete, repository info/set/clear, account file
    list/read/download) to `<logs>/verse_actions.jsonl` with timestamp, user,
    action, status, paths, bytes and detail; never logs file contents.
  - Repository discovery inside the safe and active-repository settings
    read/write.
- Upload accepts arbitrary safe-relative paths (folder uploads include their
  top-level folder; single files can sit at the root), optional `destination`
  (safe-relative folder prefix; default root), and `overwrite`. One multipart
  POST per folder with a long frontend timeout; staging lives under the user
  account folder and is cleaned up on any failure. No file-count cap; quota
  checked on net post-upload size (`used - replaced + incoming`) from staged
  files before moving.
- Collision rules: existing regular files refused without `overwrite`;
  with `overwrite=true` regular files are replaced and other files left
  alone; file-vs-directory conflicts refused regardless; directories are
  never recursively deleted by upload; symlinks refused everywhere.
- `detected_repository`: exactly one top-level uploaded folder whose subtree
  contains a persona note → its path; otherwise null.

### Repository configuration and dynamic resolution

- Active repository is stored in `data/users/<user>/settings.json` under
  `agents_repository` (safe-relative string, or absent/null). Writes are
  atomic and preserve `api_keys`, `llm_provider`, etc.
- Repository list: the highest-level non-root folders inside the safe whose
  subtree contains ≥1 `agent-workflow-node` note (safe-relative path,
  recursive `persona_count` under that folder), skipping hidden/generated
  directories; plus the active repository even when it has 0 or is nested.
  This keeps an auto-selected uploaded folder visible after refresh. Any
  existing directory inside the safe can still be set via the browser's
  "Use as agents repository" action. Safe root is not selectable (empty
  string clears).
- New central resolver, e.g. `src/core/vault/repository.py`:
  `resolve_verse_root(user_id, project_id, folder="") -> Path`:
  - explicit `verse:<rel>` → safe folder (error if missing);
  - explicit project-relative folder → today's sandbox behavior;
  - empty folder → active safe repository (clear error if the saved folder
    is missing; never silently fallback) → else legacy
    `<project>/Verse/02.research_vault`.
  `resolve_persona_folder` delegates to it. All vault consumers use the same
  resolver so Screen 4, experiments, deliberation and chat agree.
- Replace hardcoded vault-root construction across backend:
  `src/routers/discourse.py`, `src/core/vault/agents.py`,
  `src/core/experiment/vault.py`, `src/routers/experiment.py` (via
  `vault_root`), `src/routers/deliberation.py`,
  `src/core/deliberation/engine.py`, `src/core/agent/peer_messages.py`,
  `src/core/agent/dialogue_experiment.py`,
  `src/core/agent/tools/experiment_tools.py`, and
  `src/core/experiment/campaign.py` workspace copy (preserve active-repo
  settings/layout in the campaign workspace so its runs resolve the same
  vault).
- **Artifact behavior (call):** the configured Verse root is the single
  research vault, so `EXPERIMENTS/` notes, schemas, network runs, logs,
  overviews and branching reports (`EXPERIMENTS/branching` plus the
  report/inventory resolvers in `experiment.py` and `core/experiment/admin.py`)
  are read/written under it exactly as they were under the project vault.
  When the active repository is in the safe, generated artifacts live there
  and are visible/manageable in Screen 1. When no active repository is
  configured, they stay in the legacy project vault.
- **Quota enforcement (call):** the 5 GiB quota is enforced for uploads
  (413 with no partial files). System-generated artifacts are not refused
  mid-run, but they count in `used_bytes`, so they reduce the remaining
  upload allowance and can push usage over quota until the user deletes
  generated files in Screen 1.
- **Campaign workspace copy:** when the active repository is in the safe,
  `_copy_workspace` copies only the active repository subtree into the
  workspace at the matching safe-relative location
  (`workspace/data/users/<user>/<user>_Verse/<repo>`), and writes a minimal
  synthesized workspace `settings.json` containing only
  `{"agents_repository": "<repo>"}` — never the user's real settings or
  credentials. `output_dir` inside the safe/active repository is rejected,
  as it already is inside the project vault.
- **Reports/inventory:** branching report reads and the experiment inventory
  tools follow the active safe Verse root (`<verse>/EXPERIMENTS/branching`)
  when an active repository is configured; without one the legacy
  project-root `EXPERIMENTS/branching` layout is preserved.
- `src/core/agent/migrate.py` remains a legacy project-vault migration tool;
  `src/core/vault/canvas_parser.py` already receives the vault root
  explicitly, so arbitrary safe folder names work (verify the inferred-root
  fallback only applies when no root is passed). `project_tools.py` stays
  scoped to the project sandbox and does not touch the safe.

### API methods

- `GET /api/user/verse` — ensures safe dir; returns `ok`, `name`, `rel_path`
  (`<user>_Verse`), `used_bytes`, `quota_bytes`, `active_repository`,
  `repositories` (`path`, `label`, `persona_count`, `is_active`).
- `POST /api/user/verse/upload` — multipart `files`, `paths` (same order),
  optional `destination`, `overwrite`. Returns `ok`, `uploaded`, `bytes`,
  `used_bytes`, `quota_bytes`, `detected_repository`, `repositories`.
  Errors: 400 validation, 413 quota, 409 collision, 401 auth.
- `POST /api/user/verse/repository` — JSON `{repository: "<safe-relative>"}`
  (empty/null clears); validates existing folder inside safe; persists and
  returns updated state. (The initial design said `PUT`, but `app.py` CORS
  allows only `GET`/`POST`/`OPTIONS`.)
- `POST /api/user/verse/mkdir` — JSON `{rel_path}` inside safe.
- `POST /api/user/verse/delete` — JSON `{rel_path}` inside safe; refuses
  safe root; clears active repository if it was inside the deleted subtree.
- Existing `/api/user/files`, `/api/user/files/read`,
  `/api/user/files/download` remain the read path for the account browser.

## Verification expectations

- Backend tests with TestClient and temporary `project_root` covering:
  - safe naming, lazy creation, quota (including net overwrite accounting),
    staging cleanup, traversal/absolute/symlink rejection (arbitrary
    filenames inside the safe accepted, credential-like names hidden outside),
    collisions and file/dir conflicts, audit log entries for success/error;
  - repository discovery, get/set/clear validation, settings key
    preservation, stale active repository errors;
  - dynamic resolution in workflow-graph, agent-note/prompt, experiments
    (network/deliberation/canvas/tools) with `verse:` and default active
    repository, plus legacy fallback regression;
  - safe mkdir/delete behavior including active-repository clearing.
- Frontend `npm run lint` and production build; end-to-end smoke on a live
  local server (`initiate.bash -test`) exercising register/login, real
  folder upload to disk, quota, setting repository, Screen 1 account
  browser/management actions, Screen 2 read-only tab still working,
  namespace panel removal, and Screen 4 loading the uploaded agents.

## Left to the builder

- Exact module placement/router registration and helper extraction.
- Streaming/staging mechanics and error payload details within the
  conventions above.
- Copy/visual details of notices and badges within the Screen 1 panel.
