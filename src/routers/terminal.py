"""Sandboxed terminal endpoint (allowlisted command palette).

Beyond the allowlisted shell commands, the terminal exposes virtual
commands that drive the site's pipelines directly: ``ingest`` (stream
pipeline), ``harvest`` (channel pipeline), ``transcribe`` (Whisper ASR)
and ``jobs`` (background-job polling) — the long pipelines run as managed
background jobs, exactly like the REST layer.
"""

import logging
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Body, Depends

from ..core.access import host_only_user

from ..core.ingestion.service import (
    parse_channel_limit,
    run_stream_pipeline,
    submit_channel_job,
    transcribe_local_audio,
)
from ..core.ingestion.jobs import JOB_MANAGER

logger = logging.getLogger("talos.routers.terminal")

router = APIRouter(dependencies=[Depends(host_only_user)])

HELP_TEXT = """================================================================================
🏛️  TALOS: AGENTIC DISCOURSE EXTRACTION & DEMOCRATIC DELIBERATION ENGINE
================================================================================
Author:     Panos Mavroudis (Department of Applied Mathematics)
Supervisor: TALOS Project (AI4SSH) — https://talos-ai4ssh.uoc.gr/
Host Lab:   TALOS Artificial Intelligence for Social Sciences and Humanities
            University of Crete, Greece
================================================================================

OVERVIEW & RESEARCH MISSION:
--------------------------------------------------------------------------------
Talos is an interdisciplinary computational social science framework designed to
evaluate democratic deliberation and political discourse within institutional and
civic bodies (such as student union assemblies and parliamentary sessions).

The original research question investigates whether rival political factions produce
substantive policy divergence on concrete issues, or if practical differences are
minimal—leading to escalated rhetorical framing, ideological posturing, and emotional
intensity to capture collective attention. By translating unstructured
debate records into computable semantic graphs and statistical divergence models,
Talos operationalizes Habermasian communicative action and computational social
choice metrics.

CORE SYSTEM CAPABILITIES & FUNCTIONS:
--------------------------------------------------------------------------------
1. Multi-Tenant Sandboxed Workspaces & Batch Retrieval
   • Structured user authentication, session isolation, and project spaces.
   • Unique execution batch architecture (BATCH_{UUID}) with manifest.json logging
     to process, track, and package bulk multimodal runs via a single ID.

2. Ingestion and Search
   • Media stream and YouTube harvesting via yt-dlp to 16kHz mono audio.
   • Multilingual speech-to-text transcription via Whisper (el, en, cs).
   • Vision-Language OCR for printed manifests, scanned flyers, and council acts.
   • Concept-aware search over the parliamentary corpus and a read-only
     explorer for the user database folder.

3. Micro-Ontology Knowledge Graph Synthesis
   • Extracts natural language arguments into W3C-compliant RDF Turtle (.ttl):
     - IBIS (http://purl.org/ibis#): Friction, issues, positions, rebuttals.
     - AIF (http://www.arg.tech/aif#): Formal claim reification and support edges.
     - SKOS (http://www.w3.org/2004/02/skos/core#): Institutional concept hubs and MTs.
     - PROV-O (http://www.w3.org/ns/prov#): Reified speech acts and speaker attribution.
     - Schema.org: Civic agents, organizations, and aboutness relations.

4. Deterministic Pipeline Invariants (I–V)
   • 100% Graph Connectivity: Automatically binds isolated degree-0 nodes.
   • Speech-Act Noise Filter: Strips phatic chatter and administrative overhead.
   • Typed Edge Directionality: Rigorously structures rebuts/supports vectors.
   • Concise Label Abstraction: Enforces 3–7 word rdfs:label limits.
   • Canonical URI Normalization: Deduplicates coreferences across speaker turns.

5. Discourse Statistics & Vocabulary Divergence Engine
   • Computes Monroe et al. Weighted Log-Odds ratios with uninformative Dirichlet
     priors to isolate discriminative faction vocabularies.
   • Quantifies distributional distance via Jensen-Shannon Divergence (JSD),
     Pearson's Chi-Square (χ²) independence tests, and Vector Cosine Similarity.

6. Interactive Visualization & SPARQL Analytics
   • Talos RDF Viewer: native Obsidian-style SVG canvas with a hand-rolled
     force layout, physics freeze, node filtering and wildcard searches.
   • Thesis SPARQL Suite: Executes queries for Node Divergence (D_nd), Hub-Node
     Centrality (W_hub), and Discourse Quality Index (DQI) benchmarks.
   • Obsidian PKM Vault Exporter: Generates atomic MindPixel notes with YAML frontmatter
     and wikilinks for personal knowledge management.

CLI USAGE EXAMPLES:
--------------------------------------------------------------------------------
• Process a conversation or transcript into an RDF graph:
  $ python run_pipeline.py --input data/assembly.txt --output-dir output/

• Run batch vocabulary divergence across two faction corpora:
  $ python -m src.cli.analyze_factions \\
      --dir-a data/projects/demo/faction_a/ \\
      --dir-b data/projects/demo/faction_b/ \\
      --out-dir analysis_results/

• Launch the complete web studio locally:
  $ python3 app.py (Default: http://localhost:7860)

For project documentation and research updates, visit: https://talos-ai4ssh.uoc.gr/
================================================================================

SITE OPERATION COMMANDS (agentic pipelines — run from this terminal):
--------------------------------------------------------------------------------
  ingest <yt-url|id> [lang]   Full ingestion pipeline (download → SQL → Whisper
                              ASR → transcript → graph synthesis) as a background
                              job; poll with: jobs <id>
  harvest <channel> [n|all]   Register a whole YouTube channel (SQL) and run the
                              pipeline on its first n videos (default: all) as a
                              background job; poll with: jobs <id>
  download <yt-url|id> [fmt] [save_name] [save_path]
                              Download a single video or a whole playlist
                              (fmt: mp3/m4a/wav/mp4; default target
                              input/audio/) as a background job; poll with:
                              jobs <id>
  transcribe <file> [lang]    Whisper ASR on a sandbox audio file (e.g.
                              input/audio/talk.mp3) — saves a Markdown
                              transcript in documents/
  jobs [id]                   List active background jobs, or poll one job's
                              progress and recent logs

NATURAL-LANGUAGE AGENT COMMANDS (type these in the agent window):
--------------------------------------------------------------------------------
  FILE / WORKSPACE
    • "List the project files"            — list_directory
    • "Create a file named <name>"        — write a markdown file
    • "Delete <file>"                     — remove a project file
  MEDIA INGESTION
    • "Ingest <YouTube URL or 11-char ID>"— download + SQL registration
    • "Download <URL> as mp4/mp3/wav/m4a"
    • "Download all playlists of channel UCxxxx"
                                          — enumerate the channel's playlists,
                                            download every video, register in
                                            the pipeline DBs, write a manifest
    • "Transcribe <file path>"            — Whisper ASR (el / en / cs / auto)
  YOUTUBE HARVESTING
    • "Harvest channel UCxxxx"            — channel metadata, video stats, comments
    • "Fetch comments for <video ID or URL>"
    • "Random comment sample"
  DATABASE / ANALYTICS
    • "Status" / "What's in the database?"— row counts across stores
    • "Show DB counts"                    — Channels / Vids / Playlists / comments
    • "Query: <SQL>"                      — read-only SQL (political | player)
  DISCOURSE / ONTOLOGY
    • "POS tag: <sentence>" / "NER <text>"
    • "Visualize <text>"                  — dependency tree / entity display
    • "Analyze conversation: <utterances>"— pragmatics, politeness, toxicity
    • "Generate triples"                  — RDF (IBIS / AIF / SKOS / PROV-O)
    • "Build Obsidian note <filename>.md"
    • "Semantic graph: <topic>"           — network visualization
    • "Read the current text"             — the corpus loaded in the studio, or
                                            the newest transcript in the project
    • "Ask the graph: <question>"         — read-only SPARQL over the active
                                            discourse graph (query shown)
  TYPICAL PIPELINE ORDER
    harvest → transcribe → analyze → generate_triples → build_obsidian_note / export_rdf

AVAILABLE UNIX NAVIGATION COMMANDS:
--------------------------------------------------------------------------------
  cd <project>      Switch active project (e.g., cd parliament_debate_2026)
  cd ..             Move up to /workspaces root directory
  ls [-la]          List directory contents (projects at root, files in project)
  pwd               Print current working directory path
  mkdir <name>      Create a new project workspace directory
  touch <filename>  Create a new file in the current project
  cat <filename>    Display file contents or summary
  rm <target>       Remove a file (or "rm -r <project>" to remove project)
  whoami            Print current authenticated identity
  status            Display gateway and active project telemetry
  clear             Clear the terminal window buffer
  history           Show command execution history
================================================================================"""

# Whitelisted command palette only — no arbitrary shell, no pipes/redirects.
# execute_project_bash additionally confines paths to the project sandbox and
# blocks dangerous commands (its own BLOCKED_COMMANDS guardrail).
TERMINAL_ALLOWED_COMMANDS = {"ls", "pwd", "cd", "cat", "mkdir", "rm", "touch", "tree", "head"}


@router.post("/api/terminal")
def api_terminal(payload: Dict[str, Any] = Body(...),
                 session_user: str = Depends(host_only_user)):
    from src.config import resolve_project_dir  # Digital_Humanities
    from src.auth_keys import resolve_llm_provider  # Digital_Humanities
    from src.tools.terminal import execute_project_bash  # Digital_Humanities

    from ..core.telemetry import log_pipeline

    user_id = session_user
    project_id = payload.get("project_id", "")
    command = payload.get("command", "").strip()
    cwd = payload.get("cwd", "")
    head = command.split()[0].lower() if command else ""
    logger.info("[terminal] user=%s project=%s cwd=%r command=%r",
                user_id, project_id, cwd, command)
    if head == "cd":
        log_pipeline("sandbox_switch", {
            "user": user_id,
            "project": project_id,
            "cwd": cwd,
            "command": command,
        })

    # Virtual commands answered server-side without touching the shell
    if head == "help":
        return {"ok": True, "output": HELP_TEXT, "cwd": cwd}
    if head == "whoami":
        return {"ok": True, "cwd": cwd,
                "output": f"Authenticated identity: {user_id or 'anonymous'}"}
    if head == "status":
        proj = resolve_project_dir(user_id, project_id)
        try:
            n_files = sum(1 for f in proj.rglob("*") if f.is_file()) if proj.exists() else 0
        except Exception:
            n_files = 0
        return {"ok": True, "cwd": cwd, "output": (
            "TALOS GATEWAY TELEMETRY\n"
            f"  user      : {user_id or 'anonymous'}\n"
            f"  project   : {project_id}\n"
            f"  sandbox   : {proj}\n"
            f"  files     : {n_files}\n"
            f"  provider  : {resolve_llm_provider(user_id)}\n"
            f"  health    : {'ok' if proj.exists() else 'project not initialized'}"
        )}

    # ── Site-operation virtual commands (drive the agentic pipelines) ────────
    if head == "ingest":
        parts = command.split()
        if len(parts) < 2:
            return {"ok": False, "cwd": cwd,
                    "error": "Usage: ingest <YouTube URL or video ID> [language]"}
        url = parts[1]
        language = parts[2] if len(parts) > 2 else "Auto-Detect"
        fmt = "mp3"

        def _ingest_runner(job) -> None:
            result = run_stream_pipeline(url, fmt, language, user_id,
                                         project_id, job=job)
            files = result.get("files") or []
            job.result = {"file_path": result.get("file_path"),
                          "video_id": result.get("video_id"),
                          "transcript_chars": len(result.get("text", "")),
                          "files": files,
                          "directory": result.get("directory"),
                          "stages": result.get("stages", [])}
            if not result.get("ok"):
                raise RuntimeError(result.get("error") or "pipeline failed")
            # A playlist initiator stops after the download — there is no
            # transcript to count, so it reports its folder instead.
            detail = (f"{len(files)} files → {result.get('directory')}"
                      if result.get("kind") == "playlist"
                      else f"{len(result.get('text', ''))} chars")
            job.update(status="completed", progress=100.0, stage="completed",
                       detail=detail)

        job_id = JOB_MANAGER.submit("ingest_stream", user_id, project_id,
                                    _ingest_runner)
        logger.info("[terminal] ingest command: %s → job %s", url, job_id)
        return {"ok": True, "cwd": cwd,
                "output": f"Ingestion pipeline started as background job "
                          f"{job_id} for {url}.\nPoll with: jobs {job_id}"}

    if head == "harvest":
        parts = command.split()
        if len(parts) < 2:
            return {"ok": False, "cwd": cwd,
                    "error": "Usage: harvest <channel URL | @handle | UC id> [n|all]"}
        channel = parts[1]
        limit = parse_channel_limit(parts[2] if len(parts) > 2 else "all")
        res = submit_channel_job(channel, user_id, project_id, limit,
                                 process=True)
        if not res.get("ok"):
            return {"ok": False, "cwd": cwd, "error": res.get("error")}
        return {"ok": True, "cwd": cwd,
                "output": f"Channel harvest for \"{res['channel_title']}\" "
                          f"({res['channel_id']}) started as background job "
                          f"{res['job_id']}.\nPoll with: jobs {res['job_id']}"}

    if head == "download":
        # Single video or playlist download via the yt-media-pipeline
        # AudioDownloader engine (core/audio/downloader.py), sandboxed to
        # the project.
        parts = command.split()
        if len(parts) < 2:
            return {"ok": False, "cwd": cwd,
                    "error": "Usage: download <yt-url|id|playlist-url> [fmt] "
                             "[save_name] [save_path]"}
        url = parts[1]
        fmt = parts[2].lower() if len(parts) > 2 else "mp3"
        if fmt not in ("mp3", "m4a", "wav", "mp4"):
            return {"ok": False, "cwd": cwd,
                    "error": f"Unsupported format '{fmt}'. "
                             "Use mp3 (default), m4a, wav or mp4."}
        save_name = parts[3] if len(parts) > 3 else None
        save_path = parts[4] if len(parts) > 4 else None

        proj = resolve_project_dir(user_id, project_id).resolve()
        out_dir = proj / "input" / "audio"
        if save_path:
            given = Path(save_path)
            out_dir = (proj / given).resolve() if not given.is_absolute() \
                else given.resolve()
            if not str(out_dir).startswith(str(proj)):
                return {"ok": False, "cwd": cwd,
                        "error": "save_path escapes the project sandbox."}
        out_dir.mkdir(parents=True, exist_ok=True)

        def _download_runner(job) -> None:
            from core.audio import AudioDownloader  # yt-media-pipeline

            dl = AudioDownloader(
                output_directory=str(out_dir),
                on_event=lambda msg: job.log(f"[download] {msg}"))
            job.update(status="running", progress=5.0, stage="classifying",
                       detail="detecting video or playlist")
            try:
                kind = dl.identify_link_type(url)
            except Exception:
                kind = "unknown"
            job.log(f"[download] link type: {kind}")
            job.update(status="running", progress=10.0, stage="downloading",
                       detail=f"{kind.lower()} download ({fmt})")
            if kind == "Playlist":
                paths = dl.download_playlist(url, fmt=fmt)
            else:
                path = dl.download_video(url, fmt=fmt, save_name=save_name)
                paths = [path] if path else []
            if not paths:
                raise RuntimeError(
                    "Downloader returned no files (unavailable/private?).")
            job.update(status="completed", progress=100.0, stage="completed",
                       detail=f"{len(paths)} file(s) → {out_dir}")
            job.result = {"files": paths, "directory": str(out_dir)}

        job_id = JOB_MANAGER.submit("download", user_id, project_id,
                                    _download_runner)
        logger.info("[terminal] download command: %s (fmt=%s, target=%s) → job %s",
                    url, fmt, out_dir, job_id)
        return {"ok": True, "cwd": cwd,
                "output": f"Download started as background job {job_id} "
                          f"({url}, fmt={fmt}, target={out_dir}).\n"
                          f"Poll with: jobs {job_id}"}

    if head == "transcribe":
        from src.ingestion import save_transcribed_document  # DH

        parts = command.split()
        if len(parts) < 2:
            return {"ok": False, "cwd": cwd,
                    "error": "Usage: transcribe <file> [language]"}
        raw = parts[1]
        language = parts[2] if len(parts) > 2 else "Auto-Detect"
        proj = resolve_project_dir(user_id, project_id).resolve()
        given = Path(raw)
        target = (proj / given).resolve() if not given.is_absolute() \
            else given.resolve()
        if not str(target).startswith(str(proj)):
            return {"ok": False, "cwd": cwd,
                    "error": "Path escapes the project sandbox."}
        if not target.is_file():
            return {"ok": False, "cwd": cwd,
                    "error": f"Audio file not found: {raw}"}
        asr = transcribe_local_audio(str(target), language)
        if not asr.get("ok"):
            return {"ok": False, "cwd": cwd, "error": asr.get("error")}
        saved = save_transcribed_document(user_id, project_id, target.stem,
                                          asr["text"])
        return {"ok": True, "cwd": cwd,
                "output": f"Transcription complete ({len(asr['text'])} chars). "
                          f"{saved}.\n\n{asr['text'][:500]}"}

    if head == "jobs":
        parts = command.split()
        if len(parts) > 1:
            state = JOB_MANAGER.get(parts[1])
            if state is None:
                return {"ok": False, "cwd": cwd,
                        "error": f"Unknown job {parts[1]}."}
            snap = state.snapshot()
            lines = [f"job {snap['id']} ({snap['kind']})",
                     f"  status   : {snap['status']}",
                     f"  progress : {snap['progress']}%",
                     f"  stage    : {snap['stage']}",
                     f"  detail   : {snap['detail'] or '—'}",
                     "  recent logs:"]
            lines += [f"    {l}" for l in snap["logs"][-8:]]
            return {"ok": True, "cwd": cwd, "output": "\n".join(lines)}
        jobs = JOB_MANAGER.list_jobs(user_id=user_id, project_id=project_id)
        active = [j for j in jobs if j["status"] not in ("completed", "failed")]
        lines = [f"  {j['id']}  {j['kind']:16s} {j['status']:9s} "
                 f"{j['progress']:5.1f}%  {j['detail'] or j['stage']}"
                 for j in active]
        return {"ok": True, "cwd": cwd,
                "output": "Active background jobs:\n"
                          + ("\n".join(lines) if lines else "  (none)")}

    if head not in TERMINAL_ALLOWED_COMMANDS:
        return {"ok": False, "cwd": cwd,
                "error": (f"Command '{head or '(empty)'}' not allowed. Available: "
                          + ", ".join(sorted(TERMINAL_ALLOWED_COMMANDS)))}
    if any(ch in command for ch in ("|", ";", "&&", ">", "<", "$(", "`")):
        return {"ok": False, "cwd": cwd,
                "error": "Shell metacharacters (pipes, redirects, substitutions) are not allowed."}
    try:
        output, new_cwd = execute_project_bash(user_id, project_id, command, cwd)
        return {"ok": True, "output": output, "cwd": new_cwd}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "cwd": cwd}
