"""Local-only, per-boot split-stream telemetry.

One server boot owns one ``run_<timestamp>_<pid>`` directory under
``TALOS_LOGS_DIR`` (default ``<repo>/logs``).  Five append-only JSONL streams
partition pipeline, agent, RAG/NLP, experiment and research-note events.
The retention guard raises :class:`LogRetentionThresholdExceeded` only when
the root is at least 50 MB *and* a historical run is older than 20 days;
deleting or compressing logs is always an explicit user action.

Public surface::

    from talos_src.core.telemetry import (
        init_run_telemetry, shutdown_run_telemetry,
        log_pipeline, log_agent_turn, log_rag_nlp, log_experiment,
        write_user_note, check_retention_policy, compute_retention_status,
        list_runs, read_events, export_events_text, delete_runs,
        compress_runs, resolve_active_run, attach_run,
    )
"""

from .conversation_store import (
    ConversationLog,
    ConversationLogError,
    conversations_dir,
    list_conversations,
    load_conversation,
    render_markdown,
    resolve_conversation_file,
    save_transcript,
)
from .logger import (
    TelemetryRunManager,
    attach_run,
    check_retention_policy,
    compress_runs,
    compute_retention_status,
    default_logs_root,
    delete_runs,
    export_events_text,
    get_run_manager,
    init_run_telemetry,
    list_runs,
    log_agent_turn,
    log_experiment,
    log_pipeline,
    log_pipeline_external,
    log_rag_nlp,
    read_events,
    resolve_active_run,
    run_detail,
    scrub_secrets,
    shutdown_run_telemetry,
    write_user_note,
)
from .models import (
    DEFAULT_MAX_AGE_DAYS,
    DEFAULT_THRESHOLD_BYTES,
    SUBSYSTEM_LABELS,
    SUBSYSTEMS,
    LogRetentionThresholdExceeded,
    RetentionStatus,
    RunManifest,
    RunSummary,
    TelemetryError,
    TelemetryEvent,
)

__all__ = [
    "ConversationLog",
    "ConversationLogError",
    "conversations_dir",
    "list_conversations",
    "load_conversation",
    "render_markdown",
    "resolve_conversation_file",
    "save_transcript",
    "DEFAULT_MAX_AGE_DAYS",
    "DEFAULT_THRESHOLD_BYTES",
    "SUBSYSTEMS",
    "SUBSYSTEM_LABELS",
    "LogRetentionThresholdExceeded",
    "RetentionStatus",
    "RunManifest",
    "RunSummary",
    "TelemetryError",
    "TelemetryEvent",
    "TelemetryRunManager",
    "attach_run",
    "check_retention_policy",
    "compress_runs",
    "compute_retention_status",
    "default_logs_root",
    "delete_runs",
    "export_events_text",
    "get_run_manager",
    "init_run_telemetry",
    "list_runs",
    "log_agent_turn",
    "log_experiment",
    "log_pipeline",
    "log_pipeline_external",
    "log_rag_nlp",
    "read_events",
    "resolve_active_run",
    "run_detail",
    "scrub_secrets",
    "shutdown_run_telemetry",
    "write_user_note",
]
