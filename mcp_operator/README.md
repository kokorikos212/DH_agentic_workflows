# `talos-operator` — MCP server for the Talos studio

A standalone [Model Context Protocol](https://modelcontextprotocol.io) server
built on the official Python SDK's `FastMCP`. It gives an operator assistant
(`chat-gini`, Claude Code, Cursor, a Studio MCP client bridge, …) a small,
audited tool surface for the Talos checkout:

- read and edit repository files,
- search the workspace by name and content,
- run project commands (tests, git inspection, RAG/CLI scripts),
- summarize experiment and persona-validation reports,
- read studio/lab health and persona dossiers as MCP resources.

The server lives entirely in this directory and imports nothing from
`src/`, `engines/`, or the FastAPI app, so it starts in a few hundred
milliseconds and cannot inherit the studio's runtime state.

## Layout

```
mcp_operator/
├── __init__.py        package marker / version
├── __main__.py        `python -m mcp_operator` entry point
├── server.py          FastMCP server, tools, resources, CLI
└── README.md          this file
tests/test_mcp_operator.py
```

## Install

The server needs the project venv (Python 3.10) and the `mcp` SDK:

```bash
uv pip install --python venv/bin/python 'mcp>=1.9,<2'
# or install the whole pinned set:
uv pip install --python venv/bin/python -r requirements.txt
```

`requirements.txt` pins `mcp==1.30.0`. The `<2` cap is deliberate: mcp 2.x
renamed `FastMCP` to `MCPServer` and changed decorator/transport APIs. When
you migrate to mcp 2.x, replace `FastMCP` with `MCPServer` here and update the
import; the tool/resource code otherwise stays the same.

## Run

From the repository root:

```bash
# stdio — the default, used by Claude Code / Cursor / desktop clients
venv/bin/python -m mcp_operator.server

# streamable HTTP — long-lived server, endpoint is http://127.0.0.1:8765/mcp
venv/bin/python -m mcp_operator.server \
    --transport streamable-http --host 127.0.0.1 --port 8765
```

`--port` defaults to `8765` and `--host` to `127.0.0.1`. Keep the HTTP
transport on loopback: it has no authentication and deliberately exposes
arbitrary shell execution.

The project root is the directory containing `mcp_operator/`, unless
`TALOS_OPERATOR_ROOT` (or the app's `TALOS_PROJECT_ROOT`) names another
checkout. That keeps stdio launches independent of the client's cwd.

## Client configuration

### Claude Code / Cursor / Claude Desktop (stdio)

Ready-to-paste `mcpServers` block — replace `/absolute/path/to/DH_agentic_workflows`
with the checkout path (run `pwd` there):

```json
{
  "mcpServers": {
    "talos-operator": {
      "command": "/absolute/path/to/DH_agentic_workflows/venv/bin/python",
      "args": ["-m", "mcp_operator.server"],
      "env": {
        "PYTHONPATH": "/absolute/path/to/DH_agentic_workflows",
        "TALOS_PROJECT_ROOT": "/absolute/path/to/DH_agentic_workflows"
      }
    }
  }
}
```

Where the block goes:

- **Claude Code** — `.mcp.json` at the repository root (project scope) or
  `claude mcp add`:

  ```bash
  claude mcp add --scope project \
      -e PYTHONPATH="$PWD" -e TALOS_PROJECT_ROOT="$PWD" \
      talos-operator -- "$PWD/venv/bin/python" -m mcp_operator.server
  ```

- **Cursor** — `.cursor/mcp.json` (same `mcpServers` shape).
- **Claude Desktop** — `claude_desktop_config.json` in the Claude config
  directory.

### Streamable HTTP clients

Start the server with `--transport streamable-http`, then point the client at
`http://127.0.0.1:8765/mcp`:

```json
{
  "mcpServers": {
    "talos-operator": {
      "type": "http",
      "url": "http://127.0.0.1:8765/mcp"
    }
  }
}
```

Claude Code uses the `"type": "http"` form above; clients that infer the
transport from `url` can omit `"type"`. If the client runs on another machine,
tunnel the port over SSH rather than binding the server to `0.0.0.0`.

### Studio MCP client bridge

A Studio-side bridge has the same two options: spawn the stdio command above,
or connect to the streamable HTTP endpoint and expose its tools to the studio
agent. The `mcpServers` blocks are the whole contract — no Studio-specific
configuration is required by this server.

The repository ships a stdio bridge at
[`src/core/agent/mcp_bridge.py`](../src/core/agent/mcp_bridge.py), used by the
persona chat endpoint:

- One `mcp_operator.server` session per operator turn, closed in `finally`.
- The MCP tool schemas are converted to OpenAI function definitions for the
  configured Qwen endpoint.
- `talos://status/health` is read at turn start and appended to the operator's
  system prompt as `[OPERATOR ENVIRONMENT — live]`.
- Tool errors and malformed arguments become error tool results, so the model
  can retry instead of ending the turn.

Gating is strict:

- `agent_id == "chat_gini"` **or** frontmatter `role: system_operator` → MCP
  tools alongside the standard memory/peer tools, with up to 8 tool rounds.
- Every other persona keeps its existing memory/peer behavior; the bridge is
  never constructed.

The shipped operator card is
`data/users/Panos/agents/chat_gini/agent.md` (per-user local data, not tracked
by git). **Security note:** the gate is the id/role, so anyone who can write an
agent note with either value can run repository commands through the Studio.
Protect write access to the agent library and project vaults.

## Tools

| Tool | Arguments | Behavior |
|---|---|---|
| `read_project_file` | `path`, `start_line=1`, `end_line=400` | Returns the requested 1-indexed, inclusive slice of a UTF-8 file, capped at 2000 lines per call. Files larger than 25 MB are refused. |
| `edit_project_file` | `path`, `content`, `mode="overwrite"`, `target_block=""` | `overwrite` replaces the file (creating parents); `replace_block` replaces exactly one occurrence of `target_block`. Writes `<name>.bak` for existing files and appends to `logs/operator_audit.jsonl`. Returns JSON (`ok`, `path`, `backup`, `occurrences`, …). |
| `search_workspace` | `directory="."`, `glob_pattern="*"`, `grep_query=""` | Lists matching files, or returns `path:line: text` matches (case-insensitive substring). Skips `.git`, `venv`, `node_modules`, `__pycache__`, embedded `qdrant` stores, binaries, and files > 2 MB. Bounded at 5000 files / 200 matches. |
| `run_workspace_command` | `command`, `timeout_sec=60` | Runs the command through `/bin/sh` in the project root and returns JSON with `returncode`, `stdout`, `stderr`, `duration_ms`, `timed_out`, `warning`. Adds a single-writer warning for `rag/qdrant` commands while port 7860 is listening. |
| `inspect_experiment_reports` | `limit=5` | Newest-first summary of `data/users/*/projects/*/EXPERIMENTS/**/report.json` and `persona_validation_report.json` (from `reports/` or anywhere under `data/`). Returns JSON with topic, agents, turn counts, divergence headline, isolation flags, and validation metrics. |

## Resources

| URI | Returns |
|---|---|
| `talos://status/health` | YAML: studio port 7860 reachability, both lab vLLM endpoints (`139.91.183.23:1234` gemma, `:12345` qwen), and parsed `.env` settings. Secret keys (`LLM_API_KEY`, `HF_TOKEN`, `BRAVE_API_KEY`, …) appear only as `set`/`unset`. |
| `talos://persona/{agent_id}` | YAML: `style_vector`, `persona_anchor`, `display_name`, `mined`, archived dossier summary (evidence tier, session/speech counts, section list, excerpt), and a compact mining-provenance summary when present. Looks in `data/users/*/agents/<id>/agent.md` and the parliament corpus archive; unknown ids return suggestions. |

## Safety model

- **Path confinement** — every filesystem tool resolves paths against the
  project root and rejects `..` or absolute paths that escape it.
- **Backups and audit** — each edit of an existing file writes a sibling
  `.bak` first, and every edit/command appends one JSON line to
  `logs/operator_audit.jsonl` (`logs/` is git-ignored). Failed block edits are
  logged with `"ok": false`.
- **Shell execution is real** — `run_workspace_command` is intentionally not a
  sandbox. Only connect trusted MCP clients, and never expose the HTTP
  transport beyond loopback without an authenticating proxy.
- **Embedded Qdrant is single-writer** — commands that mention `rag/qdrant`
  carry a warning while the studio is listening on port 7860. Stop the studio
  before any ingest/migration, as the existing CLI scripts already require.

## Test

```bash
venv/bin/python -m pytest -q tests/test_mcp_operator.py
```

The tests run entirely against `tmp_path`; they never touch the real
checkout, `.env`, network ports, or Qdrant. For a full end-to-end check:

```bash
# list tools over stdio through the official client
venv/bin/python - <<'PY'
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(
        command="venv/bin/python", args=["-m", "mcp_operator.server"],
        env={"PYTHONPATH": ".", "TALOS_PROJECT_ROOT": "."})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print([tool.name for tool in (await session.list_tools()).tools])

asyncio.run(main())
PY
```
