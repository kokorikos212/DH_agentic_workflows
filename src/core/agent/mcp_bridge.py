"""Studio-side client bridge to the ``talos-operator`` MCP server.

Only an operator persona (``chat_gini`` or a note with
``role: system_operator``) opens this bridge. A turn gets one stdio session,
the server's tool schemas in OpenAI ``tools`` format, and an optional snapshot
of ``talos://status/health`` for the system prompt. The session is closed in
``finally``, so a persona turn never leaves an ``mcp_operator.server`` child
behind.

The studio's chat loop is synchronous (a generator run in a threadpool), so
:class:`SyncMcpOperatorBridge` runs the async MCP session on a dedicated
event-loop thread. All enter/call/exit work happens in **one** asyncio task:
anyio's task groups (used by ``ClientSession`` and ``stdio_client``) cannot be
entered in one task and exited in another.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import sys
import threading
from contextlib import AsyncExitStack
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger("talos.core.agent.mcp_bridge")

OPERATOR_SERVER_MODULE = "mcp_operator.server"
HEALTH_URI = "talos://status/health"

DEFAULT_STARTUP_TIMEOUT = 30.0
#: ``run_workspace_command`` accepts up to 600 seconds; leave headroom for
#: process startup and JSON framing so a legitimate long test run is not cut
#: off by the bridge.
DEFAULT_CALL_TIMEOUT = 660.0
DEFAULT_CLOSE_TIMEOUT = 20.0

#: Operator tools exposed inside the public per-user SandboxJail.
PUBLIC_OPERATOR_TOOLS = frozenset({
    "read_project_file", "edit_project_file", "search_workspace",
})


class McpOperatorBridgeError(RuntimeError):
    """The bridge could not start, or one tool call failed."""


def default_project_root() -> Path:
    """The checkout the operator server should act on."""
    configured = (os.environ.get("TALOS_OPERATOR_ROOT")
                  or os.environ.get("TALOS_PROJECT_ROOT"))
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


def default_repo_root() -> Path:
    """Where the ``mcp_operator`` package lives (the subprocess cwd)."""
    return Path(__file__).resolve().parents[3]


def openai_tool_definition(tool: Any) -> Dict[str, Any]:
    """Convert one MCP ``Tool`` into an OpenAI function definition."""
    schema = dict(getattr(tool, "inputSchema", None) or {})
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return {
        "type": "function",
        "function": {
            "name": str(tool.name),
            "description": str(getattr(tool, "description", "") or ""),
            "parameters": schema,
        },
    }


def _parse_arguments(name: str, arguments: Any) -> Dict[str, Any]:
    """Accept the OpenAI tool-call argument string (or an already-parsed dict)."""
    if arguments is None:
        return {}
    if isinstance(arguments, dict):
        return dict(arguments)
    if not isinstance(arguments, str):
        raise McpOperatorBridgeError(
            f"{name} arguments must be a JSON object or string")
    text = arguments.strip()
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise McpOperatorBridgeError(
            f"{name} arguments are not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise McpOperatorBridgeError(
            f"{name} arguments must be a JSON object")
    return payload


def _result_text(result: Any) -> str:
    """Flatten an MCP ``CallToolResult`` into text for the model."""
    parts: List[str] = []
    for block in getattr(result, "content", None) or []:
        if getattr(block, "type", "") == "text":
            parts.append(str(getattr(block, "text", "") or ""))
            continue
        try:
            parts.append(json.dumps(block.model_dump(mode="json"),
                                    ensure_ascii=False))
        except Exception:  # noqa: BLE001 — a non-text block still has a repr
            parts.append(str(block))
    return "\n".join(part for part in parts if part)


class McpOperatorBridge:
    """One async stdio session to ``talos-operator``.

    Use it as an async context manager::

        async with McpOperatorBridge(project_root=root) as bridge:
            tools = bridge.tools
            output = await bridge.call_tool("read_project_file", {...})
    """

    def __init__(
        self,
        *,
        project_root: Optional[Path] = None,
        repo_root: Optional[Path] = None,
        command: Optional[str] = None,
        server_module: str = OPERATOR_SERVER_MODULE,
        read_health: bool = True,
        call_timeout: float = DEFAULT_CALL_TIMEOUT,
        sandbox_root: Optional[Path] = None,
        public_mode: bool = False,
    ) -> None:
        self.project_root = (Path(project_root).expanduser().resolve()
                             if project_root is not None
                             else default_project_root())
        self.repo_root = (Path(repo_root).expanduser().resolve()
                          if repo_root is not None else default_repo_root())
        self.sandbox_root = (Path(sandbox_root).expanduser().resolve(strict=False)
                             if sandbox_root is not None else None)
        self.public_mode = bool(public_mode or self.sandbox_root is not None)
        self.command = command or sys.executable
        self.server_module = server_module
        self.read_health = read_health
        self.call_timeout = call_timeout
        self.tools: List[Dict[str, Any]] = []
        self.health_text = ""
        self._tool_names: set[str] = set()
        self._stack: Optional[AsyncExitStack] = None
        self._session: Optional[ClientSession] = None

    async def __aenter__(self) -> "McpOperatorBridge":
        stack = AsyncExitStack()
        try:
            params = StdioServerParameters(
                command=self.command,
                args=["-m", self.server_module],
                cwd=str(self.repo_root),
                env=self._server_env(),
            )
            read, write = await stack.enter_async_context(
                stdio_client(params))
            session = await stack.enter_async_context(
                ClientSession(read, write))
            await session.initialize()
            self._stack = stack
            self._session = session
            await self._discover()
            return self
        except BaseException:
            try:
                await stack.aclose()
            except BaseException:  # noqa: BLE001 — preserve the real error
                logger.debug("operator bridge startup cleanup failed",
                             exc_info=True)
            raise

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        stack, self._stack = self._stack, None
        self._session = None
        if stack is not None:
            try:
                await stack.aclose()
            except BaseException:  # noqa: BLE001 — cleanup must not mask
                logger.warning("operator bridge shutdown failed",
                               exc_info=True)
        return False

    def _server_env(self) -> Dict[str, str]:
        """Child env: operator root, importable package, inherited defaults.

        ``stdio_client`` merges this over the default environment, so PATH
        and the rest still reach the child. ``cwd`` is the repository that
        contains ``mcp_operator``; the tools themselves are confined to
        ``TALOS_OPERATOR_ROOT``.
        """
        existing = os.environ.get("PYTHONPATH")
        pythonpath = os.pathsep.join(
            entry for entry in (str(self.repo_root), existing) if entry)
        env = {
            "TALOS_OPERATOR_ROOT": str(self.project_root),
            "TALOS_PROJECT_ROOT": str(self.project_root),
            # Keep the child's per-request INFO logs out of the studio's
            # stderr; warnings and errors still surface through the client.
            "TALOS_OPERATOR_LOG_LEVEL": "WARNING",
            "PYTHONPATH": pythonpath,
        }
        if self.sandbox_root is not None:
            env["TALOS_OPERATOR_SANDBOX_ROOT"] = str(self.sandbox_root)
            env["TALOS_PUBLIC_MODE"] = "true"
        elif self.public_mode:
            env["TALOS_PUBLIC_MODE"] = "true"
        return env

    async def _discover(self) -> None:
        assert self._session is not None
        result = await self._session.list_tools()
        server_tools = list(result.tools)
        if self.public_mode:
            server_tools = [
                tool for tool in server_tools
                if str(tool.name) in PUBLIC_OPERATOR_TOOLS
            ]
        self.tools = [openai_tool_definition(tool) for tool in server_tools]
        self._tool_names = {str(tool.name) for tool in server_tools}
        if not self.read_health:
            return
        try:
            resource = await self._session.read_resource(HEALTH_URI)
            self.health_text = "\n".join(
                str(block.text) for block in resource.contents
                if getattr(block, "text", None))
        except Exception as exc:  # noqa: BLE001 — health is optional context
            logger.warning("operator health resource failed: %s", exc)
            self.health_text = ""

    def handles(self, name: str) -> bool:
        """True when *name* is one of the server's tools."""
        return name in self._tool_names

    async def call_tool(self, name: str,
                        arguments: Union[str, Dict[str, Any], None] = None
                        ) -> str:
        """Execute one operator tool and return its text output.

        Raises :class:`McpOperatorBridgeError` for an unknown tool, malformed
        arguments, an MCP tool error, or a timeout; the chat loop turns that
        into an error tool result so the model can retry or apologize.
        """
        if self._session is None:
            raise McpOperatorBridgeError("operator bridge is not open")
        if self.public_mode and name not in PUBLIC_OPERATOR_TOOLS:
            raise McpOperatorBridgeError(
                f"permission denied: tool '{name}' is disabled in public mode")
        if name not in self._tool_names:
            raise McpOperatorBridgeError(f"unknown operator tool: {name}")
        payload = _parse_arguments(name, arguments)
        try:
            # Let the session enforce the timeout on its own request, rather
            # than wrapping the call in a second task: the session's anyio
            # scopes stay in the task that opened it.
            result = await self._session.call_tool(
                name, payload,
                read_timeout_seconds=timedelta(seconds=self.call_timeout))
        except McpOperatorBridgeError:
            raise
        except Exception as exc:  # noqa: BLE001 — transport/protocol error
            raise McpOperatorBridgeError(f"{name} failed: {exc}") from exc

        text = _result_text(result)
        if getattr(result, "isError", False):
            raise McpOperatorBridgeError(
                text or f"{name} returned an error")
        if not text:
            structured = getattr(result, "structuredContent", None)
            if structured is not None:
                text = json.dumps(structured, ensure_ascii=False)
        return text


class SyncMcpOperatorBridge:
    """Synchronous facade used by the studio's thread-per-turn chat loop.

    The async session (enter, calls, exit) runs in a single asyncio task on a
    dedicated daemon thread. Tool calls are posted to that task through a
    queue; the caller blocks on a ``concurrent.futures.Future``.
    """

    def __init__(
        self,
        *,
        project_root: Optional[Path] = None,
        repo_root: Optional[Path] = None,
        command: Optional[str] = None,
        server_module: str = OPERATOR_SERVER_MODULE,
        read_health: bool = True,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
        call_timeout: float = DEFAULT_CALL_TIMEOUT,
        close_timeout: float = DEFAULT_CLOSE_TIMEOUT,
        sandbox_root: Optional[Path] = None,
        public_mode: bool = False,
    ) -> None:
        self._bridge_kwargs: Dict[str, Any] = {
            "project_root": project_root,
            "repo_root": repo_root,
            "command": command,
            "server_module": server_module,
            "read_health": read_health,
            "call_timeout": call_timeout,
            "sandbox_root": sandbox_root,
            "public_mode": public_mode,
        }
        self.startup_timeout = startup_timeout
        self.call_timeout = call_timeout
        self.close_timeout = close_timeout
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._queue: Optional[asyncio.Queue] = None
        self._task: Optional["asyncio.Task[None]"] = None
        self._bridge: Optional[McpOperatorBridge] = None
        self._ready = threading.Event()
        self._startup: "concurrent.futures.Future[McpOperatorBridge]" = (
            concurrent.futures.Future())
        self._closed = False

    # ── context manager / lifecycle ─────────────────────────────────────

    def __enter__(self) -> "SyncMcpOperatorBridge":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def open(self) -> "SyncMcpOperatorBridge":
        if self._bridge is not None:
            return self
        if self._thread is not None:
            raise McpOperatorBridgeError("operator bridge is already closing")
        self._thread = threading.Thread(
            target=self._thread_main, name="talos-operator-bridge",
            daemon=True)
        self._thread.start()
        if not self._ready.wait(self.startup_timeout):
            self.close()
            raise McpOperatorBridgeError(
                "timed out starting the talos-operator MCP server "
                f"after {self.startup_timeout:g}s")
        try:
            self._bridge = self._startup.result(timeout=1)
        except concurrent.futures.TimeoutError as exc:
            self.close()
            raise McpOperatorBridgeError(
                "talos-operator MCP server did not finish starting") from exc
        except Exception as exc:
            self.close()
            if isinstance(exc, McpOperatorBridgeError):
                raise
            raise McpOperatorBridgeError(
                f"could not start the talos-operator MCP server: {exc}"
            ) from exc
        return self

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Normal path: the runner consumes the sentinel after any in-flight
        # call, then closes the MCP session and the child process in the same
        # task that opened it.
        if self._loop is not None and self._queue is not None:
            try:
                self._loop.call_soon_threadsafe(
                    self._queue.put_nowait, None)
            except RuntimeError:
                pass  # the loop already stopped; the runner is exiting
        if (self._thread is not None and self._bridge is None
                and not self._startup.done()):
            # Startup never completed: waiting on the sentinel cannot help
            # because the runner is blocked inside ``__aenter__``. Cancel the
            # runner task so the bridge's own cleanup closes the stdio child.
            self._cancel_runner()
        if self._thread is not None:
            self._thread.join(timeout=self.close_timeout)
            if self._thread.is_alive():
                # A tool call may be holding the runner. Cancel it; the
                # runner's finally still closes the session before exiting.
                self._cancel_runner()
                self._thread.join(timeout=5)
            if self._thread.is_alive():
                logger.warning(
                    "operator bridge thread did not stop within %.0fs",
                    self.close_timeout)
        self._bridge = None
        self._loop = None
        self._queue = None
        self._task = None

    def _cancel_runner(self) -> None:
        loop, task = self._loop, self._task
        if loop is None or task is None or task.done():
            return
        try:
            loop.call_soon_threadsafe(task.cancel)
        except RuntimeError:
            pass  # the loop is already closed

    # ── sync API ────────────────────────────────────────────────────────

    @property
    def tools(self) -> List[Dict[str, Any]]:
        bridge = self._bridge
        return list(bridge.tools) if bridge is not None else []

    @property
    def health_text(self) -> str:
        bridge = self._bridge
        return bridge.health_text if bridge is not None else ""

    def handles(self, name: str) -> bool:
        bridge = self._bridge
        return bridge.handles(name) if bridge is not None else False

    def call_tool(self, name: str,
                  arguments: Union[str, Dict[str, Any], None] = None) -> str:
        if self._closed or self._bridge is None:
            raise McpOperatorBridgeError("operator bridge is not open")
        loop = self._loop
        queue = self._queue
        if loop is None or queue is None:
            raise McpOperatorBridgeError("operator bridge is not open")
        future: "concurrent.futures.Future[str]" = concurrent.futures.Future()

        def enqueue() -> None:
            queue.put_nowait((name, arguments, future))

        try:
            loop.call_soon_threadsafe(enqueue)
        except RuntimeError as exc:
            raise McpOperatorBridgeError(
                "operator bridge is closed") from exc
        try:
            return future.result(timeout=self.call_timeout)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise McpOperatorBridgeError(
                f"{name} timed out after {self.call_timeout:g}s") from exc
        except Exception as exc:
            if isinstance(exc, McpOperatorBridgeError):
                raise
            raise McpOperatorBridgeError(f"{name} failed: {exc}") from exc

    # ── event-loop thread ───────────────────────────────────────────────

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except BaseException:  # noqa: BLE001 — reported through the future
            logger.debug("operator bridge loop exited", exc_info=True)
            if not self._startup.done():
                self._startup.set_exception(
                    McpOperatorBridgeError(
                        "talos-operator bridge loop exited during startup"))
                self._ready.set()

    async def _run(self) -> None:
        """Own the bridge for its whole life inside this one task."""
        self._task = asyncio.current_task()
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        bridge = McpOperatorBridge(**self._bridge_kwargs)
        # ``asyncio.wait_for`` would run ``__aenter__`` in a child task, and
        # anyio's task groups must be exited by the task that entered them.
        # A timer that cancels *this* task keeps enter/exit in one task.
        timer = self._loop.call_later(
            self.startup_timeout, self._task.cancel)
        try:
            await bridge.__aenter__()
        except asyncio.CancelledError:
            if not self._startup.done():
                self._startup.set_exception(McpOperatorBridgeError(
                    "timed out starting the talos-operator MCP server "
                    f"after {self.startup_timeout:g}s"))
            self._ready.set()
            return
        except BaseException as exc:  # noqa: BLE001 — surfaced to the caller
            self._startup.set_exception(exc)
            self._ready.set()
            return
        finally:
            timer.cancel()
        self._startup.set_result(bridge)
        self._ready.set()
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    break
                name, arguments, future = item
                try:
                    output = await bridge.call_tool(name, arguments)
                except asyncio.CancelledError:
                    # Forced shutdown (the runner was cancelled): stop the
                    # loop so its finally closes the session and child.
                    if not future.cancelled():
                        future.cancel()
                    raise
                except BaseException as exc:  # noqa: BLE001 — one call
                    if not future.cancelled():
                        future.set_exception(exc)
                else:
                    if not future.cancelled():
                        future.set_result(output)
        finally:
            await bridge.__aexit__(None, None, None)
