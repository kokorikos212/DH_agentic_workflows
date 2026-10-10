#!/usr/bin/env python3
"""Natural-language entry point for the YT-Media-Pipeline agentic harness.

.. note::
   **Vendored.** A byte-identical copy of ``yt-media-pipeline/harness_cli.py``,
   which is its canonical home. It lives here so the acquisition harness can
   be driven from the studio's checkout. The only edit is the path binding
   below, which points at the vendored engine under ``engines/`` rather than
   at this file's directory.

Usage
-----
    python harness_cli.py                      # interactive REPL
    python harness_cli.py "harvest channel UC... and export the vault"
    python harness_cli.py --tool harvest --args '{"use_mock": true}'
    python harness_cli.py --manifest           # print the tool catalogue

When the Anthropic SDK and credentials are available, requests are handled
by an agentic loop over the registered tools (default model claude-opus-5).
Without credentials the harness falls back to a deterministic keyword
router so the pipeline stays usable offline.

Visibility & control
--------------------
While the agent works, its reasoning (extended thinking) streams live to the
terminal, every tool call is shown with its arguments, and every tool result
is echoed back — so hallucinated arguments are visible before they cause
damage.

Press Ctrl+C at any time mid-turn to interrupt the agent. You can then:

    [a]bort    stop the turn
    [c]ontinue let the agent redo the interrupted step
    [r]eprompt type a correction that the agent sees as your feedback

Memory
------
The REPL keeps a sliding session memory (last N user/assistant pairs,
default 10) so the agent remembers prior requests; type `clear` to reset the
window. In-memory only — nothing is persisted between sessions.

Flags:
    --no-trace       silence the live reasoning/tool trace
    --no-thinking    disable extended thinking (faster, shallower)
    --max-turns N    session memory window size (default 10)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Optional

# This CLI drives the vendored yt-media-pipeline agent harness (`agent.tools`,
# `agent.registry`, …), so the engine root under engines/ — not this directory
# — is what belongs on sys.path. TALOS_PROJECT_ROOT names this repository as
# the owner of the databases and downloads those tools read and write. See
# docs/VENDORED.md.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
YT_ROOT = PROJECT_ROOT / "engines" / "yt-media-pipeline"
os.environ.setdefault("TALOS_PROJECT_ROOT", str(PROJECT_ROOT))
if str(YT_ROOT) not in sys.path:
    sys.path.insert(0, str(YT_ROOT))

# Register all pipeline tools on the default registry.
import agent.tools  # noqa: F401
from agent.memory import SessionMemory
from agent.prompt import build_system_prompt
from agent.registry import registry

MODEL_ID = "claude-opus-5"
MAX_TOKENS = 16000

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------- #
# Live trace printer (reasoning + tool activity)
# ---------------------------------------------------------------------- #

class TracePrinter:
    """Streams the agent's reasoning and tool activity to stderr in real time.

    Trace output goes to stderr so the final answer on stdout stays clean and
    pipe-able.
    """

    DIM = "\033[2m"
    CYAN = "\033[36m"
    YELLOW = "\033[33m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

    MAX_RESULT_CHARS = 400

    def __init__(self, enabled: bool = True, show_thinking: bool = True):
        self.enabled = enabled
        self.show_thinking = show_thinking
        self._line_open = False
        self._in_thinking = False

    def _write(self, text: str) -> None:
        if self.enabled:
            sys.stderr.write(text)
            sys.stderr.flush()

    def thinking(self, delta: str) -> None:
        """Print a reasoning delta (dim)."""
        if not (self.enabled and self.show_thinking):
            return
        if not self._in_thinking:
            self._end_line()
            self._write(f"{self.DIM}{self.BOLD}reasoning:{self.RESET}{self.DIM} ")
            self._in_thinking = True
        self._write(delta)

    def text(self, delta: str) -> None:
        """Print an assistant text delta."""
        if not self.enabled:
            return
        self._end_line()
        self._write(f"{self.RESET}{delta}")

    def _end_line(self) -> None:
        if self._line_open:
            self._write("\n")
            self._line_open = False
        if self._in_thinking:
            self._write(self.RESET)
            self._in_thinking = False

    def block_end(self) -> None:
        """Called when a content block finishes (newline before next block)."""
        self._end_line()

    def tool_call(self, name: str, arguments: dict) -> None:
        self._end_line()
        self._write(f"\n{self.CYAN}{self.BOLD}⚙ tool:{self.RESET} "
                    f"{self.CYAN}{name}{self.RESET} "
                    f"{self.DIM}{json.dumps(arguments, ensure_ascii=False, default=str)}{self.RESET}\n")

    def tool_result(self, name: str, output: str, is_error: bool = False) -> None:
        color = self.RED if is_error else self.GREEN
        preview = output.strip().replace("\n", " ")
        if len(preview) > self.MAX_RESULT_CHARS:
            preview = preview[: self.MAX_RESULT_CHARS] + " …"
        self._write(f"{color}{self.DIM}◀ result:{self.RESET} "
                    f"{color}{preview}{self.RESET}\n")

    def notice(self, text: str) -> None:
        self._end_line()
        self._write(f"{self.YELLOW}{text}{self.RESET}\n")


# ---------------------------------------------------------------------- #
# LLM agent loop (Anthropic SDK)
# ---------------------------------------------------------------------- #

def _llm_client():
    """Return an Anthropic client, or None when unavailable."""
    try:
        import anthropic
    except ImportError:
        return None
    try:
        return anthropic.Anthropic()
    except anthropic.AuthenticationError:
        return None


def _run_tool(name: str, arguments: dict) -> str:
    """Execute a registered tool; errors become tool_result errors."""
    try:
        result = registry.invoke(name, arguments)
        return result if isinstance(result, str) else json.dumps(
            result, ensure_ascii=False, default=str)
    except Exception as e:  # noqa: BLE001 — surfaced to the model as is_error
        return f"Error: {e}"


def _clean_blocks(content: list) -> list:
    """Keep only text and tool_use blocks (thinking blocks must not be
    re-sent to the API)."""
    return [
        block for block in content
        if getattr(block, "type", None) in ("text", "tool_use")
    ]


def _stream_turn(client, messages: list[dict], tools: list[dict],
                 printer: TracePrinter, thinking_enabled: bool):
    """Stream one model turn, printing deltas live.

    Returns
    -------
    tuple
        (stop_reason, final_message) — the final message carries the
        complete content blocks (including signatures for tool use).
    """
    params: dict[str, Any] = {
        "model": MODEL_ID,
        "max_tokens": MAX_TOKENS,
        "system": build_system_prompt(registry),
        "tools": tools,
        "messages": messages,
    }
    if thinking_enabled:
        params["thinking"] = {"type": "adaptive"}

    with client.messages.stream(**params) as stream:
        for event in stream:
            if event.type == "content_block_delta":
                delta = event.delta
                if delta.type == "thinking_delta":
                    printer.thinking(delta.thinking)
                elif delta.type == "text_delta":
                    printer.text(delta.text)
            elif event.type == "content_block_stop":
                printer.block_end()
        final_message = stream.get_final_message()
    return final_message.stop_reason, final_message


def _interrupt_prompt() -> tuple[str, Optional[str]]:
    """Ask how to handle a mid-turn interruption.

    Returns
    -------
    tuple
        ("abort"|"continue"|"reprompt", correction_text_or_None)
    """
    try:
        choice = input(
            "\n⏸ interrupted — [a]bort, [c]ontinue, "
            "[r]eprompt with a correction > ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "abort", None
    if choice.startswith("r"):
        try:
            correction = input("your correction > ").strip()
        except (EOFError, KeyboardInterrupt):
            return "abort", None
        return ("reprompt", correction) if correction else ("continue", None)
    if choice.startswith("a"):
        return "abort", None
    return "continue", None


def run_command(user_input: str) -> str:
    """Handle one natural-language command with the best available backend.

    Uses the LLM agent loop when the Anthropic SDK and credentials are
    available; falls back to the offline keyword router otherwise.
    """
    client = _llm_client()
    if client is not None:
        return run_agent_turn(client, user_input)
    return run_fallback(user_input)


def run_agent_turn(client, user_input: str,
                   history: list[dict] | None = None,
                   *, trace: bool = True,
                   thinking: bool = True,
                   interactive: bool = True) -> str:
    """Run one agentic loop over the registry tools and return final text.

    Streams reasoning and tool activity live (see TracePrinter) and honours
    Ctrl+C: the user can abort, continue, or inject a correction that is
    appended to the conversation before the agent retries.
    """
    printer = TracePrinter(enabled=trace, show_thinking=thinking)
    messages = list(history or [])
    messages.append({"role": "user", "content": user_input})
    tools = registry.manifest()

    while True:
        # ---- model turn (interruptible) ----
        try:
            stop_reason, final_message = _stream_turn(
                client, messages, tools, printer, thinking_enabled=thinking)
        except KeyboardInterrupt:
            printer.notice("interrupted while the model was reasoning")
            if not interactive:
                return "Interrupted by user."
            action, correction = _interrupt_prompt()
            if action == "abort":
                return "Interrupted by user."
            if action == "reprompt":
                messages.append({"role": "user", "content": correction})
                printer.notice(f"correction noted: {correction}")
            # continue -> the model redoes the interrupted turn
            continue

        # ---- terminal stop reasons ----
        if stop_reason == "refusal":
            category = getattr(getattr(final_message, "stop_details", None),
                               "category", None)
            return f"Refused by the model (category={category})."
        if stop_reason == "end_turn":
            text = "".join(
                block.text for block in final_message.content
                if block.type == "text"
            )
            printer.block_end()
            return text or "(no output)"
        if stop_reason == "max_tokens":
            return "Stopped: max_tokens reached mid-response."
        if stop_reason == "pause_turn":
            # Mirror the paused turn (thinking blocks stripped) and continue.
            messages = [
                {"role": "user", "content": user_input},
                {"role": "assistant",
                 "content": _clean_blocks(final_message.content)},
            ]
            continue

        # ---- tool_use: execute every requested tool (interruptible) ----
        tool_results = []
        interrupted = False
        for block in final_message.content:
            if block.type != "tool_use":
                continue
            name, arguments = block.name, dict(block.input)
            printer.tool_call(name, arguments)
            try:
                output = _run_tool(name, arguments)
            except KeyboardInterrupt:
                printer.notice(f"interrupted while running {name}")
                if not interactive:
                    return "Interrupted by user."
                action, correction = _interrupt_prompt()
                if action == "abort":
                    return "Interrupted by user."
                if action == "reprompt":
                    messages.append({"role": "user", "content": correction})
                    printer.notice(f"correction noted: {correction}")
                    interrupted = True
                    break  # drop this assistant/tool pair; model re-plans
                # continue -> re-execute the same tool
                try:
                    output = _run_tool(name, arguments)
                except KeyboardInterrupt:
                    return "Interrupted by user."
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
            printer.tool_result(name, output,
                                is_error=output.startswith("Error:"))

        if interrupted:
            continue  # correction is in history; skip assistant/tool pair

        messages.append({
            "role": "assistant",
            "content": _clean_blocks(final_message.content),
        })
        messages.append({"role": "user", "content": tool_results})


# ---------------------------------------------------------------------- #
# Offline fallback: keyword intent router
# ---------------------------------------------------------------------- #

_ROUTE_KEYWORDS = {
    "harvest": ["harvest", "crawl", "ingest", "collect", "download data"],
    "video_comments": ["comment", "first comment"],
    "analyze": ["analy", "sentiment", "bert", "classify"],
    "export_obsidian": ["obsidian", "vault", "notes", "markdown", "wiki"],
    "export_rdf": ["rdf", "turtle", "ttl", "semantic", "triple"],
    "run_tests": ["test", "pytest"],
    "read_file": ["read", "show file", "open"],
}

_FALLBACK_INTRO = (
    "No Anthropic client available (install `anthropic` and set "
    "ANTHROPIC_API_KEY for full natural-language control). "
    "Falling back to keyword routing.\n"
)


def run_fallback(user_input: str) -> str:
    """Deterministic router used when no LLM credentials are present."""
    printer = TracePrinter(enabled=True, show_thinking=False)
    lowered = user_input.lower()
    for tool_name, keywords in _ROUTE_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            spec = registry.get(tool_name)
            arguments: dict[str, Any] = {}
            # Best-effort flags the keyword router understands.
            if "mock" in lowered and tool_name in ("harvest", "video_comments"):
                arguments["use_mock"] = True
            if tool_name == "harvest" and "channel" in lowered:
                # Accept simple "channel <ID>" mentions.
                arguments["channel_ids"] = [
                    token for token in user_input.split()
                    if token.startswith("UC")
                ] or None
            if tool_name == "video_comments":
                # Accept "https://...watch?v=ID" or an 11-char ID mention.
                import re
                match = re.search(
                    r"(?:watch\?v=)([\w-]{11})|\b([\w-]{11})\b",
                    user_input)
                if match:
                    arguments["video_id_or_url"] = (
                        match.group(1) or match.group(2))
            printer.tool_call(tool_name, arguments)
            output = _run_tool(tool_name, arguments)
            printer.tool_result(tool_name, output)
            return f"[{tool_name}]\n{output}"
    return (
        _FALLBACK_INTRO
        + "I could not map that request to a tool. Available tools:\n"
        + "\n".join(f"  - {name}: {registry.get(name).description.splitlines()[0]}"
                    for name in registry.names())
    )


# ---------------------------------------------------------------------- #
# CLI
# ---------------------------------------------------------------------- #

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="harness_cli",
        description="Natural-language control harness for yt-media-pipeline.",
    )
    parser.add_argument(
        "command", nargs="?",
        help="Natural-language command (omitted -> interactive REPL)",
    )
    parser.add_argument("--tool", help="Invoke one registered tool directly")
    parser.add_argument("--args", default="{}",
                        help="JSON arguments for --tool")
    parser.add_argument("--manifest", action="store_true",
                        help="Print the tool catalogue and exit")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable debug logging")
    parser.add_argument("--no-trace", action="store_true",
                        help="Silence the live reasoning/tool trace")
    parser.add_argument("--no-thinking", action="store_true",
                        help="Disable extended thinking")
    parser.add_argument("--max-turns", type=int, default=10,
                        help="Session memory window: user/assistant pairs "
                             "to retain (default 10)")
    return parser.parse_args(argv)


def repl(client, trace: bool = True, thinking: bool = True,
         max_turns: int = 10) -> None:
    """Interactive read-eval-print loop with sliding session memory."""
    print("YT-Media-Pipeline harness. Type a request, or /quit to exit.")
    print("Session memory is on — type 'clear' to reset the conversation "
          "window.")
    print("Skills catalogue (skills.md) is loaded into the agent prompt.")
    print("Ctrl+C mid-turn interrupts the agent "
          "(abort / continue / reprompt with a correction).")
    memory = SessionMemory(max_turns=max_turns)
    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in {"/quit", "/exit", "quit", "exit"}:
            break
        if user_input.lower() == "clear":
            memory.clear()
            print("🧹 Session memory cleared.")
            continue
        # Context BEFORE this turn; the turn itself is appended below so the
        # agent sees prior pairs without duplicating the current message.
        previous = list(memory.history)
        if client is not None:
            answer = run_agent_turn(client, user_input, history=previous,
                                    trace=trace, thinking=thinking)
        else:
            answer = run_fallback(user_input)
        memory.add_user_message(user_input)
        memory.add_assistant_message(answer)
        print(f"\n{answer}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(list(argv) if argv is not None else sys.argv[1:])
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    trace = not args.no_trace
    thinking = not args.no_thinking

    if args.manifest:
        print(build_system_prompt(registry))
        return 0

    if args.tool:
        try:
            arguments = json.loads(args.args)
        except json.JSONDecodeError as e:
            print(f"--args is not valid JSON: {e}")
            return 2
        print(_run_tool(args.tool, arguments))
        return 0

    client = _llm_client()
    if client is None:
        print(_FALLBACK_INTRO.strip())
    if args.command:
        if client is not None:
            print(run_agent_turn(client, args.command,
                                 trace=trace, thinking=thinking))
        else:
            print(run_fallback(args.command))
    else:
        repl(client, trace=trace, thinking=thinking,
             max_turns=args.max_turns)
    return 0


if __name__ == "__main__":
    sys.exit(main())
