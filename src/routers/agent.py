"""Conversational agent endpoints, dispatched through the ToolRegistry.

The DeepSeek loop is unchanged in behavior: DH pipeline tools (via its tool
map) plus every registered studio tool, with the same reply/tool_calls JSON
shapes the SPA expects.
"""

import json
import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body

from ..core.agent.context import set_agent_context
from ..core.agent.registry import TOOL_REGISTRY
from ..core.agent.tools.discourse_tools import ontology_brief
from ..paths import YT_SRC

logger = logging.getLogger("talos.routers.agent")

router = APIRouter()

_AGENT_SYSTEM_PROMPT: Optional[str] = None

#: Caps on the per-request context posted by the SPA. The corpus rides along
#: with every agent message, so an accidental multi-megabyte paste must not
#: become a multi-megabyte prompt; the TTL cap only stops a runaway body.
_CONTEXT_CORPUS_MAX = 50_000
_CONTEXT_TTL_MAX = 2_000_000


def _extract_yt_agent_prompt() -> str:
    """Pull the YT-Media-Pipeline agent charter + skills catalogue as text
    (read from source, no package import side effects)."""
    try:
        import ast
        module_text = (YT_SRC / "agent" / "prompt.py").read_text(encoding="utf-8")
        tree = ast.parse(module_text)
        parts: List[str] = []
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "SYSTEM_PROMPT":
                        parts.append(ast.literal_eval(node.value))
        skills = YT_SRC / "skills.md"
        if skills.is_file():
            parts.append("## Skills\n" + skills.read_text(encoding="utf-8").strip())
        return "\n".join(part for part in parts if part)
    except Exception:
        return ""


def _build_agent_system_prompt() -> str:
    """Compose the studio agent prompt from the two project charters:
    Digital_Humanities (ontologist pipeline prompt) and yt-media-pipeline
    (agent charter + skills), plus the live registry tool manifest."""
    from src.tools import ALL_TOOL_DEFINITIONS  # Digital_Humanities

    blocks = [
        "You are the Talos Discourse Studio agent, a conversational assistant "
        "for a computational social science workbench that turns deliberative "
        "discourse into RDF knowledge graphs (IBIS/AIF/SKOS/PROV-O), SPARQL "
        "analytics and corpus statistics. Reply in natural language and match "
        "the user's tone; use the callable tools below when the request maps "
        "to one of them, and never claim to have run a tool you did not call.",
    ]
    try:
        from src.prompts import SYSTEM_PROMPT as _DH_PROMPT
        blocks.append("## Digital Humanities pipeline instructions\n" + _DH_PROMPT)
    except Exception:
        pass
    yt_prompt = _extract_yt_agent_prompt()
    if yt_prompt:
        blocks.append("## YT-Media-Pipeline agent charter (capabilities & skills)\n"
                      + yt_prompt[:6000])

    def _fmt_tools(defs) -> str:
        return "\n".join(
            f"- **{t.get('function', {}).get('name')}**: "
            f"{t.get('function', {}).get('description', '').strip()}"
            for t in defs)

    blocks.append("## Callable tools\n"
                  + _fmt_tools(ALL_TOOL_DEFINITIONS)
                  + "\n\n## Studio tools\n"
                  + _fmt_tools(TOOL_REGISTRY.get_definitions()))
    # Static block (namespaces, graph structure, how to answer from SPARQL),
    # generated from the ontology — nothing per-request enters this prompt.
    blocks.append(ontology_brief())
    return "\n\n".join(blocks)


def get_agent_system_prompt() -> str:
    """Build the system prompt once, lazily (import-order safe)."""
    global _AGENT_SYSTEM_PROMPT
    if _AGENT_SYSTEM_PROMPT is None:
        _AGENT_SYSTEM_PROMPT = _build_agent_system_prompt()
    return _AGENT_SYSTEM_PROMPT


@router.get("/api/agent/tools")
def api_agent_tools():
    """Tool descriptions drawn from the Digital_Humanities pipeline and the
    studio ToolRegistry."""
    from src.tools import ALL_TOOL_DEFINITIONS  # Digital_Humanities

    return {"ok": True, "tools": [
        {"name": t.get("function", {}).get("name", ""),
         "description": t.get("function", {}).get("description", ""),
         "parameters": t.get("function", {}).get("parameters", {}).get("properties", {})}
        for t in (ALL_TOOL_DEFINITIONS + TOOL_REGISTRY.get_definitions())
    ]}


@router.post("/api/agent")
def api_agent(payload: Dict[str, Any] = Body(...)):
    """Conversational agent backed by the real DeepSeek API, with tool-calling
    over the Digital_Humanities pipeline tool map (the same tools the
    agentic synthesis loop uses) plus the studio ToolRegistry."""
    from src.auth_keys import resolve_api_key, resolve_llm_provider  # DH
    from src.config import config  # Digital_Humanities
    from src.pipeline import _build_tool_map  # Digital_Humanities
    from src.tools import ALL_TOOL_DEFINITIONS, filter_tool_definitions  # DH

    message = payload.get("message", "").strip()
    if not message:
        return {"ok": False, "error": "Empty message."}
    user_id = payload.get("user_id", "")
    history = payload.get("history", []) or []

    # Per-request ambient context for the corpus/graph tools (see
    # core.agent.context): the buffer on screen and the graph on the canvas
    # travel beside the message, never through tool arguments — the corpus is
    # untrusted text and must not be able to redirect a tool at another
    # source. FastAPI runs this sync endpoint in a threadpool worker whose
    # context is a per-call copy, so the value is confined to this request.
    corpus = payload.get("corpus") if isinstance(payload.get("corpus"), str) else ""
    ttl = payload.get("ttl") if isinstance(payload.get("ttl"), str) else ""
    set_agent_context(
        corpus=corpus[:_CONTEXT_CORPUS_MAX],
        ttl=ttl[:_CONTEXT_TTL_MAX],
        corpus_source="the studio corpus buffer" if corpus else "",
        ttl_source="the active graph on the canvas" if ttl else "",
    )
    logger.info("[agent] message=%r history=%d turns user=%s "
                "(context: corpus=%d chars, ttl=%d chars)",
                message[:120], len(history), user_id, len(corpus), len(ttl))

    provider = resolve_llm_provider(user_id) or config.llm_provider or "deepseek"
    model = config.llm_model or "deepseek-chat"
    if provider == "hf" and model == "deepseek-chat":
        model = "Qwen/Qwen2.5-72B-Instruct"
    active_key = (
        resolve_api_key(user_id, "HF_TOKEN") or config.llm_api_key
        if provider == "hf"
        else resolve_api_key(user_id, "DEEPSEEK_KEY") or config.llm_api_key
    )
    if not active_key:
        return {"ok": False,
                "error": "No API key configured for the agent. Save a DeepSeek "
                         "key in the Client Key Enclave (Screen 1) first."}

    import openai
    client = openai.OpenAI(
        api_key=active_key,
        base_url=config.llm_base_url
        or ("https://api-inference.huggingface.co/v1" if provider == "hf"
            else "https://api.deepseek.com"),
    )

    tool_defs = (filter_tool_definitions(set()) or ALL_TOOL_DEFINITIONS) \
        + TOOL_REGISTRY.get_definitions()
    tool_map = _build_tool_map(set())

    messages = [{"role": "system", "content": get_agent_system_prompt()}]
    for item in history[-8:]:
        role = item.get("role")
        if role in ("user", "assistant") and item.get("content"):
            messages.append({"role": role, "content": str(item["content"])[:2000]})
    messages.append({"role": "user", "content": message})

    tool_log: List[Dict[str, Any]] = []
    _agent_t0 = time.monotonic()
    for _iteration in range(1, 7):
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "tools": tool_defs,
            "tool_choice": "auto",
        }
        try:
            _llm_t0 = time.monotonic()
            response = client.chat.completions.create(**kwargs)
            logger.info("[agent] iteration %d: LLM call %.1fs (%s)",
                        _iteration, time.monotonic() - _llm_t0, model)
        except Exception as exc:
            logger.warning("[agent] LLM request failed: %s", exc)
            return {"ok": False, "error": f"LLM request failed: {exc}",
                    "tool_calls": tool_log}
        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls
        if not tool_calls:
            logger.info("[agent] final reply in %.1fs (%d chars)",
                        time.monotonic() - _agent_t0,
                        len(response_message.content or ""))
            return {"ok": True, "reply": response_message.content or "",
                    "tool_calls": tool_log}
        messages.append(response_message)
        for tool_call in tool_calls:
            name = tool_call.function.name
            logger.info("[agent] tool call → %s", name)
            try:
                args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
                result, status = "Error: could not parse tool arguments.", "error"
            else:
                handler = tool_map.get(name)
                if handler is None and name in TOOL_REGISTRY.names():
                    _project_id = payload.get("project_id", "")

                    def _call_registry_tool(**kwargs):
                        return TOOL_REGISTRY.dispatch(name, user_id, _project_id,
                                                      kwargs)

                    handler = _call_registry_tool
                if handler is None:
                    result, status = f"Unknown tool '{name}'.", "error"
                else:
                    try:
                        _tool_t0 = time.monotonic()
                        result = str(handler(**args))[:4000]
                        logger.info("[agent] tool %s done in %.1fs (status handled)",
                                    name, time.monotonic() - _tool_t0)
                        status = "done"
                    except Exception as exc:
                        result, status = f"Tool error: {exc}", "error"
                        logger.warning("[agent] tool %s raised: %s", name, exc)
            entry: Dict[str, Any] = {"tool": name, "details": str(args)[:200],
                                     "status": status}
            # A SPARQL query is shown to the user in full; `details` is capped
            # at 200 chars and would cut it mid-clause.
            if isinstance(args.get("sparql"), str) and args["sparql"].strip():
                entry["query"] = args["sparql"]
            tool_log.append(entry)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })
    return {"ok": True, "reply": "(stopped after max tool iterations)",
            "tool_calls": tool_log}
