"""Turtle cleanup and syntax repair for LLM-authored RDF.

Three escalating steps, in the order a caller should apply them:

1. :func:`clean_ttl` — strip the markdown fences and prose an LLM wraps
   around its Turtle. Pure string work, no parsing, cannot fail.
2. :func:`ttl_parses` — the gate. Ask rdflib whether the result is valid
   Turtle. Everything downstream depends on this returning ``True``.
3. :func:`repair_ttl` — one **paid** LLM round-trip asking the model to fix
   its own syntax. Only worth spending when step 2 said no; returns ``""``
   rather than raising, so the caller falls back to the canonical benchmark
   graph instead of failing the request.

The ordering is the point: cleaning is free, validation is cheap and local,
and repair costs money. :func:`~talos_src.core.discourse_graph.builder.build_discourse_graph`
calls them in exactly that sequence.
"""

from __future__ import annotations

import json
import logging

logger = logging.getLogger("talos.core.discourse_graph.repair")


def clean_ttl(ttl_text: str) -> str:
    """Strip markdown code fences and surrounding whitespace from Turtle.

    Models trained on chat data habitually answer with ```` ```turtle ````
    fences. rdflib rejects the fence as syntax, so this runs before every
    parse — it is the cheapest possible fix and the most common one needed.
    """
    text = ttl_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def ttl_parses(ttl_text: str) -> bool:
    """True when the cleaned text is valid Turtle.

    The single gate between an LLM response and the canvas: an unparseable
    document would raise inside rdflib during visualization, so it is
    rejected here and replaced by the canonical benchmark graph.
    """
    import rdflib

    try:
        graph = rdflib.Graph()
        graph.parse(data=clean_ttl(ttl_text), format="turtle")
        return True
    except Exception:
        return False


def repair_ttl(ttl_text: str, user_id: str) -> str:
    """One-shot LLM repair pass. Returns the corrected Turtle, or ``""``.

    Sends the broken document back to the model with a repair-only system
    prompt and asks for a JSON object holding a single ``ttl`` string. The
    document is truncated to 6000 characters — a graph that does not fit is
    outside what a repair pass can meaningfully fix anyway.

    Never raises. Every failure mode (no key, network error, malformed JSON,
    a model that answers with prose) collapses to ``""`` so the caller's
    fallback path is a single branch.
    """
    from src.auth_keys import resolve_api_key, resolve_llm_provider  # DH
    from src.config import config  # Digital_Humanities

    try:
        provider = resolve_llm_provider(user_id) or "deepseek"
        active_key = (
            resolve_api_key(user_id, "HF_TOKEN") or config.llm_api_key
            if provider == "hf"
            else resolve_api_key(user_id, "DEEPSEEK_KEY") or config.llm_api_key
        )
        if not active_key:
            logger.info("[repair] no API key for user=%s — skipping repair", user_id)
            return ""
        import openai

        client = openai.OpenAI(
            api_key=active_key,
            base_url=config.llm_base_url
            or ("https://api-inference.huggingface.co/v1" if provider == "hf"
                else "https://api.deepseek.com"),
        )
        response = client.chat.completions.create(
            model=config.llm_model or "deepseek-chat",
            messages=[
                {"role": "system",
                 "content": "You repair Turtle RDF documents. Return a JSON "
                            "object with a single 'ttl' string field holding "
                            "the corrected, strictly valid Turtle. No markdown "
                            "fences, no commentary."},
                {"role": "user", "content": ttl_text[:6000]},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or ""
        parsed = json.loads(content)
        candidate = parsed.get("ttl") if isinstance(parsed, dict) else ""
        return clean_ttl(candidate) if isinstance(candidate, str) else ""
    except Exception as exc:
        logger.warning("[repair] repair pass failed: %s", exc)
        return ""
