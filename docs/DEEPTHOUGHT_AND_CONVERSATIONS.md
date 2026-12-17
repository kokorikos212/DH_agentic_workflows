# DeepThought (slow System 2) and conversation logs

## Request contract

`POST /api/discourse/canvas-agent-chat`, `POST /api/agent`,
`POST /api/agent/stream` (the Talos general agent and its sub-agents) and
`POST /api/sparql/assistant` all accept the same three optional fields:

| field | values | meaning |
|---|---|---|
| `deep_thought` | boolean | run the slow System-2 protocol for this turn |
| `thinking_tier` | `auto` \| `trivial` \| `standard` \| `deliberative` | force a tier; `auto` uses the adaptive classifier |
| `reasoning_depth` | `standard` \| `deep` \| `exhaustive` | legacy alias: standard/exhaustive force a tier; deep means auto |

`session_id` groups successive browser turns into one saved conversation on
the canvas chat endpoint.

Deep thinking is **on by default** for every chat surface — the configured
LLM endpoints (Qwen 4, Gemma 4) send `enable_thinking=true` and the agent,
persona, peer and SPARQL chats apply the slow System-2 protocol. Passing
`deep_thought: false` turns it off for one turn; `LLM_DEEPTHOUGHT_ENABLED=0`
(or `LLM_THINKING=0`) in the environment/`.env` turns it off deployment-wide.
The general agent keeps thinking on short substantive commands and only
downshifts flow-control turns ("continue", "thanks") to trivial; its system
prompt uses the tool-oriented agent protocol (`surface="agent"`). Its final
envelope carries the aggregated `deep_thought` trace, and the Studio renders
a deep-thinking toggle and status badge in the Talos Agentic Terminal corner.

The Studio chat toggle lets the researcher switch the depth per chat. The
old `Powered by …` placeholder in the Talos agent message footer is gone; the
same corner now shows the deep-thinking status and tier, and the header
carries a compact `Deep thinking` on/off toggle.

`POST /api/discourse/experiments/run` and `/experiments/network/run` accept
the same fields plus `allow_system1_fatigue`. Deliberation defaults to
`SYSTEM_2`, `deep_thought=true`, an initial cognitive budget of 10,000 tokens
and `enforce_slow_system2=true`. `allow_system1_fatigue=true` is the only
supported way to let token pressure downshift a turn to System 1.

## Reasoning extraction

`src/core/agent/deepthought.py` reads both provider conventions:

* `message.reasoning_content` (DeepSeek/vLLM) or `message.reasoning`;
* inline `<think>…</think>` / `<thinking>…</thinking>` blocks.

The trace is stripped **before** the reply becomes a history entry, is
trimmed, or is embedded. The visible reply is unchanged; the trace travels in
the `deep_thought` envelope:

```json
"deep_thought": {
  "enabled": true, "mode": "SYSTEM_2", "depth": "deep",
  "reasoning_text": "…", "reasoning_tokens": 1420,
  "self_critique_applied": true, "max_tokens": 3072
}
```

A provider that rejects `extra_body.chat_template_kwargs` or
`reasoning_effort` gets one retry without those fields; the visible turn is
never failed by an optional reasoning field.

## The three-stage protocol

The system prompt appends `DEEPTHOUGHT_PROTOCOL_EN` / `_EL`: initial draft →
instruction re-audit (fidelity, topic adherence, chunk-id/foreign-script bleed,
cadence) → revised final utterance outside `<think>`. The protocol lives in
`src/core/agent/deepthought.py`, is appended by `persona_prompt_compiler.py`
and by every runtime surface.

The budget is a **strict ceiling, not a target**:

- simple prompts (greetings, `continue`, single-fact questions): 0–60
  thinking tokens, then immediate `</think>`;
- standard policy/debate prompts: at most the active ceiling `B_think`,
  stopping as soon as a valid three-point outline exists;
- quarter checkpoints: Q1 RAG/intent bullets, Q2 three-move outline, Q3
  fact/persona check, Q4 (>75%) hard stop and final answer;
- early exit is mandatory: a check finished at 15% of the budget stops
  immediately. Counting words per sentence inside `<think>` is forbidden.

### Adaptive tiers

`classify_thinking_tier(user_message, is_experiment)` in
`src/core/agent/persona_prompt_compiler.py` picks the smallest tier:

| tier | trigger | thinking | `max_tokens` |
|---|---|---|---|
| `trivial` | flow control, or ≤10 words with no policy/contrast terms | off | 220 |
| `standard` | normal single question / single-axis probe | 1024 | 1474 |
| `deliberative` | multi-constraint, long, or experiment prompts | 4000 | 4450 |

Every thinking tier keeps at least 450 tokens for the visible answer.
`thinking_tier=auto` (the Studio default) uses the classifier; an explicit
`trivial` / `standard` / `deliberative` forces a tier. The DeepThought
envelope reports `tier`, `thinking_budget_cap` and
`actual_reasoning_tokens`.

### Ceiling watchdog

While streaming, the private trace is estimated as it arrives. If it reaches
the active ceiling without any visible text, the stream is stopped and one
direct-answer request is made with thinking disabled and at least 450 tokens
reserved. The trace records
`[Thinking ceiling reached — output final Greek response now.]` and the turn
can never end with an empty bubble. Non-streaming runners apply the same
direct fallback when `actual_reasoning_tokens >= thinking_budget`.

## Conversation persistence

`src/core/telemetry/conversation_store.py` writes two files per session under

```text
<PROJECT_ROOT>/data/users/<user>/projects/<project>/Verse/conversations_log/
    YYYYMMDD_HHMMSS_<session>.json
    YYYYMMDD_HHMMSS_<session>.md
```

Every completed turn flushes both files atomically (`.tmp` + `os.replace`)
and emits `CONVERSATION_SAVED` to the active telemetry run. Chat, the standard
experiment runner, live network diffusion and the branching CLI all write
here. The Markdown is Obsidian-compatible; each reasoning trace is a
collapsed `<details><summary>DeepThought Trace</summary>` block.

Browsing API:

* `GET /api/discourse/conversations?user_id=&project_id=` — list summaries;
* `GET /api/discourse/conversations/file?...&name=` — download `.json`/`.md`;
* `POST /api/discourse/conversations/save` — manual snapshot from the browser.

The Studio chat header has a **Saved Conversations** drawer (list, open,
download, save current). The experiment launcher carries the DeepThought
toggle, reasoning-depth selector and the explicit fatigue-ablation checkbox.
