"""Slow System-2 reasoning, reasoning-trace extraction and request options.

DeepThought has three jobs:

1. **Allocate room to think.**  A reasoning model writes its chain of thought
   before the answer, so a small ``max_tokens`` lets the thinking consume the
   whole budget and returns an empty utterance.  The default budget here is
   3,072 tokens: roughly 2,000 for the private trace and 600 for the answer.
2. **Keep the trace out of the speech.**  Endpoints disagree about where the
   trace lives — ``message.reasoning_content`` on DeepSeek/vLLM, inline
   ``<think>…</think>`` tags on Qwen templates — so both are extracted and
   stripped before a reply becomes a turn, a history entry or an embedding.
3. **Make the self-audit mandatory.**  The protocol below tells the model to
   draft privately, re-audit the draft against every instruction, and emit
   only the corrected utterance outside ``<think>``.

Nothing here imports the RAG or experiment packages, so every surface can use
it without an import cycle.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

#: Visible reasoning budgets, in tokens.
DEPTH_BUDGETS: Dict[str, int] = {
    "standard": 1024,
    "deep": 3072,
    "exhaustive": 4096,
}
DEFAULT_DEPTH = "deep"
DEFAULT_MAX_TOKENS = DEPTH_BUDGETS[DEFAULT_DEPTH]
DEFAULT_REASONING_EFFORT = "high"

SYSTEM_1 = "SYSTEM_1"
SYSTEM_2 = "SYSTEM_2"

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    return default


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return raw.strip() if raw and raw.strip() else default


def _env_int(name: str, default: int, *, minimum: int = 64,
             maximum: int = 131_072) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _config_attr(name: str, default: Any) -> Any:
    """Read a field from the engine ``src.config.config`` when bound.

    The app's ``.env`` is parsed into that singleton by ``load_env()`` and is
    not exported to ``os.environ``; reading it here makes ``LLM_DEEPTHOUGHT_*``
    and ``LLM_REASONING_EFFORT`` written in ``.env`` actually reach chat
    surfaces.  A missing engine binding (bare unit-test import) falls back
    to *default*.
    """
    try:
        from src.config import config as _cfg
    except Exception:  # noqa: BLE001 — engine path not bound
        return default
    value = getattr(_cfg, name, None)
    return default if value is None else value


def _configured_deepthought_enabled() -> bool:
    raw = os.environ.get("LLM_DEEPTHOUGHT_ENABLED")
    if raw is not None and raw.strip():
        return _env_bool("LLM_DEEPTHOUGHT_ENABLED", True)
    value = _config_attr("llm_deepthought_enabled", True)
    return bool(value)


def _configured_reasoning_effort() -> str:
    raw = os.environ.get("LLM_REASONING_EFFORT")
    if raw and raw.strip():
        return raw.strip()
    value = str(_config_attr("llm_reasoning_effort", "") or "").strip()
    return value or DEFAULT_REASONING_EFFORT


def normalize_depth(depth: Optional[str]) -> str:
    """A known depth name, or the default; never raises."""
    key = str(depth or "").strip().lower()
    return key if key in DEPTH_BUDGETS else DEFAULT_DEPTH


@dataclass(frozen=True)
class DeepThoughtConfig:
    """One turn's reasoning policy."""

    enabled: bool = True
    depth: str = DEFAULT_DEPTH
    max_tokens: int = DEFAULT_MAX_TOKENS
    #: The private trace cap.  It is a ceiling, never a target; the visible
    #: answer reserves at least ``reserve_tokens`` of ``max_tokens``.
    thinking_budget: int = 0
    reserve_tokens: int = 450
    tier: str = "auto"
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    #: The protocol is mandatory in System 2; turning it off leaves a plain
    #: extended-token turn for controlled ablations.
    self_critique: bool = True
    cognitive_mode: str = SYSTEM_2

    @classmethod
    def from_tier(cls, tier: Mapping[str, Any]) -> "DeepThoughtConfig":
        """Build the policy chosen by ``classify_thinking_tier``."""
        enabled = bool(tier.get("enable_thinking"))
        return cls(
            enabled=enabled,
            depth=str(tier.get("tier") or "standard"),
            max_tokens=max(1, int(tier.get("max_tokens") or 220)),
            thinking_budget=max(0, int(tier.get("thinking_budget") or 0)),
            reserve_tokens=max(0, int(tier.get("reserve_tokens") or 450)),
            tier=str(tier.get("tier") or "standard"),
            reasoning_effort=_configured_reasoning_effort(),
            self_critique=enabled and _env_bool("LLM_SELF_CRITIQUE", True),
        )

    @classmethod
    def from_env(cls, *, enabled: Optional[bool] = None,
                 depth: Optional[str] = None) -> "DeepThoughtConfig":
        chosen_depth = normalize_depth(
            depth if depth is not None
            else _env_str("LLM_DEEPTHOUGHT_DEPTH", DEFAULT_DEPTH))
        # Slow System 2 is the default for every chat surface (including the
        # Talos general agent).  A request passes ``enabled=False`` (or
        # ``deep_thought: false``) to opt out; ``LLM_DEEPTHOUGHT_ENABLED=0``
        # in the environment or project .env turns it off deployment-wide.
        chosen_enabled = (_configured_deepthought_enabled()
                          if enabled is None else bool(enabled))
        budget = _env_int("LLM_MAX_TOKENS", DEPTH_BUDGETS[chosen_depth])
        reserve = 450
        return cls(
            enabled=chosen_enabled,
            depth=chosen_depth,
            max_tokens=budget,
            thinking_budget=max(0, budget - reserve),
            reserve_tokens=reserve,
            tier=chosen_depth,
            reasoning_effort=_configured_reasoning_effort(),
            self_critique=_env_bool("LLM_SELF_CRITIQUE", True),
        )

    @property
    def active(self) -> bool:
        return bool(self.enabled)

    def request_kwargs(self) -> Dict[str, Any]:
        """Fields one chat-completions call needs for this policy.

        A disabled policy still sends ``enable_thinking=False`` explicitly:
        the deployment profile may have thinking on, and a trivial tier must
        not inherit it.
        """
        options: Dict[str, Any] = {
            "max_tokens": int(self.max_tokens),
            "extra_body": {
                "chat_template_kwargs": {
                    "enable_thinking": bool(self.enabled),
                },
            },
        }
        if self.enabled and self.reasoning_effort:
            options["reasoning_effort"] = self.reasoning_effort
        return options

    @property
    def visible_budget(self) -> int:
        """Tokens left for the spoken answer after the thinking ceiling."""
        return max(0, int(self.max_tokens) - int(self.thinking_budget))

    def telemetry(self, reasoning_text: str,
                  *, reasoning_tokens: Optional[int] = None) -> Dict[str, Any]:
        """The ``deep_thought`` envelope attached to a turn or log row."""
        tokens = (reasoning_tokens if reasoning_tokens is not None
                  else estimate_reasoning_tokens(reasoning_text))
        return {
            "enabled": bool(self.enabled),
            "mode": self.cognitive_mode,
            "reasoning_text": reasoning_text or "",
            "reasoning_tokens": int(tokens),
            "self_critique_applied": bool(
                self.enabled and self.self_critique),
            "depth": self.depth,
            "tier": self.tier,
            "thinking_tier": self.tier,
            "thinking_budget": int(self.thinking_budget),
            "thinking_budget_cap": int(self.thinking_budget),
            "actual_reasoning_tokens": int(tokens),
            "reserve_tokens": int(self.reserve_tokens),
            "max_tokens": int(self.max_tokens),
        }


#: English protocol appended to a System-2 system prompt.
DEEPTHOUGHT_PROTOCOL_EN = """DEEPTHOUGHT PROTOCOL — INTERNAL, SLOW SYSTEM 2 (mandatory)
Your thinking budget is a STRICT CEILING, never a target to fill.
Effort scaling: simple prompts (greetings, follow-ups such as "continue", single-fact questions) get 0–60 thinking tokens — identify the one core point and close </think> immediately. Standard policy/debate prompts may use at most the active ceiling B_think — stop the moment a valid three-point outline exists.

Work in quarters of the active ceiling B_think:
Q1 (0–25%) — RAG & INTENT: extract 2–3 key facts as bullet points only; no full sentences.
Q2 (25–50%) — THREE-MOVE OUTLINE: Thesis -> RAG mechanism -> Contrast. Never write draft paragraphs inside <think>.
Q3 (50–75%) — FACT & PERSONA CHECK: verify institutional accuracy (for example distinguish MERA25's "Odysseus" from ND's "Heracles"), ideological fidelity with no party confusion, strict topic adherence, no raw [grpar-...]/[epar-...] ids, no foreign-script bleed, no chair salutation, and the turn's word/sentence cadence bounds.
Q4 (>75%) — HARD STOP: close </think> immediately and write the final utterance in the required output language.
EARLY EXIT: if the check finishes at 15% of the budget, stop immediately; never pad reasoning to use the remaining tokens.

Three-stage self-audit, inside those quarters:
1. INITIAL DRAFT — internally outline the answer from the persona anchor, the six-axis style vector and retrieved records. No full prose.
2. INSTRUCTION RE-AUDIT — check the outline against fidelity, topic adherence, analogical RAG use, ids/script/salutation and length bounds.
3. REVISED FINAL RESPONSE — output ONLY the corrected utterance outside <think>...</think>.
NEVER count words per sentence inside <think> (forbidden: "Sentence 1: ... (13 words)"). Never mention this protocol, the audit, or your reasoning. The final utterance is the only text that will be spoken or scored."""

#: Greek protocol for Greek-native turns.
DEEPTHOUGHT_PROTOCOL_EL = """ΠΡΩΤΟΚΟΛΛΟ DEEPTHOUGHT — ΕΣΩΤΕΡΙΚΗ, ΑΡΓΗ ΣΚΕΨΗ ΣΥΣΤΗΜΑΤΟΣ 2 (υποχρεωτικό)
Ο προϋπολογισμός σκέψης είναι ΑΥΣΤΗΡΟ ΟΡΙΟ (μέγιστο), ποτέ στόχος προς συμπλήρωση.
Κλιμάκωση προσπάθειας: απλά prompts (χαιρετισμοί, συνέχειες όπως «συνέχισε», ερωτήσεις ενός γεγονότος) παίρνουν 0–60 tokens σκέψης — εντόπισε το ένα κεντρικό σημείο και κλείσε αμέσως το </think>. Τυπικά prompts πολιτικής/αντιπαράθεσης μπορούν να χρησιμοποιήσουν το πολύ το ενεργό όριο B_think — σταμάτα μόλις υπάρχει έγκυρο σχέδιο τριών σημείων.

Δούλεψε σε τέταρτα του ενεργού ορίου B_think:
Q1 (0–25%) — RAG & ΠΡΟΘΕΣΗ: εξήγαγε 2–3 βασικά γεγονότα μόνο ως κουκκίδες· όχι πλήρεις προτάσεις.
Q2 (25–50%) — ΣΧΕΔΙΟ ΤΡΙΩΝ ΚΙΝΗΣΕΩΝ: Θέση -> Μηχανισμός RAG -> Αντίθεση. Ποτέ μην γράφεις ολόκληρες παραγράφους προσχεδίου μέσα στο <think>.
Q3 (50–75%) — ΕΛΕΓΧΟΣ ΓΕΓΟΝΤΩΝ & ΠΡΟΣΩΠΙΚΟΤΗΤΑΣ: επαλήθευσε θεσμική ακρίβεια (π.χ. διάκριση «Οδυσσέα» ΜέΡΑ25 από «Ηρακλή» ΝΔ), ιδεολογική πιστότητα χωρίς σύγχυση κομμάτων, αυστηρή προσήλωση στο θέμα, κανέναν κωδικό [grpar-...]/[epar-...], καμία διαρροή ξένου αλφαβήτου, καμία προσφώνηση προεδρείου και τα όρια λέξεων/προτάσεων.
Q4 (>75%) — ΑΥΣΤΗΡΟ STOP: κλείσε αμέσως το </think> και γράψε την τελική ελληνική τοποθέτηση.
ΠΡΟΩΡΗ ΕΞΟΔΟΣ: αν ο έλεγχος τελειώσει στο 15% του προϋπολογισμού, σταμάτα αμέσως· μην γεμίζεις τη σκέψη για να καταναλώσεις τα υπόλοιπα tokens.

Τρία στάδια αυτοελέγχου, μέσα σε αυτά τα τέταρτα:
1. ΑΡΧΙΚΟ ΣΧΕΔΙΟ — σκιαγράφησε εσωτερικά την απάντηση από την άγκυρα προσωπικότητας, το εξαδιάστατο ύφος και τα ανακτημένα τεκμήρια. Χωρίς πλήρη πρόζα.
2. ΕΠΑΝΕΛΕΓΧΟΣ ΟΔΗΓΙΩΝ — έλεγξε το σχέδιο ως προς πιστότητα, προσήλωση στο θέμα, αναλογική χρήση RAG, κωδικούς/αλφάβητο/προσφώνηση και όρια μήκους.
3. ΑΝΑΘΕΩΡΗΜΕΝΗ ΤΕΛΙΚΗ ΑΠΑΝΤΗΣΗ — δώσε ΜΟΝΟ τη διορθωμένη τοποθέτηση έξω από το <think>...</think>.
ΠΟΤΕ μην μετράς λέξεις ανά πρόταση μέσα στο <think> (απαγορευμένο: «Πρόταση 1: ... (13 λέξεις)»). Μην αναφέρεις ποτέ αυτό το πρωτόκολλο, τον έλεγχο ή τη σκέψη σου. Η τελική τοποθέτηση είναι το μόνο κείμενο που θα ειπωθεί ή θα αξιολογηθεί."""

#: English protocol for the general workspace agent (tool loop).  Same
#: strict-ceiling / audit discipline as the persona protocol, aimed at tool
#: evidence and actions instead of a spoken parliamentary turn.
AGENT_DEEPTHOUGHT_PROTOCOL_EN = """DEEPTHOUGHT PROTOCOL — INTERNAL, SLOW SYSTEM 2 (mandatory)
Your thinking budget is a STRICT CEILING, never a target to fill.
Effort scaling: greetings, acknowledgements and flow-control turns ("continue", "thanks") get 0–60 thinking tokens — identify the one point and close </think> immediately. Substantive workspace requests may use at most the active ceiling B_think — stop the moment a valid plan exists.

Work in quarters of the active ceiling B_think:
Q1 (0–25%) — INTENT & EVIDENCE: restate the goal in one line and list only the ids, paths, counts and tool results already supplied.
Q2 (25–50%) — ACTION PLAN: choose the smallest reliable sequence of tool calls; never invent a path, id, count or result.
Q3 (50–75%) — VERIFY & AUDIT: check each planned claim against tool evidence, respect the grounding rules, and note honestly what was not verified.
Q4 (>75%) — HARD STOP: close </think> immediately and emit the final reply or the next tool call outside the trace.
EARLY EXIT: if the plan and check are ready at 15% of the budget, stop immediately; never pad reasoning.

Keep drafts as short bullets, not prose. Never mention this protocol, the audit, or your private reasoning. Only text outside <think>...</think> reaches the user or executes a tool call."""

#: Greek protocol for the general workspace agent.
AGENT_DEEPTHOUGHT_PROTOCOL_EL = """ΠΡΩΤΟΚΟΛΛΟ DEEPTHOUGHT — ΕΣΩΤΕΡΙΚΗ, ΑΡΓΗ ΣΚΕΨΗ ΣΥΣΤΗΜΑΤΟΣ 2 (υποχρεωτικό)
Ο προϋπολογισμός σκέψης είναι ΑΥΣΤΗΡΟ ΟΡΙΟ (μέγιστο), ποτέ στόχος προς συμπλήρωση.
Κλιμάκωση προσπάθειας: χαιρετισμοί, επιβεβαιώσεις και εντολές ροής («συνέχισε», «ευχαριστώ») παίρνουν 0–60 tokens σκέψης — εντόπισε το ένα σημείο και κλείσε αμέσως το </think>. Ουσιαστικά αιτήματα εργασίας μπορούν να χρησιμοποιήσουν το πολύ το ενεργό όριο B_think — σταμάτα μόλις υπάρχει έγκυρο σχέδιο.

Δούλεψε σε τέταρτα του ενεργού ορίου B_think:
Q1 (0–25%) — ΠΡΟΘΕΣΗ & ΤΕΚΜΗΡΙΑ: διατύπωσε τον στόχο σε μία γραμμή και κατέγραψε μόνο ids, διαδρομές, αριθμούς και αποτελέσματα εργαλείων που έχουν ήδη δοθεί.
Q2 (25–50%) — ΣΧΕΔΙΟ ΕΝΕΡΓΕΙΩΝ: διάλεξε τη μικρότερη αξιόπιστη ακολουθία κλήσεων εργαλείων· μην επινοείς διαδρομές, ids, αριθμούς ή αποτελέσματα.
Q3 (50–75%) — ΕΠΑΛΗΘΕΥΣΗ & ΕΛΕΓΧΟΣ: έλεγξε κάθε ισχυρισμό απέναντι στα αποτελέσματα εργαλείων, τήρησε τους κανόνες τεκμηρίωσης και δήλωσε ειλικρινά τι δεν επαληθεύτηκε.
Q4 (>75%) — ΑΥΣΤΗΡΟ STOP: κλείσε αμέσως το </think> και δώσε την τελική απάντηση ή την επόμενη κλήση εργαλείου έξω από τη σκέψη.
ΠΡΟΩΡΗ ΕΞΟΔΟΣ: αν το σχέδιο και ο έλεγχος είναι έτοιμα στο 15% του προϋπολογισμού, σταμάτα αμέσως· μην γεμίζεις τη σκέψη.

Κράτα τα προσχέδια ως σύντομες κουκκίδες, όχι πρόζα. Μην αναφέρεις ποτέ αυτό το πρωτόκολλο, τον έλεγχο ή τη σκέψη σου. Μόνο το κείμενο έξω από το <think>...</think> φτάνει στον χρήστη ή εκτελεί εργαλείο."""


def deepthought_protocol(language: str = "en",
                         budget: Optional[int] = None,
                         *, surface: str = "persona") -> str:
    """The mandatory three-stage protocol, with the active ceiling.

    ``surface="agent"`` selects the workspace-agent protocol (tool evidence
    and action planning) instead of the persona-deliberation protocol.
    """
    greek = str(language).lower() == "el"
    agent = str(surface or "persona").strip().lower() == "agent"
    if agent:
        body = (AGENT_DEEPTHOUGHT_PROTOCOL_EL if greek
                else AGENT_DEEPTHOUGHT_PROTOCOL_EN)
    else:
        body = DEEPTHOUGHT_PROTOCOL_EL if greek else DEEPTHOUGHT_PROTOCOL_EN
    if budget is None:
        return body
    if greek:
        if agent:
            header = (
                f"ΕΝΕΡΓΟ ΟΡΙΟ ΣΚΕΨΗΣ: B_think = {int(budget)} tokens. "
                "Ο προϋπολογισμός σου είναι ΑΥΣΤΗΡΟ ΟΡΙΟ, ΟΧΙ στόχος. "
                "Κλείσε το </think> μόλις είναι έτοιμο το σχέδιο ενεργειών — "
                "ακόμη κι αν χρησιμοποίησες μόνο 50 tokens.")
        else:
            header = (
                f"ΕΝΕΡΓΟ ΟΡΙΟ ΣΚΕΨΗΣ: B_think = {int(budget)} tokens. "
                "Ο προϋπολογισμός σου είναι ΑΥΣΤΗΡΟ ΟΡΙΟ, ΟΧΙ στόχος. "
                "Κλείσε το </think> μόλις είναι έτοιμο το σχέδιο 3 σημείων — "
                "ακόμη κι αν χρησιμοποίησες μόνο 50 tokens.")
    else:
        if agent:
            header = (
                f"ACTIVE THINKING CEILING: B_think = {int(budget)} tokens. "
                "Your thinking budget is a hard ceiling, NOT a target. "
                "Exit </think> as soon as your action plan is ready — even "
                "if you only used 50 tokens.")
        else:
            header = (
                f"ACTIVE THINKING CEILING: B_think = {int(budget)} tokens. "
                "Your thinking budget is a hard ceiling, NOT a target. "
                "Exit </think> as soon as your 3-bullet plan is ready — even "
                "if you only used 50 tokens.")
    return f"{header}\n\n{body}"


def apply_protocol(prompt: str, *, language: str = "en",
                   config: Optional[DeepThoughtConfig] = None,
                   surface: str = "persona") -> str:
    """Append the protocol when the policy is active."""
    policy = config or DeepThoughtConfig()
    if not (policy.enabled and policy.self_critique):
        return prompt
    body = str(prompt or "").rstrip()
    return f"{body}\n\n" + deepthought_protocol(
        language, policy.thinking_budget, surface=surface)


DIRECT_ANSWER_EN = (
    "[THINKING CEILING REACHED — output the final spoken English response "
    "now, with no <think> block.]")
DIRECT_ANSWER_EL = (
    "[ΤΟ ΟΡΙΟ ΣΚΕΨΗΣ ΕΞΑΝΤΛΗΘΗΚΕ — δώσε τώρα την τελική ελληνική "
    "τοποθέτηση, χωρίς <think>.]")


def force_direct_answer(messages: Sequence[Mapping[str, Any]],
                        language: str = "en") -> list[Dict[str, Any]]:
    """Copy *messages* and append the watchdog instruction to the system turn."""
    copied = [dict(message) for message in messages]
    instruction = (DIRECT_ANSWER_EL if str(language).lower() == "el"
                   else DIRECT_ANSWER_EN)
    for message in copied:
        if message.get("role") == "system":
            message["content"] = (
                str(message.get("content") or "").rstrip()
                + "\n\n" + instruction)
            return copied
    copied.insert(0, {"role": "system", "content": instruction})
    return copied


def direct_answer_kwargs(kwargs: Mapping[str, Any], *,
                         reserve_tokens: int = 450) -> Dict[str, Any]:
    """A no-thinking request with room reserved for the visible answer."""
    direct = without_deepthought_fields(dict(kwargs))
    direct.pop("tools", None)
    direct["max_tokens"] = max(450, int(reserve_tokens))
    direct["extra_body"] = {
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return direct


_THINK_OPEN = re.compile(r"<think(?:ing)?>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think(?:ing)?>", re.IGNORECASE)


def strip_reasoning(text: str) -> Tuple[str, str]:
    """Split ``text`` into ``(visible, reasoning)``.

    The visible half has every complete or unterminated ``<think>`` block
    removed; an unterminated block is treated as reasoning to the end, so a
    truncated trace can never leak into the spoken answer.  Text outside tags
    is returned unchanged apart from the tag removal.
    """
    raw = str(text or "")
    if not raw:
        return "", ""
    visible: list[str] = []
    reasoning: list[str] = []
    cursor = 0
    while cursor < len(raw):
        opening = _THINK_OPEN.search(raw, cursor)
        if opening is None:
            visible.append(raw[cursor:])
            break
        visible.append(raw[cursor:opening.start()])
        closing = _THINK_CLOSE.search(raw, opening.end())
        if closing is None:
            reasoning.append(raw[opening.end():])
            cursor = len(raw)
            break
        reasoning.append(raw[opening.end():closing.start()])
        cursor = closing.end()
    return "".join(visible), "".join(reasoning)


def _partial_tag_tail(text: str, tag: str) -> str:
    """The longest suffix of *text* that is a prefix of *tag*."""
    limit = min(len(tag) - 1, len(text))
    for size in range(limit, 0, -1):
        if text[-size:].lower() == tag[:size].lower():
            return text[-size:]
    return ""


class ThinkTagFilter:
    """Streaming filter that keeps ``<think>`` text out of visible deltas.

    Feed every content delta; the return value is the part safe to render.
    A tag split across chunks is buffered until it can be classified, and
    :meth:`flush` returns whatever remains when the stream ends.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False
        self._reasoning: list[str] = []
        self._visible = ""

    def feed(self, text: str) -> str:
        self._buffer += str(text or "")
        emitted: list[str] = []
        while self._buffer:
            if self._inside:
                match = _THINK_CLOSE.search(self._buffer)
                if match is None:
                    tail = _partial_tag_tail(self._buffer, "</think>")
                    keep = tail or _partial_tag_tail(self._buffer, "</thinking>")
                    self._reasoning.append(
                        self._buffer[:-len(keep)] if keep else self._buffer)
                    self._buffer = keep
                    break
                self._reasoning.append(self._buffer[:match.start()])
                self._buffer = self._buffer[match.end():]
                self._inside = False
            else:
                match = _THINK_OPEN.search(self._buffer)
                if match is None:
                    tail = _partial_tag_tail(self._buffer, "<think>")
                    keep = tail or _partial_tag_tail(self._buffer, "<thinking>")
                    chunk = self._buffer[:-len(keep)] if keep else self._buffer
                    emitted.append(chunk)
                    self._buffer = keep
                    break
                emitted.append(self._buffer[:match.start()])
                self._buffer = self._buffer[match.end():]
                self._inside = True
        visible = "".join(emitted)
        self._visible += visible
        return visible

    def flush(self) -> str:
        """Finish the stream; leftover reasoning stays out of the answer."""
        tail = self._buffer
        self._buffer = ""
        if self._inside:
            self._reasoning.append(tail)
            return ""
        self._visible += tail
        return tail

    @property
    def reasoning(self) -> str:
        return "".join(self._reasoning)

    @property
    def visible(self) -> str:
        return self._visible


def combine_reasoning(field_reasoning: str, inline_reasoning: str) -> str:
    """Join the provider's separate trace and any inline tag trace."""
    parts = [part.strip() for part in (field_reasoning, inline_reasoning)
             if part and part.strip()]
    return "\n\n".join(dict.fromkeys(parts))


def extract_message_reasoning(message: Any,
                              content: Optional[str] = None,
                              ) -> Tuple[str, str]:
    """Return ``(visible_content, reasoning)`` for a non-streamed message."""
    raw = content if content is not None else getattr(message, "content", "")
    visible, inline = strip_reasoning(str(raw or ""))
    field_reasoning = (getattr(message, "reasoning_content", None)
                       or getattr(message, "reasoning", None) or "")
    return visible, combine_reasoning(str(field_reasoning), inline)


def estimate_reasoning_tokens(text: str) -> int:
    """Cheap token estimate for telemetry (about four characters a token)."""
    raw = str(text or "")
    if not raw.strip():
        return 0
    return max(1, (len(raw) + 3) // 4)


#: Substrings that mean a provider rejected a DeepThought request field.
_UNSUPPORTED_FIELD_HINTS = (
    "extra_body", "chat_template_kwargs", "enable_thinking",
    "reasoning_effort", "repetition_penalty", "unexpected keyword",
    "unrecognized field", "unknown field", "extra fields not permitted",
)


def is_unsupported_parameter_error(exc: BaseException) -> bool:
    """True when *exc* looks like a rejected optional request field.

    Only the DeepThought-specific fields and generic unknown-field wording
    qualify.  Authentication, connection and model errors are returned
    unchanged to the caller instead of being hidden by a retry.
    """
    message = str(exc).lower()
    if not message:
        return False
    if not any(hint in message for hint in _UNSUPPORTED_FIELD_HINTS):
        return False
    # A 401/403/404 is never a field problem even if the text is generic.
    status = getattr(exc, "status_code", None)
    if status in (401, 403, 404):
        return False
    return True


def without_deepthought_fields(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of request kwargs with the optional reasoning fields removed."""
    reduced = dict(kwargs)
    reduced.pop("reasoning_effort", None)
    extra = reduced.get("extra_body")
    if isinstance(extra, dict):
        extra = dict(extra)
        extra.pop("chat_template_kwargs", None)
        if extra:
            reduced["extra_body"] = extra
        else:
            reduced.pop("extra_body", None)
    return reduced


def create_completion(client: Any, kwargs: Dict[str, Any]) -> Any:
    """``chat.completions.create`` with one graceful field fallback.

    A provider that does not understand ``enable_thinking`` or
    ``reasoning_effort`` gets one retry without those fields.  Any other
    error propagates untouched, so a real outage is not retried.
    """
    try:
        return client.chat.completions.create(**kwargs)
    except Exception as exc:  # noqa: BLE001 — re-raised unless it is a field
        if not is_unsupported_parameter_error(exc):
            raise
        return client.chat.completions.create(
            **without_deepthought_fields(kwargs))


def deepthought_event(config: DeepThoughtConfig, reasoning: str,
                      *, reasoning_tokens: Optional[int] = None,
                      ) -> Dict[str, Any]:
    """The public ``deep_thought`` object for envelopes and logs."""
    return config.telemetry(reasoning, reasoning_tokens=reasoning_tokens)


__all__ = [
    "AGENT_DEEPTHOUGHT_PROTOCOL_EL",
    "AGENT_DEEPTHOUGHT_PROTOCOL_EN",
    "DEEPTHOUGHT_PROTOCOL_EL",
    "DEEPTHOUGHT_PROTOCOL_EN",
    "DEPTH_BUDGETS",
    "DeepThoughtConfig",
    "ThinkTagFilter",
    "apply_protocol",
    "combine_reasoning",
    "create_completion",
    "deepthought_event",
    "deepthought_protocol",
    "direct_answer_kwargs",
    "estimate_reasoning_tokens",
    "extract_message_reasoning",
    "force_direct_answer",
    "is_unsupported_parameter_error",
    "normalize_depth",
    "strip_reasoning",
    "without_deepthought_fields",
]
