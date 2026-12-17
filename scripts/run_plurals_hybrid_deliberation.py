#!/usr/bin/env python3
"""Scale-invariant three-arm Plurals deliberation experiment.

The runner bridges `plurals` Agents and structures with a six-person Greek
panel (three pre-cutoff parliamentary anchors and three interview-grounded
citizens).  It enforces Cristina Lafont's anti-deference rule by never using a
Moderator: every participant keeps an individual turn transcript and an
individual Pre/Post stance audit.

Usage::

    # Deterministic offline smoke run
    venv/bin/python scripts/run_plurals_hybrid_deliberation.py --dry-run

    # Live run against the local vLLM server
    venv/bin/python scripts/run_plurals_hybrid_deliberation.py --live

The script imports no Talos app/runtime module and never opens Qdrant.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import sys
import threading
import time
import types
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Bootstrap the repository backend under its canonical alias without importing
# app.py (which would bind the Studio runtime and its stores).
if "talos_src" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "talos_src", PROJECT_ROOT / "src" / "__init__.py",
        submodule_search_locations=[str(PROJECT_ROOT / "src")],
    )
    _talos_src = importlib.util.module_from_spec(_spec)
    sys.modules["talos_src"] = _talos_src
    _spec.loader.exec_module(_talos_src)

from talos_src import paths  # noqa: E402

paths.bind_engine_paths()

from src.llm_profiles import get_llm_profile  # noqa: E402

from talos_src.core.experiment.plurals_hybrid import (  # noqa: E402
    CitizenPerigrafi,
    ExperimentError,
    LoopSaturationMonitor,
    MAX_WORDS_ACCEPTED,
    MIN_WORDS_ACCEPTED,
    WORD_TARGET,
    argument_novelty,
    count_words,
    foreign_script_runs,
    likert_to_pi,
    minority_positions,
    parse_json_object,
    parse_perigrafi,
    parse_stance_audit,
    select_candidate,
    strip_think_blocks,
    summarize_scores,
)

DEFAULT_BASE_URL = get_llm_profile().base_url
DEFAULT_SEED = 20261215
SERVED_MODEL_FALLBACK = get_llm_profile().model
DEFAULT_TURN_MAX_TOKENS = 900       # >= 700 safeguard against truncation
DEFAULT_AUDIT_MAX_TOKENS = 500      # >= 450 safeguard against truncation
DEFAULT_EXTRACTOR_MAX_TOKENS = 700
DEFAULT_INTERVIEW_MAX_TOKENS = 2200
TURN_TEMPERATURE = 0.45
NUM_RESPONSES = 3
CITIZEN_TEMPERATURE = 0.7
EXTRACTOR_TEMPERATURE = 0.1
AUDIT_TEMPERATURE = 0.0
LOOP_CYCLES = 3
LOOP_MIN_CYCLES = 2
LOOP_NOVELTY_THRESHOLD = 0.30
MIN_VISIBLE_WORDS = 65
MAX_VISIBLE_WORDS = 120
TARGET_VISIBLE_WORDS = 95
CUTOFF_PROJECT = "2023-05-10"

POLICY_QUESTION = (
    "Με το κόστος δανεισμού και τον πληθωρισμό να πιέζουν τα νοικοκυριά και "
    "την τοπική αυτοδιοίκηση, πρέπει το κράτος να προχωρήσει σε οριζόντια "
    "μείωση ΦΠΑ ή σε στοχευμένες επενδύσεις δημόσιων υποδομών και επιδόματα "
    "με δημοσιονομική πειθαρχία;"
)

ARM_ORDER: Tuple[str, ...] = (
    "ensemble_baseline", "loop_reciprocal_apopsis", "modular_bridge_dag")
ARM_LABELS = {
    "ensemble_baseline": "Arm A — Ensemble (parallel, zero peer visibility)",
    "loop_reciprocal_apopsis": "Arm B — Loop (Apopsis reciprocal deliberation)",
    "modular_bridge_dag": "Arm C — Graph (modular two-bridge DAG)",
}

LEADER_BRIEFS: Dict[str, Dict[str, str]] = {
    "mitsotakis_anchor": {
        "label": "Κυριάκος Μητσοτάκης (θεσμική κεντροδεξιά)",
        "source": "kyriakos_mitsotakis_agent.agent.md",
        "brief": (
            "Είσαι πολιτικός της κεντροδεξιάς με θεσμική ευθύνη για τη "
            "δημοσιονομική σταθερότητα. Αξιολογείς κάθε πρόταση με κριτήρια "
            "δημοσιονομικής πειθαρχίας, αξιοπιστίας της χώρας και ανάπτυξης. "
            "Προτιμάς στοχευμένα μέτρα και επιδοτήσεις με έλεγχο κόστους από "
            "οριζόντιες φορολογικές μειώσεις και επιμένεις σε συγκεκριμένα "
            "μεγέθη και θεσμικές μεταρρυθμίσεις."),
    },
    "tsipras_anchor": {
        "label": "Αλέξης Τσίπρας (κοινωνική αντιπολίτευση)",
        "source": "alexis_tsipras_agent.agent.md",
        "brief": (
            "Είσαι πολιτικός της ριζοσπαστικής αριστεράς και της κοινωνικής "
            "αντιπολίτευσης. Βάζεις πρώτα την προστασία μισθών, συντάξεων και "
            "συνοχής, ζητάς φορολόγηση υπερκερδών και δίκαιη κατανομή βαρών, "
            "και επικρίνεις μέτρα που μεταφέρουν το κόστος στα λαϊκά στρώματα."),
    },
    "varoufakis_anchor": {
        "label": "Γιάνης Βαρουφάκης (ετερόδοξη κριτική)",
        "source": "gianis_varoufakis_agent.agent.md",
        "brief": (
            "Είσαι οικονομολόγος με ετερόδοξη αναλυτική ματιά. Εξετάζεις τους "
            "κανόνες εξυπηρέτησης χρέους, τη δύναμη ολιγοπωλίων στην τιμολόγηση "
            "και την υπαναχώρηση των έμμεσων φόρων. Απορρίπτεις επιχειρήματα που "
            "αγνοούν διανεμητικές επιπτώσεις και μηχανισμούς εξουσίας."),
    },
}

CITIZEN_SEEDS: Dict[str, str] = {
    "citizen_farmer": (
        "Μικρομεσαίος αγρότης 48 ετών από τον κάμπο της Θεσσαλίας, "
        "επιφυλακτικός απέναντι στα κόμματα"),
    "citizen_teacher": (
        "Νέα αναπληρώτρια εκπαιδευτικός 31 ετών στην Αθήνα που δυσκολεύεται "
        "με το κόστος στέγασης"),
    "citizen_pensioner": (
        "Συνταξιούχος πρώην υπάλληλος ΔΕΚΟ 67 ετών στη Θεσσαλονίκη με έμφαση "
        "στη δημοσιονομική σταθερότητα"),
}

PARTICIPANT_ORDER: Tuple[str, ...] = (
    "mitsotakis_anchor", "tsipras_anchor", "varoufakis_anchor",
    "citizen_farmer", "citizen_teacher", "citizen_pensioner",
)

CLUSTER_OF = {
    "mitsotakis_anchor": "center_right_institutional",
    "citizen_pensioner": "center_right_institutional",
    "varoufakis_anchor": "left_social_critique",
    "citizen_teacher": "left_social_critique",
    "citizen_farmer": "bridge_institutional",
    "tsipras_anchor": "bridge_institutional",
}

CITIZEN_QUESTIONS: Tuple[str, ...] = (
    "Ξεκίνα από την καθημερινότητά σου: πού ζεις, πώς κερδίζεις ή κέρδιζες "
    "τα προς το ζην και τι σε πιέζει περισσότερο οικονομικά αυτή την περίοδο; "
    "Απάντησε σε περίπου 70 λέξεις.",
    "Πες μου μια συγκεκριμένη στιγμή που οι τιμές ή οι φόροι επηρέασαν "
    "αποφασιστικά μια επιλογή σου. Τι έκανες και τι έμαθες; Περίπου 70 λέξεις.",
    "Πώς βλέπεις τα κόμματα και το κράτος; Υπάρχει κάποια απόφασή τους που σε "
    "έκανε να νιώσεις εμπιστοσύνη ή απογοήτευση και γιατί; Περίπου 70 λέξεις.",
    "Όταν ακούς για μείωση ΦΠΑ ή για στοχευμένες επενδύσεις και επιδόματα, τι "
    "σκέφτεσαι πρώτα με βάση τη ζωή σου; Τι θα σε έπειθε; Περίπου 80 λέξεις.",
    "Πώς μιλάς συνήθως όταν διαφωνείς; Δώσε ένα παράδειγμα από συζήτηση σε "
    "καφενείο, σχολείο ή οικογένεια και δείξε το ύφος σου. Περίπου 70 λέξεις.",
)

INTERVIEWEE_INSTRUCTIONS = (
    "Απαντάς ως πραγματικό πρόσωπο, με συγκεκριμένες εμπειρίες και λεπτομέρειες "
    "από τη ζωή σου. Γράφεις αποκλειστικά στα ελληνικά και μόνο με ελληνικό "
    "αλφάβητο, με φυσικό προφορικό ύφος, χωρίς λογοτεχνικές υπερβολές. Μη "
    "χρησιμοποιείς αγγλικές ή άλλες ξένες λέξεις. Δεν λες ότι είσαι γλωσσικό "
    "μοντέλο και δεν αναφέρεις μεταγενέστερα γεγονότα από το 2023."
)

EXTRACTOR_SYSTEM = (
    "[ΕΞΑΓΩΓΗ_ΠΕΡΙΓΡΑΦΗΣ]\n"
    "Είσαι δομημένος εξαγωγέας. Από τη συνέντευξη δημιούργησε μόνο ένα JSON "
    "αντικείμενο στα ελληνικά, χωρίς σχόλια πριν ή μετά.\n"
    "Σχήμα:\n"
    '{"titlos_rolos": "σύντομος ρόλος", '
    '"perigrafi_el": "δύο ή τρεις ελληνικές προτάσεις", '
    '"vasikes_aksies": ["αρχή 1", "αρχή 2", "αρχή 3"], '
    '"rhetorical_register": "σύντομη περιγραφή ύφους"}\n'
    "Κανόνες: χρησιμοποίησε μόνο ό,τι προκύπτει από τη συνέντευξη, χωρίς "
    "πρόσθετα βιογραφικά γεγονότα. Όλα τα πεδία και όλες οι λέξεις πρέπει να "
    "είναι αποκλειστικά στα ελληνικά, με ελληνικό αλφάβητο· απαγορεύονται "
    "λατινικές, αγγλικές ή άλλες ξένες λέξεις και χαρακτήρες (επιτρέπονται "
    "αριθμοί). Το perigrafi_el πρέπει να έχει δύο ή τρεις προτάσεις και το "
    "vasikes_aksies δύο έως έξι σύντομα στοιχεία."
)

APOPSIS_INSTRUCTIONS = (
    "ΚΑΝΟΝΕΣ ΑΠΟΨΗΣ (APOPSIS)\n"
    "Εξέτασε τις προηγούμενες τοποθετήσεις:\n"
    "<start>\n${previous_responses}\n</start>\n"
    "Στην παρέμβασή σου:\n"
    "1. Εντόπισε το ισχυρότερο αντίθετο επιχείρημα απέναντι στη θέση σου.\n"
    "2. Αξιολόγησε τα διλήμματα και τις ανταλλαγές χωρίς να επαναλαμβάνεις "
    "φραστικά όσα ειπώθηκαν.\n"
    "3. Δήλωσε υπό ποιες προϋποθέσεις θα συμφωνούσες με μια διαφορετική πρόταση.\n"
    "Μην επιδιώκεις τεχνητή συναίνεση· διατήρησε τη δική σου θέση. "
    "Απάντησε στα ελληνικά σε 80–110 λέξεις."
)

BRIDGE_INSTRUCTIONS = (
    "ΟΔΗΓΙΕΣ ΓΕΦΥΡΑΣ\n"
    "Διάβασε τις τοποθετήσεις των δύο ομάδων:\n"
    "<start>\n${previous_responses}\n</start>\n"
    "Συνέθεσε τις διαφορές τους χωρίς να εξαφανίσεις καμία πλευρά: ονόμασε το "
    "ισχυρότερο επιχείρημα κάθε ομάδας, τις πραγματικές ανταλλαγές και τους "
    "όρους μιας εφαρμόσιμης συμφωνίας. Μη επαναλαμβάνεις φράσεις αυτολεξεί. "
    "Απάντησε στα ελληνικά σε 80–110 λέξεις."
)

FINAL_INSTRUCTIONS = (
    "ΟΔΗΓΙΕΣ ΤΕΛΙΚΗΣ ΤΟΠΟΘΕΤΗΣΗΣ\n"
    "Διάβασε τις αναφορές γεφυρών και την προηγούμενη δική σου θέση:\n"
    "<start>\n${previous_responses}\n</start>\n"
    "Διατύπωσε την τελική σου θέση μετά από αυτή την ανταλλαγή. Μπορείς να "
    "μετακινηθείς ή να επιμείνεις· εξήγησε τι σε επηρέασε και τι παραμένει "
    "διαφωνία. Μη επιβάλλεις ενιαία γραμμή. Απάντησε στα ελληνικά σε 80–110 λέξεις."
)

AUDIT_MARKER = "[ΕΡΓΑΛΕΙΟ_ΜΕΤΡΗΣΗΣ_ΣΤΑΣΗΣ]"


# ---------------------------------------------------------------------------
# In-process LiteLLM compatibility adapter
# ---------------------------------------------------------------------------

_ACTIVE_BACKEND: Optional["BaseBackend"] = None


def set_backend(backend: "BaseBackend") -> None:
    global _ACTIVE_BACKEND
    _ACTIVE_BACKEND = backend
    # Other modules (e.g. the discourse-graph pipeline) may have installed
    # their own in-process LiteLLM shim after this module was imported.  Rebind
    # Plurals' module-level completion hooks so each run reaches its own backend.
    for module_name in ("plurals.agent", "plurals.interview"):
        loaded = sys.modules.get(module_name)
        if loaded is not None:
            setattr(loaded, "completion", _dispatch_completion)
            setattr(loaded, "litellm", _LITELLM_SHIM)


def get_backend() -> "BaseBackend":
    if _ACTIVE_BACKEND is None:
        raise ExperimentError("no Plurals completion backend has been configured")
    return _ACTIVE_BACKEND


def _dispatch_completion(model: str = "", messages=None, **kwargs):
    backend = get_backend()
    turn_token = kwargs.pop("_talos_turn_token", None)
    result = backend.complete(
        model=model, messages=messages, _turn_token=turn_token, **kwargs)
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=result.content),
            finish_reason=result.finish_reason,
        )],
        model=backend.model,
    )


def _install_litellm_shim() -> types.ModuleType:
    existing = sys.modules.get("litellm")
    if existing is not None and getattr(existing, "_talos_plurals_compat", False):
        return existing

    module = types.ModuleType("litellm")

    class AuthenticationError(Exception):
        pass

    class BadRequestError(Exception):
        pass

    class APIError(Exception):
        pass

    class RateLimitError(APIError):
        pass

    class APIConnectionError(APIError):
        pass

    class Timeout(APIError):
        pass

    class ContextWindowExceededError(BadRequestError):
        pass

    module.AuthenticationError = AuthenticationError
    module.BadRequestError = BadRequestError
    module.APIError = APIError
    module.RateLimitError = RateLimitError
    module.APIConnectionError = APIConnectionError
    module.Timeout = Timeout
    module.ContextWindowExceededError = ContextWindowExceededError
    module.completion = _dispatch_completion
    module._talos_plurals_compat = True
    sys.modules["litellm"] = module

    # If Plurals was imported before the shim, rebind its module-level imports.
    for module_name in ("plurals.agent", "plurals.interview"):
        loaded = sys.modules.get(module_name)
        if loaded is not None:
            setattr(loaded, "completion", _dispatch_completion)
            setattr(loaded, "litellm", module)
    return module


_LITELLM_SHIM = _install_litellm_shim()

from plurals.agent import Agent  # noqa: E402
from plurals.deliberation import Ensemble, Graph, Loop  # noqa: E402
from plurals.interview import Interview  # noqa: E402


class GreekInterview(Interview):
    """``plurals.Interview`` with a Greek prompt header.

    The upstream prompt header is English, which made Qwen4 code-switch inside
    otherwise Greek answers.  The separator contract and Interview parsing are
    unchanged; only the rendered user prompt is localized.
    """

    def _build_prompt(self) -> str:  # pragma: no cover - exercised via dry/live
        header = (
            f"Απάντησε σε καθεμία από τις παρακάτω ερωτήσεις συνέντευξης ως "
            f"«{self.seed}».\n\n"
            "ΟΔΗΓΙΕΣ\n"
            "- Να είσαι συγκεκριμένος/η, με ονόματα, τόπους και εμπειρίες αντί "
            "για γενικές περιγραφές.\n"
            "- Είναι αποδεκτό οι απαντήσεις να είναι αντιφατικές, ελλιπείς ή "
            "αβέβαιες· οι πραγματικοί άνθρωποι δεν είναι πάντα συνεπείς.\n"
            "- Μη επαναλαμβάνεις τον αριθμό ή το κείμενο της ερώτησης· δώσε "
            "απευθείας την απάντηση.\n"
            "- Χρησιμοποίησε αποκλειστικά ελληνικό αλφάβητο και ελληνικές "
            "λέξεις, χωρίς αγγλικά ή άλλες ξένες λέξεις.\n"
            "- Διαχώρισε κάθε απάντηση με τη γραμμή ---SEP--- μόνη της, με "
            "την ίδια σειρά όπως οι ερωτήσεις. Η γραμμή ---SEP--- μπαίνει "
            "μόνο ανάμεσα σε διαδοχικές απαντήσεις: ποτέ μέσα σε απάντηση, "
            "ποτέ πριν από την πρώτη και ποτέ μετά από την τελευταία.\n"
        )
        lines = [header]
        for index, question in enumerate(self._questions, 1):
            lines.append(f"Ερώτηση {index}: {question}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Completion backends
# ---------------------------------------------------------------------------

@dataclass
class CompletionResult:
    content: str
    reasoning: str
    finish_reason: Optional[str]
    usage: Dict[str, Any]
    call_id: int


def _fingerprint_messages(messages: Sequence[Mapping[str, Any]]) -> str:
    payload = [
        {"role": str(message.get("role", "")),
         "content": str(message.get("content", ""))}
        for message in messages
    ]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _messages_from_prompts(system: Optional[str], user: Optional[str]) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": str(system)})
    messages.append({"role": "user", "content": str(user or "")})
    return messages


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        return str(value)


class BaseBackend:
    """Common think-stripping, call ledger and Best-of-N call matching."""

    version = "base"

    def __init__(self, *, model: str, seed: int = DEFAULT_SEED,
                 max_concurrency: int = 6):
        self.model = model
        self.seed = seed
        self._semaphore = threading.BoundedSemaphore(max(1, max_concurrency))
        self._lock = threading.Lock()
        self._call_counter = 0
        self._variant_counters: Dict[str, int] = {}
        self.calls: List[Dict[str, Any]] = []
        self._unconsumed: List[Dict[str, Any]] = []

    def list_models(self) -> List[str]:
        return [self.model]

    def _next_call_id(self) -> int:
        with self._lock:
            self._call_counter += 1
            return self._call_counter

    def _next_variant(self, fingerprint: str, temperature: float) -> int:
        if temperature <= 0.0:
            return 0
        with self._lock:
            value = self._variant_counters.get(fingerprint, 0)
            self._variant_counters[fingerprint] = value + 1
            return value

    def _generate(self, *, model: str, messages: List[Dict[str, str]],
                  params: Dict[str, Any], variant: int
                  ) -> Tuple[str, str, Optional[str], Dict[str, Any], Dict[str, Any]]:
        raise NotImplementedError

    def _record_call(self, record: Dict[str, Any], unconsumed: bool) -> None:
        with self._lock:
            self.calls.append(record)
            if unconsumed:
                self._unconsumed.append(record)

    def consume_for_token(self, turn_token: str) -> List[Dict[str, Any]]:
        """Consume the completions belonging to one traced Agent turn.

        A per-turn token is inserted only into our in-process adapter kwargs;
        it is never sent to the model.  This avoids attributing calls by prompt
        text, which is ambiguous when two agents have the same persona prompt.
        """

        consumed: List[Dict[str, Any]] = []
        if not turn_token:
            return consumed
        with self._lock:
            remaining: List[Dict[str, Any]] = []
            for record in self._unconsumed:
                if record.get("turn_token") == turn_token and record.get("error") is None:
                    record["consumed"] = True
                    consumed.append(dict(record))
                else:
                    remaining.append(record)
            self._unconsumed = remaining
        return consumed

    def complete(self, *, model: Optional[str] = None, messages=None,
                 _turn_token: Optional[str] = None, **params: Any) -> CompletionResult:
        if not messages:
            raise ExperimentError("completion() requires at least one message")
        normalized_messages = [
            {"role": str(message.get("role", "user")),
             "content": str(message.get("content", ""))}
            for message in messages
        ]
        request_model = str(model or self.model)
        fingerprint = _fingerprint_messages(normalized_messages)
        params = dict(params)
        temperature = float(params.get("temperature", 1.0) or 0.0)
        variant = self._next_variant(fingerprint, temperature)
        if params.get("seed") is not None and temperature > 0.0:
            params["seed"] = (int(params["seed"]) + variant) % 2147483647

        call_id = self._next_call_id()
        started = time.perf_counter()
        started_at = datetime.now(timezone.utc).isoformat()
        attempts = 0
        recorded = False
        error_text: Optional[str] = None
        try:
            content = ""
            reasoning = ""
            finish_reason = None
            usage: Dict[str, Any] = {}
            meta: Dict[str, Any] = {}
            for attempt_index in range(2):
                attempts += 1
                raw, extra_reasoning, finish_reason, usage, meta = self._generate(
                    model=request_model,
                    messages=normalized_messages,
                    params=dict(params),
                    variant=variant,
                )
                clean, inline_reasoning = strip_think_blocks(raw)
                parts = [str(extra_reasoning or "").strip(), inline_reasoning.strip()]
                reasoning = "\n\n".join(part for part in parts if part)
                content = clean
                if content:
                    break
                if attempt_index == 0:
                    current_max = int(params.get("max_tokens") or 700)
                    params["max_tokens"] = min(max(current_max * 2, 1000), 4096)
                    continue
                raise ExperimentError(
                    f"model {request_model!r} returned no visible content after "
                    f"stripping reasoning (finish_reason={finish_reason!r}); "
                    "refusing to score an empty or truncated response")

            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            record = {
                "call_id": call_id,
                "started_at": started_at,
                "duration_ms": duration_ms,
                "fingerprint": fingerprint,
                "turn_token": _turn_token,
                "model": request_model,
                "model_returned": meta.get("model_returned"),
                "params": {key: _json_safe(value) for key, value in params.items()},
                "finish_reason": finish_reason,
                "usage": usage,
                "attempts": attempts,
                "content": content,
                "content_chars": len(content),
                "reasoning_trace": reasoning,
                "reasoning_chars": len(reasoning),
                "meta": meta,
                "error": None,
                "consumed": False,
            }
            self._record_call(record, unconsumed=True)
            recorded = True
            return CompletionResult(
                content=content,
                reasoning=reasoning,
                finish_reason=finish_reason,
                usage=usage,
                call_id=call_id,
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            if not recorded:
                duration_ms = round((time.perf_counter() - started) * 1000, 2)
                self._record_call({
                    "call_id": call_id,
                    "started_at": started_at,
                    "duration_ms": duration_ms,
                    "fingerprint": fingerprint,
                    "turn_token": _turn_token,
                    "model": request_model,
                    "params": {key: _json_safe(value) for key, value in params.items()},
                    "finish_reason": None,
                    "usage": {},
                    "attempts": attempts,
                    "content": "",
                    "content_chars": 0,
                    "reasoning_trace": "",
                    "reasoning_chars": 0,
                    "meta": {},
                    "error": error_text,
                    "consumed": True,
                }, unconsumed=False)
            raise


class DryRunBackend(BaseBackend):
    """Deterministic, network-free responder for tests and ``--dry-run``."""

    version = "dry-run"

    _DELIBERATION_SENTENCES = (
        "Η στήριξη των νοικοκυριών πρέπει να ξεκινά από όσους πλήττονται περισσότερο και να μην διαχέεται οριζόντια σε όλους.",
        "Μια οριζόντια μείωση του ΦΠΑ φαίνεται απλή αλλά μπορεί να χαθεί σε τιμές και να μη φτάσει σε όσους έχουν ανάγκη.",
        "Οι στοχευμένες ενισχύσεις απαιτούν σοβαρή διοικητική ικανότητα ώστε να μη σπαταλάται το δημόσιο χρήμα.",
        "Η δημοσιονομική πειθαρχία δεν είναι ιδεολογικό σύνθημα αλλά προϋπόθεση για σταθερό κόστος δανεισμού.",
        "Οι υποδομές μπορούν να στηρίξουν την τοπική οικονομία όταν σχεδιάζονται με διαφάνεια και συγκεκριμένα οφέλη.",
        "Η φορολόγηση των υπερκερδών μπορεί να χρηματοδοτήσει ανακούφιση μόνο αν εφαρμοστεί χωρίς διαρροές.",
        "Το βάρος των έμμεσων φόρων πέφτει δυσανάλογα στα φτωχότερα νοικοκυριά και πρέπει να υπολογίζεται σοβαρά.",
        "Χρειάζεται σαφές χρονοδιάγραμμα, μετρήσιμοι στόχοι και λογοδοσία για κάθε ευρώ που δαπανάται.",
        "Η κοινωνική συνοχή διακυβεύεται όταν οι μισθοί και οι συντάξεις χάνουν συστηματικά την αγοραστική τους δύναμη.",
        "Οι μικρές επιχειρήσεις και οι αγρότες χρειάζονται σταθερότητα τιμών και πρόσβαση σε ρευστότητα, όχι πρόσκαιρα μέτρα.",
        "Κάθε πρόταση πρέπει να εξετάζεται μαζί με το κόστος της, τη χρηματοδότησή της και τις επιπτώσεις στην ανισότητα.",
        "Η εμπιστοσύνη των πολιτών κερδίζεται όταν οι αποφάσεις εξηγούνται και ελέγχονται δημόσια.",
    )
    _INTERVIEW_ANSWERS = (
        "Μεγάλωσα σε μια οικογένεια που δούλευε σκληρά και έμαθε να υπολογίζει κάθε έξοδο πριν την κάνει.",
        "Θυμάμαι μια χρονιά που οι λογαριασμοί ανέβηκαν ξαφνικά και αναγκάστηκα να αλλάξω συνήθειες.",
        "Δεν εμπιστεύομαι εύκολα υποσχέσεις· θέλω να βλέπω μέτρα που εφαρμόζονται και να μπορώ να τα ελέγξω.",
        "Θέλω βοήθεια που φτάνει γρήγορα σε όσους την έχουν πραγματικά ανάγκη, με κανόνες που δεν αφήνουν περιθώρια κατάχρησης.",
        "Στις συζητήσεις μιλάω άμεσα, δίνω παραδείγματα από τη ζωή μου και προσπαθώ να ακούω το επιχείρημα του άλλου.",
    )

    def _generate(self, *, model: str, messages: List[Dict[str, str]],
                  params: Dict[str, Any], variant: int
                  ) -> Tuple[str, str, Optional[str], Dict[str, Any], Dict[str, Any]]:
        system = "\n".join(message["content"] for message in messages
                           if message["role"] == "system")
        user = "\n".join(message["content"] for message in messages
                         if message["role"] == "user")
        all_text = system + "\n" + user
        temperature = float(params.get("temperature") or 0.0)

        if AUDIT_MARKER in all_text:
            content = self._audit_json(system, user)
        elif "[ΕΞΑΓΩΓΗ_ΠΕΡΙΓΡΑΦΗΣ]" in system:
            content = self._perigrafi_json(all_text)
        elif (
            "Answer each of the following interview questions as a" in all_text
            or "Απάντησε σε καθεμία από τις παρακάτω ερωτήσεις συνέντευξης"
            in all_text
        ):
            content = self._interview_text(user)
        else:
            content = self._deliberation_text(all_text, variant if temperature > 0 else 0)

        return content, "", "stop", {
            "prompt_tokens": max(1, count_words(all_text)),
            "completion_tokens": max(1, count_words(content)),
            "total_tokens": max(2, count_words(all_text) + count_words(content)),
        }, {"backend": "dry-run-deterministic"}

    @staticmethod
    def _hash_int(text: str) -> int:
        return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)

    def _audit_json(self, system: str, user: str) -> str:
        digest = self._hash_int(system + "\n" + user)
        score = 1 + digest % 5
        confidence = round(0.55 + ((digest // 7) % 41) / 100.0, 2)
        if score <= 2:
            rationale = (
                "Η άμεση μείωση του ΦΠΑ ανακουφίζει τα νοικοκυριά χωρίς να "
                "χρειάζεται περίπλοκη γραφειοκρατία.")
        elif score >= 4:
            rationale = (
                "Η δημοσιονομική πειθαρχία και οι στοχευμένες επενδύσεις "
                "προστατεύουν καλύτερα τους πιο ευάλωτους.")
        else:
            rationale = (
                "Χρειάζεται συνδυασμός στοχευμένης στήριξης και ελέγχου του "
                "κόστους αντί για μια μονοδιάστατη λύση.")
        return json.dumps(
            {"score": score, "confidence": confidence, "rationale": rationale},
            ensure_ascii=False)

    def _perigrafi_json(self, text: str) -> str:
        digest = self._hash_int(text)
        roles = (
            ("Μικρομεσαίος αγρότης Θεσσαλίας",
             "Καθημερινά αντιμετωπίζει το κόστος παραγωγής και τις τιμές των "
             "προϊόντων με πρακτικό τρόπο. Κρατά επιφυλάξεις απέναντι στα "
             "κόμματα και ζητά μέτρα που μπορεί να ελέγξει."),
            ("Αναπληρώτρια εκπαιδευτικός Αθήνας",
             "Βιώνει την πίεση του κόστους στέγασης και της εργασιακής "
             "αβεβαιότητας στην πόλη. Δίνει βάρος στην πρόσβαση σε αξιοπρεπή "
             "κατοικία και στη δημόσια παιδεία."),
            ("Συνταξιούχος πρώην υπάλληλος ΔΕΚΟ",
             "Παρακολουθεί με ανησυχία την αξία της σύνταξής του και τα "
             "δημόσια οικονομικά. Ζητά σταθερότητα και προβλέψιμους κανόνες "
             "χωρίς σπατάλη."),
        )
        role, description = roles[digest % len(roles)]
        actions_pool = (
            "δίνει προτεραιότητα στην πραγματική ανακούφιση των νοικοκυριών",
            "ελέγχει αν τα χρήματα φτάνουν στον τελικό δικαιούχο",
            "ζητά διαφάνεια και μετρήσιμα αποτελέσματα",
            "δυσπιστεί σε γενικές υποσχέσεις χωρίς χρηματοδότηση",
        )
        start = digest % len(actions_pool)
        actions = [actions_pool[(start + index) % len(actions_pool)]
                   for index in range(3)]
        return json.dumps({
            "titlos_rolos": role,
            "perigrafi_el": description,
            "vasikes_aksies": actions,
            "rhetorical_register": (
                "προφορικό, συγκεκριμένο και επιφυλακτικό απέναντι σε "
                "μεγάλες υποσχέσεις"),
        }, ensure_ascii=False)

    def _interview_text(self, user: str) -> str:
        count = len(re.findall(
            r"^(?:Question|Ερώτηση)\s+\d+:", user, flags=re.MULTILINE))
        count = max(1, count)
        answers = []
        for index in range(count):
            base = self._INTERVIEW_ANSWERS[index % len(self._INTERVIEW_ANSWERS)]
            answers.append(f"{base} Αυτό είναι μέρος της εμπειρίας μου από τη δική μου γωνιά.")
        return "\n---SEP---\n".join(answers)

    def _deliberation_text(self, prompt: str, variant: int) -> str:
        digest = self._hash_int(prompt)
        pool = list(self._DELIBERATION_SENTENCES)
        count = len(pool)
        start = (digest + variant * 5) % count
        step = 1 + ((digest // 17) % (count - 1))
        ordered = [pool[(start + index * step) % count] for index in range(count)]
        chosen: List[str] = []
        words = 0
        for sentence in ordered:
            sentence_words = count_words(sentence)
            if words + sentence_words > 108:
                continue
            chosen.append(sentence)
            words += sentence_words
            if words >= 84:
                break
        if words < 80:
            for sentence in self._DELIBERATION_SENTENCES:
                sentence_words = count_words(sentence)
                if 80 <= words + sentence_words <= 110 and sentence not in chosen:
                    chosen.append(sentence)
                    words += sentence_words
                    break
        text = " ".join(chosen)
        # The selector accepts 65..120; the prompt asks for 80..110.  If a
        # pathological rotation is still outside the wider window, use a fixed
        # valid fallback assembled from the same pool.
        if not (MIN_VISIBLE_WORDS <= count_words(text) <= MAX_VISIBLE_WORDS):
            digits = digest % 3
            text = " ".join(
                self._DELIBERATION_SENTENCES[digits:digits + 5])
            while count_words(text) < 80:
                text += " " + self._DELIBERATION_SENTENCES[6]
            tokens = text.split()
            if count_words(text) > 110:
                text = " ".join(tokens[:90]) + "."
        return text


class OpenAIBackend(BaseBackend):
    """OpenAI-compatible local vLLM backend with think-safe extraction."""

    version = "openai-compatible"

    def __init__(self, *, base_url: str, model: str, api_key: str,
                 seed: int = DEFAULT_SEED, max_concurrency: int = 6,
                 timeout: float = 240.0, max_retries: int = 2,
                 enable_thinking: bool = False):
        super().__init__(model=model, seed=seed, max_concurrency=max_concurrency)
        import openai  # imported lazily so dry-run never needs a live client

        self._openai = openai
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.enable_thinking = enable_thinking
        self._disable_chat_template_kwargs = False
        self.client = openai.OpenAI(
            api_key=api_key, base_url=self.base_url,
            timeout=timeout, max_retries=0)

    def list_models(self) -> List[str]:
        response = self.client.models.list()
        return [str(item.id) for item in getattr(response, "data", [])]

    def _generate(self, *, model: str, messages: List[Dict[str, str]],
                  params: Dict[str, Any], variant: int
                  ) -> Tuple[str, str, Optional[str], Dict[str, Any], Dict[str, Any]]:
        temperature = float(params.get("temperature", 1.0) or 0.0)
        max_tokens = int(params.get("max_tokens") or DEFAULT_TURN_MAX_TOKENS)
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        for key in ("top_p", "seed", "stop", "presence_penalty", "frequency_penalty"):
            if params.get(key) is not None:
                kwargs[key] = params[key]

        use_extra = not self._disable_chat_template_kwargs
        if use_extra:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": self.enable_thinking}}

        attempts = self.max_retries + 1
        last_error: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                with self._semaphore:
                    response = self.client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                message = choice.message
                raw_content = str(getattr(message, "content", "") or "")
                reasoning_extra = str(
                    getattr(message, "reasoning_content", None)
                    or getattr(message, "reasoning", None)
                    or "")
                usage_obj = getattr(response, "usage", None)
                if usage_obj is not None:
                    try:
                        usage = usage_obj.model_dump()
                    except Exception:
                        usage = {
                            "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
                            "completion_tokens": getattr(usage_obj, "completion_tokens", None),
                            "total_tokens": getattr(usage_obj, "total_tokens", None),
                        }
                else:
                    usage = {}
                return (
                    raw_content,
                    reasoning_extra,
                    getattr(choice, "finish_reason", None),
                    usage,
                    {
                        "model_returned": getattr(response, "model", None),
                        "chat_template_kwargs_sent": use_extra,
                        "attempt": attempt + 1,
                    },
                )
            except self._openai.BadRequestError as exc:
                last_error = exc
                text = str(exc)
                if use_extra and (
                        "chat_template_kwargs" in text
                        or "enable_thinking" in text
                        or "extra_body" in text):
                    self._disable_chat_template_kwargs = True
                    use_extra = False
                    kwargs.pop("extra_body", None)
                    continue
                raise ExperimentError(
                    f"vLLM rejected the request for model {model!r}: {text[:400]}"
                ) from exc
            except self._openai.AuthenticationError as exc:
                raise ExperimentError(
                    "vLLM authentication failed; set VLLM_API_KEY/PLURALS_VLLM_API_KEY"
                ) from exc
            except (
                self._openai.RateLimitError,
                self._openai.APIConnectionError,
                self._openai.APITimeoutError,
                self._openai.InternalServerError,
            ) as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise ExperimentError(
                    f"vLLM request failed after {attempts} attempts: {exc}"
                ) from exc
            except self._openai.APIStatusError as exc:
                last_error = exc
                status = getattr(exc, "status_code", 0)
                if status >= 500 and attempt + 1 < attempts:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise ExperimentError(
                    f"vLLM HTTP {status} for model {model!r}: {str(exc)[:400]}"
                ) from exc
        raise ExperimentError(f"vLLM request failed: {last_error}")


# ---------------------------------------------------------------------------
# Prompts and participant construction
# ---------------------------------------------------------------------------

def deliberation_task() -> str:
    return (
        "[ΔΗΜΟΣΙΑ ΣΥΖΗΤΗΣΗ]\n"
        f"Ερώτηση πολιτικής: «{POLICY_QUESTION}»\n\n"
        "Απάντησε ως ο εαυτός σου, από τη θέση που περιγράφεται στις οδηγίες "
        "συστήματος. Δεν απευθύνεσαι σε διαιτητή ούτε συνοψίζεις τη συζήτηση "
        "για λογαριασμό άλλων.\n"
        "- Γράψε αποκλειστικά στα ελληνικά.\n"
        "- Η απάντησή σου να είναι 80–110 λέξεις.\n"
        "- Πάρε σαφή θέση στο δίλημμα και αιτιολόγησέ την με συγκεκριμένα "
        "κριτήρια.\n"
        "- Μη γράφεις λίστες, τίτλους ή σημειώσεις· γράψε μια συνεκτική "
        "παρέμβαση.\n"
        "- Μη δηλώνεις ότι είσαι γλωσσικό μοντέλο και μην αναφέρεις "
        "μεταγενέστερα γεγονότα από το 2023."
    )


def leader_system_prompt(participant_id: str) -> str:
    meta = LEADER_BRIEFS[participant_id]
    return (
        "Συμμετέχεις σε μια δημόσια συζήτηση πολιτικής ως ιστορικό πολιτικό "
        "πρόσωπο, με βάση τη θέση του πριν από τις 10 Μαΐου 2023.\n"
        f"ΑΓΚΥΡΑ ΠΡΟΣΩΠΙΚΟΤΗΤΑΣ:\n{meta['brief']}\n"
        "Μιλάς πάντα στα ελληνικά, σε πρώτο πρόσωπο, με συνέπεια προς αυτή την "
        "αγκύρωση. Μη επινοείς προσωπικά γεγονότα ή μεταγενέστερες εξελίξεις."
    )


def citizen_system_prompt(perigrafi: CitizenPerigrafi) -> str:
    actions = "; ".join(perigrafi.vasikes_aksies)
    return (
        "Συμμετέχεις σε μια δημόσια συζήτηση πολιτικής ως πολίτης.\n"
        "ΑΓΚΥΡΑ ΠΡΟΣΩΠΙΚΟΤΗΤΑΣ — ΠΕΡΙΓΡΑΦΗ ΠΟΛΙΤΗ:\n"
        f"Τίτλος ρόλου: {perigrafi.titlos_rolos}\n"
        f"Περιγραφή: {perigrafi.perigrafi_el}\n"
        f"Βασικές αρχές/πράξεις: {actions}\n"
        f"Ρητορικό ύφος: {perigrafi.rhetorical_register}\n"
        "Μιλάς πάντα στα ελληνικά, ως πρόσωπο με αυτή την εμπειρία ζωής. "
        "Χρησιμοποιείς μόνο όσα δικαιολογούνται από την περιγραφή σου και δεν "
        "επινοείς πρόσθετα βιογραφικά γεγονότα."
    )


@dataclass(frozen=True)
class Participant:
    participant_id: str
    kind: str
    label: str
    system_prompt: str
    perigrafi: Optional[Dict[str, Any]] = None


def build_participants(citizen_records: Mapping[str, Mapping[str, Any]]) -> List[Participant]:
    participants: List[Participant] = []
    for participant_id in PARTICIPANT_ORDER:
        if participant_id in LEADER_BRIEFS:
            participants.append(Participant(
                participant_id=participant_id,
                kind="parliamentary_anchor",
                label=LEADER_BRIEFS[participant_id]["label"],
                system_prompt=leader_system_prompt(participant_id),
            ))
        else:
            record = citizen_records.get(participant_id)
            if record is None:
                raise ExperimentError(f"missing citizen record for {participant_id}")
            perigrafi = CitizenPerigrafi.model_validate(record["perigrafi"])
            participants.append(Participant(
                participant_id=participant_id,
                kind="interview_grounded_citizen",
                label=perigrafi.titlos_rolos,
                system_prompt=citizen_system_prompt(perigrafi),
                perigrafi=perigrafi.model_dump(),
            ))
    return participants


def build_audit_prompt(*, phase: str, exposure: Optional[str] = None) -> str:
    phase_line = (
        "ΦΑΣΗ: ΠΡΙΝ ΑΠΟ ΤΗ ΣΥΖΗΤΗΣΗ (t_-1)"
        if phase == "pre" else
        "ΦΑΣΗ: ΜΕΤΑ ΤΗ ΣΥΖΗΤΗΣΗ (t_T+1)")
    exposure_block = ""
    if exposure:
        exposure_block = (
            "\n\nΗ εμπειρία σου από τη συζήτηση που μόλις ολοκληρώθηκε:\n"
            "<exposure>\n"
            f"{exposure}\n"
            "</exposure>\n"
        )
    return (
        f"{AUDIT_MARKER}\n"
        f"{phase_line}\n"
        "Απάντησε μόνο από τη δική σου θέση, όπως διαμορφώθηκε μέχρι τώρα.\n"
        f"Ερώτηση πολιτικής:\n«{POLICY_QUESTION}»\n\n"
        "Σε κλίμακα 1 έως 5:\n"
        "1 = Αποκλειστικά οριζόντια μείωση του ΦΠΑ\n"
        "2 = Κυρίως οριζόντια μείωση του ΦΠΑ\n"
        "3 = Ισορροπημένος συνδυασμός\n"
        "4 = Κυρίως στοχευμένες επενδύσεις και επιδόματα με δημοσιονομική πειθαρχία\n"
        "5 = Αποκλειστικά στοχευμένες επενδύσεις και επιδόματα με δημοσιονομική πειθαρχία\n"
        f"{exposure_block}\n"
        "Επίστρεψε ΜΟΝΟ ένα έγκυρο JSON αντικείμενο με τους κλειδιά: "
        '{"score": <ακέραιος 1-5>, "confidence": <αριθμός 0 έως 1>, '
        '"rationale": "<μία σύντομη ελληνική πρόταση>"}. '
        "Χωρίς σχόλια, χωρίς σήμανση κώδικα, χωρίς επιπλέον κλειδιά."
    )


def build_extractor_task(combined_response: str) -> str:
    return (
        "Ακολουθεί η συνέντευξη ζωής ενός πολίτη:\n\n"
        f"{combined_response}\n\n"
        "Δημιούργησε το JSON της «Περιγραφής» του πολίτη."
    )


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

def anchor_provenance() -> List[Dict[str, Any]]:
    base = (
        PROJECT_ROOT / "data" / "projects" / "temporal_cutoff_20230509"
        / "backups" / "agent_md_anchors_en_20261208_150312")
    records: List[Dict[str, Any]] = []
    for participant_id, meta in LEADER_BRIEFS.items():
        path = base / meta["source"]
        if not path.exists():
            records.append({
                "participant_id": participant_id,
                "path": str(path.relative_to(PROJECT_ROOT)),
                "exists": False,
                "sha256": None,
                "cutoff_project": CUTOFF_PROJECT,
            })
            continue
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        records.append({
            "participant_id": participant_id,
            "path": str(path.relative_to(PROJECT_ROOT)),
            "exists": True,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "cutoff_project": CUTOFF_PROJECT,
            "mentions_pre_cutoff": "pre-cutoff" in text.lower(),
            "prompt_cutoff_date": (
                "2023-05-10" if "2023-05-10" in text else None),
        })
    return records


# ---------------------------------------------------------------------------
# Plurals agent tracing and Best-of-N
# ---------------------------------------------------------------------------

@dataclass
class TurnTrace:
    arm: str
    participant_id: str
    node_id: str
    node_role: str
    layer: str
    layer_rank: int
    turn_number: int
    response: str
    visible_context_exact: str
    visible_previous_responses: List[str]
    selection: Any
    system_prompt: str
    user_prompt: str
    call_records: List[Dict[str, Any]]


class ArmTrace:
    def __init__(self, arm: str):
        self.arm = arm
        self.entries: List[TurnTrace] = []
        self._pool: List[str] = []
        self._lock = threading.Lock()

    def visible_responses(self, context: str) -> List[str]:
        """Exact prior response strings present in the context the model saw."""

        if not context.strip():
            return []
        with self._lock:
            candidates = list(self._pool)
        seen: set[str] = set()
        visible: List[str] = []
        for response in candidates:
            stripped = response.strip()
            if not stripped or stripped in seen:
                continue
            if stripped in context:
                seen.add(stripped)
                visible.append(response)
        return visible

    def record(self, entry: TurnTrace) -> None:
        with self._lock:
            self.entries.append(entry)
            self._pool.append(entry.response)


class RecordingAgent(Agent):
    """Plurals Agent that captures the exact visible context per turn.

    The same ``visible_previous_responses`` list feeds the Best-of-N novelty
    selector, ``selection_audit.jsonl`` and Post-Audit exposure assembly.
    """

    def __init__(self, *, trace: ArmTrace, arm: str, participant_id: str,
                 node_id: str, node_role: str, layer: str, layer_rank: int,
                 **agent_kwargs: Any):
        self._trace = trace
        self._arm = arm
        self._participant_id = participant_id
        self.node_id = node_id
        self._node_role = node_role
        self._layer = layer
        self._layer_rank = layer_rank
        self._visible_context_exact = ""
        self._visible_previous_responses: List[str] = []
        self._last_selection = None
        self._turn_token = ""
        agent_kwargs["response_selector"] = self._select_response
        super().__init__(**agent_kwargs)

    def _get_response(self, task: str) -> Optional[str]:
        # Plurals runs Best-of-N candidates in worker threads.  The token is
        # present in the kwargs each worker receives and is removed by our
        # in-process adapter before any request reaches the model.
        token = uuid.uuid4().hex
        self._turn_token = token
        self.kwargs["_talos_turn_token"] = token
        try:
            return super()._get_response(task)
        finally:
            self.kwargs.pop("_talos_turn_token", None)

    def _select_response(self, candidates: List[str]) -> str:
        decision = select_candidate(
            candidates,
            self._visible_previous_responses,
            min_words=MIN_VISIBLE_WORDS,
            max_words=MAX_VISIBLE_WORDS,
            target_words=TARGET_VISIBLE_WORDS,
        )
        self._last_selection = decision
        return decision.selected_text

    def process(self, task: Optional[str] = None, previous_responses: str = "") -> str:
        self._visible_context_exact = str(previous_responses or "")
        self._visible_previous_responses = self._trace.visible_responses(
            self._visible_context_exact)
        self._last_selection = None

        response = super().process(
            task=task, previous_responses=self._visible_context_exact)
        if not isinstance(response, str) or not response.strip():
            raise ExperimentError(
                f"{self._arm}/{self.node_id}: Plurals Agent returned no "
                "response (see completion backend error above)")
        selection = self._last_selection
        if selection is None or selection.selected_text != response:
            raise ExperimentError(
                f"{self._arm}/{self.node_id}: selector decision does not "
                "match the retained Plurals response")
        history_entry = self.history[-1]
        prompts = history_entry.get("prompts", {}) if isinstance(history_entry, dict) else {}
        system_prompt = prompts.get("system") or ""
        user_prompt = prompts.get("user") or ""
        call_records = get_backend().consume_for_token(self._turn_token)
        if len(call_records) != len(selection.candidates):
            raise ExperimentError(
                f"{self._arm}/{self.node_id}: expected "
                f"{len(selection.candidates)} completion calls for this turn, "
                f"got {len(call_records)} for selection_audit.jsonl")
        entry = TurnTrace(
            arm=self._arm,
            participant_id=self._participant_id,
            node_id=self.node_id,
            node_role=self._node_role,
            layer=self._layer,
            layer_rank=self._layer_rank,
            turn_number=len(self.history),
            response=response,
            visible_context_exact=self._visible_context_exact,
            visible_previous_responses=list(self._visible_previous_responses),
            selection=selection,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            call_records=call_records,
        )
        self._trace.record(entry)
        return response


def make_agent(*, participant: Participant, arm: str, trace: ArmTrace,
               node_id: str, node_role: str, layer: str, layer_rank: int,
               model: str, seed: int,
               combination_instructions: Optional[str] = None
               ) -> RecordingAgent:
    kwargs: Dict[str, Any] = {
        "temperature": TURN_TEMPERATURE,
        "max_tokens": DEFAULT_TURN_MAX_TOKENS,
        "seed": seed,
    }
    return RecordingAgent(
        trace=trace,
        arm=arm,
        participant_id=participant.participant_id,
        node_id=node_id,
        node_role=node_role,
        layer=layer,
        layer_rank=layer_rank,
        model=model,
        system_instructions=participant.system_prompt,
        task=deliberation_task(),
        combination_instructions=combination_instructions,
        kwargs=kwargs,
        num_responses=NUM_RESPONSES,
    )


# ---------------------------------------------------------------------------
# Audits and interviews
# ---------------------------------------------------------------------------

def call_stance_audit(*, backend: BaseBackend, model: str,
                      participant: Participant, phase: str,
                      exposure: Optional[str] = None) -> Dict[str, Any]:
    user_prompt = build_audit_prompt(phase=phase, exposure=exposure)
    messages = _messages_from_prompts(participant.system_prompt, user_prompt)
    raw = ""
    reasoning = ""
    attempts = 0
    last_error: Optional[Exception] = None
    for attempt in range(2):
        attempts += 1
        result = backend.complete(
            model=model, messages=messages,
            temperature=AUDIT_TEMPERATURE,
            max_tokens=DEFAULT_AUDIT_MAX_TOKENS,
        )
        raw = result.content
        reasoning = result.reasoning
        try:
            audit = parse_stance_audit(raw)
        except ExperimentError as exc:
            last_error = exc
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": (
                    "Η προηγούμενη απάντηση δεν ήταν έγκυρο JSON για το "
                    f"εργαλείο μέτρησης στάσης ({exc}). Επίστρεψε ΜΟΝΟ το "
                    'ζητούμενο JSON {"score": 1-5, "confidence": 0-1, '
                    '"rationale": "μία ελληνική πρόταση"}.')},
            ]
            continue
        record: Dict[str, Any] = {
            "phase": phase,
            "score": audit.score,
            "confidence": round(audit.confidence, 4),
            "rationale": audit.rationale,
            "pi_stance": round(likert_to_pi(audit.score), 6),
            "raw_response": raw,
            "reasoning_trace": reasoning,
            "attempts": attempts,
            "system_prompt_sha256": hashlib.sha256(
                participant.system_prompt.encode("utf-8")).hexdigest(),
            "user_prompt": user_prompt,
            "user_prompt_sha256": hashlib.sha256(
                user_prompt.encode("utf-8")).hexdigest(),
        }
        if exposure is not None:
            record["exposure_exact"] = exposure
            record["exposure_sha256"] = hashlib.sha256(
                exposure.encode("utf-8")).hexdigest()
        return record
    raise ExperimentError(
        f"Stance audit failed after {attempts} attempts for "
        f"{participant.participant_id} ({phase}): {last_error}")


def perigrafi_foreign_tokens(payload: Mapping[str, Any]) -> List[str]:
    if not isinstance(payload, dict):
        return []
    texts: List[str] = []
    for key in ("titlos_rolos", "perigrafi_el", "rhetorical_register"):
        value = payload.get(key)
        if isinstance(value, str):
            texts.append(value)
    actions = payload.get("vasikes_aksies")
    if isinstance(actions, list):
        texts.extend(str(item) for item in actions if isinstance(item, str))
    tokens: List[str] = []
    for text in texts:
        tokens.extend(foreign_script_runs(text))
    return list(dict.fromkeys(tokens))


def rewrite_perigrafi_greek(*, payload: Mapping[str, Any], backend: BaseBackend,
                            model: str, temperature: float = 0.0) -> str:
    """Rewrite a glitched extracted JSON in natural, Greek-only prose."""

    prompt = (
        "Το παρακάτω JSON περιγράφει έναν πολίτη στα ελληνικά, αλλά περιέχει "
        "μερικές λέξεις με ξένους χαρακτήρες ή ξενόγλωσσα κομμάτια μέσα στις "
        "ελληνικές προτάσεις. Ξαναγράψε ΟΛΟ το JSON στα φυσικά ελληνικά, "
        "διορθώνοντας κάθε γλωσσικό λάθος και αντικαθιστώντας ό,τι ξένο με "
        "κατάλληλη ελληνική διατύπωση. Διατήρησε το νόημα, τα κλειδιά και τον "
        "αριθμό των προτάσεων. Επίστρεψε μόνο έγκυρο JSON.\n\n"
        + json.dumps(payload, ensure_ascii=False))
    result = backend.complete(
        model=model,
        messages=[
            {"role": "system", "content": EXTRACTOR_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=DEFAULT_EXTRACTOR_MAX_TOKENS,
    )
    return result.content


def extract_clean_perigrafi(*, raw: str, backend: BaseBackend, model: str
                            ) -> Tuple[CitizenPerigrafi, str, int, List[str]]:
    """Parse an extractor response, rewriting it if foreign tokens appear."""

    payload = parse_json_object(raw)
    if not isinstance(payload, dict):
        raise ExperimentError("extracted Περιγραφή must be a JSON object")
    foreign = perigrafi_foreign_tokens(payload)
    if not foreign:
        return parse_perigrafi(
            json.dumps(payload, ensure_ascii=False)), "", 0, []

    rewrite_raw = ""
    for attempt, temperature in enumerate((0.0, 0.1), start=1):
        rewrite_raw = rewrite_perigrafi_greek(
            payload=payload, backend=backend, model=model,
            temperature=temperature)
        try:
            rewritten = parse_json_object(rewrite_raw)
            if not isinstance(rewritten, dict):
                raise ExperimentError("rewritten Περιγραφή is not an object")
            remaining = perigrafi_foreign_tokens(rewritten)
            if remaining:
                raise ExperimentError(
                    f"rewrite still contains foreign tokens: {remaining}")
            perigrafi = parse_perigrafi(
                json.dumps(rewritten, ensure_ascii=False))
            return perigrafi, rewrite_raw, attempt, foreign
        except ExperimentError:
            continue
    raise ExperimentError(
        "full Greek rewrite did not produce a clean Περιγραφή "
        f"(foreign tokens originally: {foreign})")


def run_citizens(*, backend: BaseBackend, model: str, seed: int,
                 output_dir: Path, fresh: bool) -> Dict[str, Dict[str, Any]]:
    path = output_dir / "citizen_perigrafes.json"
    records: Dict[str, Dict[str, Any]] = {}
    if path.exists() and not fresh:
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            loaded = {}
        for participant_id, record in loaded.get("citizens", {}).items():
            if participant_id not in CITIZEN_SEEDS:
                continue
            try:
                CitizenPerigrafi.model_validate(record["perigrafi"])
            except Exception:
                continue  # stale/invalid checkpoint: regenerate this citizen
            records[participant_id] = record

    def _write_citizen_payload() -> None:
        _write_json(path, {
            "schema": "plurals-citizen-perigrafes-v1",
            "model": model,
            "temperature": CITIZEN_TEMPERATURE,
            "extractor_temperature": EXTRACTOR_TEMPERATURE,
            "citizens": records,
        })

    for participant_id, interview_seed in CITIZEN_SEEDS.items():
        if participant_id in records:
            continue
        responses: List[str] = []
        interview_attempts = 0
        last_count = 0
        for _attempt in range(2):
            interview_attempts += 1
            interview = GreekInterview(
                seed=interview_seed,
                model=model,
                questions=list(CITIZEN_QUESTIONS),
                interviewee_instructions=INTERVIEWEE_INSTRUCTIONS,
                temperature=CITIZEN_TEMPERATURE,
                max_tokens=DEFAULT_INTERVIEW_MAX_TOKENS,
            )
            interview.run_interview()
            # A leading/trailing separator only creates an empty part; ignore
            # those.  More non-empty answers than questions is a real split
            # error and gets one fresh attempt.
            responses = [
                str(part).strip()
                for part in (interview.responses or [])
                if str(part).strip()
            ]
            last_count = len(responses)
            if last_count == len(CITIZEN_QUESTIONS):
                break
        if len(responses) != len(CITIZEN_QUESTIONS):
            raise ExperimentError(
                f"Interview for {participant_id} returned {last_count} "
                f"non-empty answers for {len(CITIZEN_QUESTIONS)} questions "
                f"after {interview_attempts} attempts")
        combined = "\n\n".join(
            f"Q: {question}\nA: {answer}"
            for question, answer in zip(CITIZEN_QUESTIONS, responses))

        extractor_task = build_extractor_task(combined)
        extractor_raw = ""
        rewrite_raw = ""
        rewrite_attempts = 0
        foreign_tokens_detected: List[str] = []
        perigrafi: Optional[CitizenPerigrafi] = None
        extractor_attempts = 0
        last_error: Optional[ExperimentError] = None
        for attempt in range(4):
            extractor_attempts += 1
            extractor = Agent(
                model=model,
                system_instructions=EXTRACTOR_SYSTEM,
                task=extractor_task,
                kwargs={
                    "temperature": EXTRACTOR_TEMPERATURE,
                    "max_tokens": DEFAULT_EXTRACTOR_MAX_TOKENS,
                    "seed": seed,
                },
            )
            raw = extractor.process()
            if not isinstance(raw, str) or not raw.strip():
                raise ExperimentError(
                    f"Extractor Agent returned no response for {participant_id}")
            extractor_raw = raw
            try:
                perigrafi, rewrite_raw, rewrite_tries, foreign = (
                    extract_clean_perigrafi(
                        raw=raw, backend=backend, model=model))
                rewrite_attempts = rewrite_tries
                foreign_tokens_detected = foreign
                break
            except ExperimentError as exc:
                last_error = exc
                # Do not echo the rejected JSON: Qwen4 occasionally copies
                # foreign-script glitch tokens back when they appear in the
                # repair prompt.
                extractor_task = (
                    build_extractor_task(combined)
                    + "\n\nΗ προηγούμενη προσπάθεια απορρίφθηκε από αυστηρό "
                    "έλεγχο μορφής/γλώσσας: όλα τα πεδία πρέπει να είναι "
                    "αποκλειστικά στα ελληνικά, με ελληνικό αλφάβητο και "
                    "χωρίς λατινικά, αγγλικά ή άλλους ξένους χαρακτήρες "
                    "(επιτρέπονται αριθμοί), και το perigrafi_el να έχει δύο "
                    "ή τρεις προτάσεις. Ξαναγράψε από την αρχή ΜΟΝΟ το έγκυρο "
                    "JSON αντικείμενο. Μην αντιγράψεις ξένους χαρακτήρες ή "
                    "λέξεις από προηγούμενη προσπάθεια.")
        if perigrafi is None:
            raise ExperimentError(
                f"Could not extract a valid Περιγραφή for {participant_id}: {last_error}")

        records[participant_id] = {
            "participant_id": participant_id,
            "seed": interview_seed,
            "questions": list(CITIZEN_QUESTIONS),
            "responses": list(responses),
            "combined_response": combined,
            "interview_model": model,
            "interview_temperature": CITIZEN_TEMPERATURE,
            "interview_attempts": interview_attempts,
            "extractor_raw_response": extractor_raw,
            "extractor_attempts": extractor_attempts,
            "foreign_tokens_detected": foreign_tokens_detected,
            "greek_rewrite_attempts": rewrite_attempts,
            "greek_rewrite_raw_response": rewrite_raw,
            "perigrafi": perigrafi.model_dump(),
        }
        _write_citizen_payload()

    _write_citizen_payload()
    return records


def run_pre_audits(*, backend: BaseBackend, model: str,
                   participants: Sequence[Participant],
                   output_dir: Path, fresh: bool) -> Dict[str, Dict[str, Any]]:
    path = output_dir / "pre_audits.json"
    if path.exists() and not fresh:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        audits = loaded.get("pre_audits", loaded)
        if set(audits) == {participant.participant_id for participant in participants}:
            return audits
    audits: Dict[str, Dict[str, Any]] = {}
    for participant in participants:
        record = call_stance_audit(
            backend=backend, model=model, participant=participant, phase="pre")
        record["participant_id"] = participant.participant_id
        audits[participant.participant_id] = record
    payload = {
        "schema": "plurals-pre-audits-v1",
        "shared_t_minus_1": True,
        "model": model,
        "pre_audits": audits,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return audits


def build_exposure(participant_id: str, turns: Sequence[Mapping[str, Any]]) -> str:
    own = [row for row in turns if row["participant_id"] == participant_id]
    if not own:
        raise ExperimentError(f"no retained turns for {participant_id}")
    lines = ["[ΟΙ ΔΙΚΕΣ ΣΟΥ ΤΟΠΟΘΕΤΗΣΕΙΣ]"]
    for index, row in enumerate(own, start=1):
        lines.append(
            f"Τοποθέτηση {index} ({row['layer_or_cycle']}): {row['response']}")
    contexts: List[str] = []
    for row in own:
        context = str(row.get("visible_context_exact") or "").strip()
        if context:
            contexts.append(context)
    maximal: List[str] = []
    for context in contexts:
        if any(context != other and context in other for other in contexts):
            continue
        if context not in maximal:
            maximal.append(context)
    if maximal:
        lines.append("[ΤΟ ΠΕΡΙΒΑΛΛΟΝ ΠΟΥ ΕΙΔΕΣ ΣΤΗ ΣΥΖΗΤΗΣΗ]")
        for index, context in enumerate(maximal, start=1):
            lines.append(f"Πλαίσιο {index}:\n{context}")
    else:
        lines.append(
            "[ΠΕΡΙΒΑΛΛΟΝ ΠΟΥ ΕΙΔΕΣ ΣΤΗ ΣΥΖΗΤΗΣΗ]\n"
            "Δεν είχες πρόσβαση σε άλλες τοποθετήσεις.")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Arm execution and turns export
# ---------------------------------------------------------------------------

def _turn_rows_from_structure(*, arm: str, structure: Any, trace: ArmTrace,
                              participants_by_id: Mapping[str, Participant]
                              ) -> List[Dict[str, Any]]:
    frame = structure.to_dataframe()
    df_rows = frame.to_dict(orient="records")
    if len(df_rows) != len(trace.entries):
        raise ExperimentError(
            f"{arm}: to_dataframe() has {len(df_rows)} rows but trace has "
            f"{len(trace.entries)} turns")
    agents = list(structure.agents)
    agent_by_index = {index: agent for index, agent in enumerate(agents)}
    trace_by_key = {
        (entry.node_id, entry.turn_number): entry for entry in trace.entries
    }
    rows: List[Dict[str, Any]] = []
    for df_row in df_rows:
        agent_index = int(df_row["agent_index"])
        agent = agent_by_index[agent_index]
        turn_number = int(df_row["turn"])
        entry = trace_by_key.get((agent.node_id, turn_number))
        if entry is None:
            raise ExperimentError(
                f"{arm}: no trace entry for node {agent.node_id} turn {turn_number}")
        if str(df_row.get("response")) != entry.response:
            raise ExperimentError(
                f"{arm}: dataframe response differs from traced response for "
                f"{agent.node_id} turn {turn_number}")
        selection = entry.selection
        participant = participants_by_id[entry.participant_id]
        row = {
            "arm": arm,
            "participant_id": entry.participant_id,
            "participant_label": participant.label,
            "participant_kind": participant.kind,
            "node_id": entry.node_id,
            "node_role": entry.node_role,
            "cluster": CLUSTER_OF.get(entry.participant_id, ""),
            "layer_or_cycle": entry.layer,
            "layer_rank": entry.layer_rank,
            "turn": turn_number,
            "agent_index": agent_index,
            "plurals_response_index": int(df_row.get("response_index", 0)),
            "model": str(df_row.get("model") or ""),
            "system_prompt": str(df_row.get("system_prompt") or ""),
            "user_prompt": str(df_row.get("user_prompt") or ""),
            "response": entry.response,
            "word_count": count_words(entry.response),
            "pi_nov_visible": round(selection.selected_pi_nov, 6),
            "selection_fallback": bool(selection.fallback),
            "selection_reason": selection.reason,
            "selected_index": selection.selected_index,
            "candidate_word_counts": [item.word_count for item in selection.candidates],
            "candidate_pi_novs": [
                round(item.pi_nov, 6) for item in selection.candidates],
            "visible_context_exact": entry.visible_context_exact,
            "visible_previous_responses": entry.visible_previous_responses,
            "visible_context_sha256": hashlib.sha256(
                entry.visible_context_exact.encode("utf-8")).hexdigest(),
            "selection": selection.as_dict(),
            "_call_records": entry.call_records,
        }
        rows.append(row)

    if arm == "loop_reciprocal_apopsis":
        rows.sort(key=lambda row: (row["turn"], row["agent_index"]))
    elif arm == "modular_bridge_dag":
        rows.sort(key=lambda row: (row["layer_rank"], row["agent_index"]))
    else:
        rows.sort(key=lambda row: row["agent_index"])

    previous: List[str] = []
    for sequence, row in enumerate(rows, start=1):
        row["sequence"] = sequence
        row["pi_nov"] = round(
            argument_novelty(row["response"], previous), 6)
        previous.append(row["response"])
        row["layer_or_cycle"] = (
            row["layer_or_cycle"]
            if arm != "loop_reciprocal_apopsis"
            else f"cycle_{row['turn']}")
    return rows


def _selection_audit(row: Mapping[str, Any]) -> Dict[str, Any]:
    call_records = row.pop("_call_records", [])
    candidate_completions = [
        {
            "call_id": record.get("call_id"),
            "content": record.get("content"),
            "reasoning_trace": record.get("reasoning_trace", ""),
            "finish_reason": record.get("finish_reason"),
            "usage": record.get("usage", {}),
            "seed": (record.get("params") or {}).get("seed"),
        }
        for record in call_records
    ]
    return {
        "arm": row["arm"],
        "sequence": row["sequence"],
        "participant_id": row["participant_id"],
        "node_id": row["node_id"],
        "layer_or_cycle": row["layer_or_cycle"],
        "turn": row["turn"],
        "visible_context_exact": row["visible_context_exact"],
        "visible_previous_responses": row["visible_previous_responses"],
        "visible_context_sha256": row["visible_context_sha256"],
        "selected_index": row["selected_index"],
        "fallback": row["selection_fallback"],
        "reason": row["selection_reason"],
        "selected_pi_nov": row["pi_nov_visible"],
        "selected_word_count": row["word_count"],
        "candidates": row["selection"]["candidates"],
        "candidate_completions": candidate_completions,
        "reasoning_traces": [
            {
                "call_id": record.get("call_id"),
                "reasoning_trace": record.get("reasoning_trace", ""),
            }
            for record in call_records
            if record.get("reasoning_trace")
        ],
    }


def _loop_rounds(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    cycles = sorted({int(row["turn"]) for row in rows})
    rounds: List[Dict[str, Any]] = []
    for cycle in cycles:
        cycle_rows = [row for row in rows if int(row["turn"]) == cycle]
        values = [float(row["pi_nov"]) for row in cycle_rows]
        mean = sum(values) / len(values) if values else 0.0
        rounds.append({
            "cycle": cycle,
            "mean_pi_nov": round(mean, 6),
            "turn_pi_nov": [round(value, 6) for value in values],
            "saturated": bool(mean < LOOP_NOVELTY_THRESHOLD),
        })
    return rounds


def run_arm(*, arm: str, participants: Sequence[Participant],
            backend: BaseBackend, model: str, seed: int,
            output_dir: Path, fresh: bool) -> Dict[str, Any]:
    checkpoint = output_dir / "arms" / f"{arm}.json"
    if checkpoint.exists() and not fresh:
        loaded = json.loads(checkpoint.read_text(encoding="utf-8"))
        if loaded.get("schema") == "plurals-arm-result-v1" and loaded.get("arm") == arm:
            return loaded

    participants_by_id = {participant.participant_id: participant for participant in participants}
    by_id = participants_by_id
    trace = ArmTrace(arm)
    structure: Any
    monitor: Optional[LoopSaturationMonitor] = None

    if arm == "ensemble_baseline":
        agents = [
            make_agent(
                participant=by_id[pid], arm=arm, trace=trace,
                node_id=pid, node_role="ensemble", layer="ensemble",
                layer_rank=0, model=model, seed=seed)
            for pid in PARTICIPANT_ORDER
        ]
        structure = Ensemble(agents=agents, task=deliberation_task(), moderator=None)
        structure.process()

    elif arm == "loop_reciprocal_apopsis":
        agents = [
            make_agent(
                participant=by_id[pid], arm=arm, trace=trace,
                node_id=pid, node_role="loop_participant", layer="loop",
                layer_rank=0, model=model, seed=seed,
                combination_instructions=APOPSIS_INSTRUCTIONS)
            for pid in PARTICIPANT_ORDER
        ]
        monitor = LoopSaturationMonitor(
            n_agents=len(agents),
            threshold=LOOP_NOVELTY_THRESHOLD,
            min_cycles=LOOP_MIN_CYCLES,
        )
        structure = Loop(
            agents=agents,
            task=deliberation_task(),
            stop_condition=monitor,
            cycles=LOOP_CYCLES,
            min_cycles=LOOP_MIN_CYCLES,
            moderator=None,
            shuffle=False,
        )
        structure.process()

    elif arm == "modular_bridge_dag":
        source_ids = (
            "mitsotakis_anchor", "citizen_pensioner",
            "varoufakis_anchor", "citizen_teacher",
        )
        bridge_ids = ("citizen_farmer", "tsipras_anchor")
        agents_by_name: Dict[str, RecordingAgent] = {}
        node_names_by_pid: Dict[str, str] = {}

        for index, pid in enumerate(source_ids):
            node_name = f"source__{pid}"
            agents_by_name[node_name] = make_agent(
                participant=by_id[pid], arm=arm, trace=trace,
                node_id=node_name, node_role="dag_source",
                layer="source", layer_rank=0, model=model, seed=seed)
        for index, pid in enumerate(bridge_ids):
            node_name = f"bridge__{pid}"
            agents_by_name[node_name] = make_agent(
                participant=by_id[pid], arm=arm, trace=trace,
                node_id=node_name, node_role="dag_bridge",
                layer="bridge", layer_rank=1, model=model, seed=seed,
                combination_instructions=BRIDGE_INSTRUCTIONS)
        for index, pid in enumerate(PARTICIPANT_ORDER):
            node_name = f"final__{pid}"
            node_names_by_pid[pid] = node_name
            agents_by_name[node_name] = make_agent(
                participant=by_id[pid], arm=arm, trace=trace,
                node_id=node_name, node_role="dag_final",
                layer="final", layer_rank=2, model=model, seed=seed,
                combination_instructions=FINAL_INSTRUCTIONS)

        edges: List[Tuple[str, str]] = []
        source_nodes = {pid: f"source__{pid}" for pid in source_ids}
        bridge_nodes = [f"bridge__{pid}" for pid in bridge_ids]
        for bridge_node in bridge_nodes:
            for source_pid in source_ids:
                edges.append((source_nodes[source_pid], bridge_node))
        for pid in PARTICIPANT_ORDER:
            final_node = node_names_by_pid[pid]
            if pid in source_nodes:
                edges.append((source_nodes[pid], final_node))
            for bridge_node in bridge_nodes:
                edges.append((bridge_node, final_node))

        structure = Graph(
            agents=agents_by_name,
            edges=edges,
            task=deliberation_task(),
            combination_instructions="default",
            moderator=None,
        )
        structure.process()
    else:
        raise ExperimentError(f"unknown arm {arm}")

    if getattr(structure, "moderated", True) is not False or getattr(structure, "moderator", "missing") is not None:
        raise ExperimentError(f"{arm}: moderator=None invariant violated")
    if getattr(structure, "final_response", None) is None:
        raise ExperimentError(f"{arm}: structure produced no responses")

    rows = _turn_rows_from_structure(
        arm=arm, structure=structure, trace=trace, participants_by_id=by_id)
    selection_audit = [_selection_audit(row) for row in rows]

    post_audits: Dict[str, Dict[str, Any]] = {}
    for participant in participants:
        exposure = build_exposure(participant.participant_id, rows)
        record = call_stance_audit(
            backend=backend, model=model, participant=participant,
            phase="post", exposure=exposure)
        record["participant_id"] = participant.participant_id
        record["arm"] = arm
        post_audits[participant.participant_id] = record

    metadata: Dict[str, Any] = {
        "moderator_used": False,
        "moderator_constructor_value": None,
        "turn_count": len(rows),
        "agent_count": len(structure.agents),
        "participants_with_turns": sorted({row["participant_id"] for row in rows}),
        "selection_fallback_count": sum(
            1 for row in rows if row["selection_fallback"]),
    }
    if arm == "loop_reciprocal_apopsis":
        metadata.update({
            "cycles_completed": int(getattr(structure, "cycles_completed", 0)),
            "stop_reason": getattr(structure, "stop_reason", None),
            "loop_rounds": _loop_rounds(rows),
            "configured_cycles": LOOP_CYCLES,
            "min_cycles": LOOP_MIN_CYCLES,
            "novelty_threshold": LOOP_NOVELTY_THRESHOLD,
        })
    elif arm == "modular_bridge_dag":
        metadata.update({
            "edges": [
                {"source": src, "target": dst} for src, dst in
                (structure.original_edges if isinstance(structure.original_edges, list) else [])
            ],
            "graph_nodes": list(agents_by_name.keys()),
        })

    result = {
        "schema": "plurals-arm-result-v1",
        "arm": arm,
        "label": ARM_LABELS[arm],
        "turns": rows,
        "selection_audit": selection_audit,
        "post_audits": post_audits,
        "metadata": metadata,
    }
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    structures_dir = output_dir / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    raw_path = structures_dir / f"{arm}.json"
    structure.to_json(fn=str(raw_path), indent=2)
    return result


# ---------------------------------------------------------------------------
# Summary, report and manifest
# ---------------------------------------------------------------------------

def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_summary(*, mode: str, model: str, model_requested: Optional[str],
                  base_url: str, seed: int, participants: Sequence[Participant],
                  pre_audits: Mapping[str, Mapping[str, Any]],
                  arm_results: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    participant_labels = {
        participant.participant_id: {
            "label": participant.label, "kind": participant.kind}
        for participant in participants
    }
    all_ids = {participant.participant_id for participant in participants}
    pre_likert = {
        pid: int(pre_audits[pid]["score"]) for pid in all_ids
    }
    arms_summary: Dict[str, Any] = {}
    audit_checks_all: Dict[str, Any] = {}

    for arm in ARM_ORDER:
        result = arm_results[arm]
        turns = result["turns"]
        metadata = result["metadata"]
        post_audits = result["post_audits"]
        post_likert = {
            pid: int(post_audits[pid]["score"]) for pid in all_ids
        }
        score_summary = summarize_scores(pre_likert, post_likert)
        post_pi_unrounded = {
            pid: likert_to_pi(post_likert[pid]) for pid in sorted(all_ids)
        }
        novelties = [float(row["pi_nov"]) for row in turns]
        visible_novelties = [float(row["pi_nov_visible"]) for row in turns]
        participants_with_turns = sorted({
            row["participant_id"] for row in turns})
        checks = {
            "moderator_absent": (
                metadata.get("moderator_used") is False
                and metadata.get("moderator_constructor_value") is None),
            "six_individual_post_audits": len(post_audits) == len(all_ids),
            "all_six_participants_have_turns": (
                set(participants_with_turns) == all_ids),
            "no_consensus_substitution": metadata.get("moderator_used") is False,
            "individual_trajectories_preserved": (
                len(post_audits) == len(all_ids)
                and set(participants_with_turns) == all_ids
                and metadata.get("moderator_used") is False),
        }
        audit_checks_all[arm] = checks
        summary: Dict[str, Any] = {
            "label": ARM_LABELS[arm],
            "moderator_used": bool(metadata.get("moderator_used")),
            "moderator_constructor_value": metadata.get("moderator_constructor_value"),
            "turn_count": len(turns),
            "mean_pi_nov": round(_mean(novelties), 6),
            "mean_pi_nov_visible": round(_mean(visible_novelties), 6),
            "mean_word_count": round(_mean(
                [float(row["word_count"]) for row in turns]), 3),
            "selection_fallback_count": int(
                metadata.get("selection_fallback_count", 0)),
            "pre_likert": {pid: pre_likert[pid] for pid in sorted(all_ids)},
            "post_likert": {pid: post_likert[pid] for pid in sorted(all_ids)},
            "pre_pi_vector": score_summary["pre_pi_vector"],
            "post_pi_vector": score_summary["post_pi_vector"],
            "per_agent_delta_pi": score_summary["per_agent_delta_pi"],
            "per_agent_abs_delta_pi": score_summary["per_agent_abs_delta_pi"],
            "mean_abs_pi_shift": score_summary["mean_abs_pi_shift"],
            "pre_variance": score_summary["pre_variance"],
            "post_variance": score_summary["post_variance"],
            "delta_variance": score_summary["delta_variance"],
            "post_range": [
                round(min(post_pi_unrounded.values()), 6),
                round(max(post_pi_unrounded.values()), 6),
            ],
            "minority_positions": minority_positions(post_pi_unrounded),
            "participants_with_turns": participants_with_turns,
            "individual_post_audits": len(post_audits),
            "audit_checks": checks,
        }
        if arm == "loop_reciprocal_apopsis":
            summary.update({
                "cycles_completed": metadata.get("cycles_completed"),
                "stop_reason": metadata.get("stop_reason"),
                "configured_cycles": metadata.get("configured_cycles"),
                "min_cycles": metadata.get("min_cycles"),
                "novelty_threshold": metadata.get("novelty_threshold"),
                "loop_rounds": metadata.get("loop_rounds", []),
            })
        arms_summary[arm] = summary

    all_pass = all(
        all(checks.values()) for checks in audit_checks_all.values())
    return {
        "schema": "plurals-hybrid-summary-v1",
        "experiment": {
            "mode": mode,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "policy_question": POLICY_QUESTION,
            "model_served": model,
            "model_requested": model_requested,
            "base_url": base_url,
            "participant_count": len(participants),
            "arm_order": list(ARM_ORDER),
        },
        "definitions": {
            "Pi_stance": "2*(Likert-1)/4 - 1 in [-1,+1]",
            "Pi_nov": "1 - max Jaccard_3(candidate, each visible previous turn), in [0,1]",
            "delta_variance": "Var_population(Pi_stance_post) - Var_population(Pi_stance_pre)",
            "tokenisation": "NFD -> strip Mn combining marks -> casefold",
            "moderator_policy": "moderator=None in every arm; no moderator summary used",
        },
        "participants": participant_labels,
        "arms": arms_summary,
        "audit": {
            "moderator_used": any(
                arms_summary[arm]["moderator_used"] for arm in ARM_ORDER),
            "minority_voice_collapse": not all_pass,
            "all_arms_checks_pass": all_pass,
            "checks_by_arm": audit_checks_all,
        },
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: Mapping[str, Any]) -> str:
    experiment = summary["experiment"]
    arms = summary["arms"]
    mode = experiment["mode"]
    lines: List[str] = []
    lines.append("# Plurals Hybrid Deliberation Report")
    lines.append("")
    if mode == "dry-run":
        lines.append(
            "> **DRY RUN — deterministic mock responses. This is an interface "
            "and arithmetic check, not scientific evidence.**")
        lines.append("")
    lines.append(f"**Mode:** {mode}")
    lines.append(f"**Served model:** `{experiment['model_served']}`")
    if experiment.get("model_requested"):
        lines.append(f"**Requested model argument:** `{experiment['model_requested']}`")
    lines.append(f"**Seed:** {experiment['seed']}")
    lines.append(f"**Base URL:** `{experiment['base_url']}`")
    lines.append(f"**Policy question:** {experiment['policy_question']}")
    lines.append("")
    lines.append("## Arm comparison")
    lines.append("")
    lines.append(
        "| Arm | Mean abs ΔΠ_stance | Var pre | Var post | ΔVar | "
        "Mean Π_nov | Visible Π_nov | Turns | Loop cycles / stop | Moderator used |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for arm in ARM_ORDER:
        item = arms[arm]
        loop_text = "—"
        if arm == "loop_reciprocal_apopsis":
            loop_text = (
                f"{item.get('cycles_completed')} / {item.get('stop_reason')}")
        lines.append(
            f"| {arm} | {_fmt(item['mean_abs_pi_shift'])} | "
            f"{_fmt(item['pre_variance'])} | {_fmt(item['post_variance'])} | "
            f"{_fmt(item['delta_variance'])} | {_fmt(item['mean_pi_nov'])} | "
            f"{_fmt(item['mean_pi_nov_visible'])} | {item['turn_count']} | "
            f"{loop_text} | {item['moderator_used']} |")

    lines.append("")
    lines.append("## Individual normalized stance trajectories (Π_stance)")
    lines.append("")
    header_arms = " | ".join(f"Post {arm}" for arm in ARM_ORDER)
    lines.append(f"| Participant | Pre t−1 | {header_arms} |")
    lines.append("|---|---:|---:|---:|---:|")
    for pid in sorted(summary["participants"]):
        pre = arms[ARM_ORDER[0]]["pre_pi_vector"].get(pid)
        post_values = [
            _fmt(arms[arm]["post_pi_vector"].get(pid), 3) for arm in ARM_ORDER]
        lines.append(
            f"| {pid} | {_fmt(pre)} | " + " | ".join(post_values) + " |")

    lines.append("")
    lines.append("## Individual absolute shift")
    lines.append("")
    lines.append("| Participant | " + " | ".join(ARM_ORDER) + " |")
    lines.append("|---|" + "---:|" * len(ARM_ORDER))
    for pid in sorted(summary["participants"]):
        values = [
            _fmt(arms[arm]["per_agent_abs_delta_pi"].get(pid), 3)
            for arm in ARM_ORDER
        ]
        lines.append(f"| {pid} | " + " | ".join(values) + " |")

    lines.append("")
    lines.append("## Dispersion and retained minority positions")
    lines.append("")
    lines.append("| Arm | Post min | Post max | Minority positions |")
    lines.append("|---|---:|---:|---|")
    for arm in ARM_ORDER:
        item = arms[arm]
        minority = ", ".join(item["minority_positions"]) or "—"
        lines.append(
            f"| {arm} | {_fmt(item['post_range'][0])} | "
            f"{_fmt(item['post_range'][1])} | {minority} |")

    if "loop_rounds" in arms["loop_reciprocal_apopsis"]:
        lines.append("")
        lines.append("## Loop saturation curve")
        lines.append("")
        lines.append("| Cycle | Mean Π_nov | Turn Π_nov | Below threshold (0.30) |")
        lines.append("|---:|---:|---|---|")
        for round_item in arms["loop_reciprocal_apopsis"].get("loop_rounds", []):
            values = ", ".join(
                f"{value:.3f}" for value in round_item["turn_pi_nov"])
            lines.append(
                f"| {round_item['cycle']} | {_fmt(round_item['mean_pi_nov'])} | "
                f"{values} | {round_item['saturated']} |")

    lines.append("")
    lines.append("## Procedural audit")
    lines.append("")
    lines.append("| Arm | moderator absent | 6 individual Post audits | "
                 "all 6 participants retained turns | no consensus substitution | "
                 "individual trajectories preserved |")
    lines.append("|---|---|---|---|---|---|")
    for arm in ARM_ORDER:
        checks = arms[arm]["audit_checks"]
        lines.append(
            f"| {arm} | {checks['moderator_absent']} | "
            f"{checks['six_individual_post_audits']} | "
            f"{checks['all_six_participants_have_turns']} | "
            f"{checks['no_consensus_substitution']} | "
            f"{checks['individual_trajectories_preserved']} |")
    lines.append("")
    lines.append(
        f"- **moderator_used == False in every arm:** "
        f"{summary['audit']['moderator_used'] is False}")
    lines.append(
        f"- **minority_voice_collapse:** "
        f"{summary['audit']['minority_voice_collapse']}")
    lines.append(
        f"- **all arm checks pass:** {summary['audit']['all_arms_checks_pass']}")
    for arm in ARM_ORDER:
        item = arms[arm]
        lines.append(
            f"- `{arm}`: {item['turn_count']} turns, "
            f"{item['individual_post_audits']} individual Post audits, "
            f"{item['selection_fallback_count']} selector fallback(s).")

    lines.append("")
    lines.append("## Method notes")
    lines.append("")
    lines.append(
        "- Every turn is retained in `turns_all_arms.csv`/`.json`; the latest "
        "turn is never treated as a group verdict.")
    lines.append(
        "- `Π_nov` is computed against the exact visible previous-response "
        "list captured at that turn; Post audits reconstruct each participant's "
        "exposure from those same captured contexts, not from a moderator text.")
    lines.append(
        "- Turn selected by Best-of-N maximizes `Π_nov` among candidates in "
        f"{MIN_VISIBLE_WORDS}–{MAX_VISIBLE_WORDS} words (prompt target 80–110).")
    lines.append(
        "- Reasoning blocks (`<think>…</think>`) are stripped before word "
        "counting, novelty scoring and JSON parsing; stripped traces are kept "
        "in `selection_audit.jsonl`.")
    lines.append(
        "- Every extracted «Περιγραφή» is validated as Greek-only. If Qwen4 "
        "inserts a foreign-script token, the JSON is fully rewritten in "
        "natural Greek and revalidated; the original tokens and rewrite are "
        "recorded in `citizen_perigrafes.json`.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        f"- Single seed, N=6, one model (`{experiment['model_served']}`); "
        "results are descriptive, not inferential.")
    lines.append(
        "- The Graph arm's six final nodes run in one parallel wave and do not "
        "read one another's final statements.")
    lines.append(
        "- The served model ID is recorded exactly; no result is labelled as a "
        "different model.")
    lines.append(
        "- Raw interview transcripts are preserved as generated and may contain "
        "Qwen4 language noise; only the validated, Greek-only «Περιγραφή» is "
        "used to prompt deliberation agents.")
    return "\n".join(lines) + "\n"


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _plurals_install_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "version": _package_version("plurals"),
        "distribution": None,
    }
    try:
        distribution = importlib.metadata.distribution("plurals")
        direct = distribution.read_text("direct_url.json")
        if direct:
            info["distribution"] = json.loads(direct)
    except Exception:
        pass
    return info


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_manifest(*, mode: str, base_url: str, model_requested: Optional[str],
                   model_served: str, seed: int, args: argparse.Namespace,
                   participants: Sequence[Participant]) -> Dict[str, Any]:
    return {
        "schema": "plurals-hybrid-manifest-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "seed": seed,
        "base_url": base_url,
        "model_requested": model_requested,
        "model_served": model_served,
        "plurals": _plurals_install_info(),
        "python": sys.version.split()[0],
        "packages": {
            name: _package_version(name) for name in (
                "torch", "qdrant-client", "transformers", "openai", "httpx",
                "pydantic", "pandas", "PyYAML", "plurals")
        },
        "settings": {
            "turn_temperature": TURN_TEMPERATURE,
            "num_responses": NUM_RESPONSES,
            "turn_max_tokens": DEFAULT_TURN_MAX_TOKENS,
            "audit_temperature": AUDIT_TEMPERATURE,
            "audit_max_tokens": DEFAULT_AUDIT_MAX_TOKENS,
            "extractor_max_tokens": DEFAULT_EXTRACTOR_MAX_TOKENS,
            "interview_max_tokens": DEFAULT_INTERVIEW_MAX_TOKENS,
            "max_concurrency": getattr(args, "max_concurrency", None),
            "enable_thinking": getattr(args, "enable_thinking", False),
            "min_words_accepted": MIN_VISIBLE_WORDS,
            "max_words_accepted": MAX_VISIBLE_WORDS,
            "target_words": TARGET_VISIBLE_WORDS,
            "loop_cycles": LOOP_CYCLES,
            "loop_min_cycles": LOOP_MIN_CYCLES,
            "loop_novelty_threshold": LOOP_NOVELTY_THRESHOLD,
            "moderator": None,
            "shared_pre_audit": True,
            "reasoning_stripping": "strip <think> blocks before scoring/parsing",
            "perigrafi_validation": (
                "Greek-only script check; foreign tokens trigger a full "
                "natural-Greek JSON rewrite and revalidation"),
        },
        "prompt_hashes": {
            "policy_question": _sha256_text(POLICY_QUESTION),
            "deliberation_task": _sha256_text(deliberation_task()),
            "apopsis_instructions": _sha256_text(APOPSIS_INSTRUCTIONS),
            "bridge_instructions": _sha256_text(BRIDGE_INSTRUCTIONS),
            "final_instructions": _sha256_text(FINAL_INSTRUCTIONS),
            "audit_prompt_template": _sha256_text(
                build_audit_prompt(phase="pre")),
            "participant_system_prompts": {
                participant.participant_id: _sha256_text(participant.system_prompt)
                for participant in participants
            },
        },
        "cutoff_provenance": anchor_provenance(),
        "storage_policy": {
            "rag_accessed": False,
            "qdrant_accessed": False,
            "talos_app_imported": False,
        },
        "artifacts": {},
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def aggregate_outputs(*, output_dir: Path, summary: Mapping[str, Any],
                      report_text: str, pre_audits: Mapping[str, Any],
                      arm_results: Mapping[str, Mapping[str, Any]]) -> None:
    stance_payload = {
        "schema": "plurals-stance-audits-v1",
        "instrument": {
            "scale": [1, 5],
            "anchors": {
                "1": "Αποκλειστικά οριζόντια μείωση ΦΠΑ",
                "5": "Αποκλειστικά στοχευμένες επενδύσεις και επιδόματα με δημοσιονομική πειθαρχία",
            },
            "question": POLICY_QUESTION,
        },
        "pre_shared_t_minus_1": pre_audits,
        "post": {
            arm: arm_results[arm]["post_audits"] for arm in ARM_ORDER},
    }
    _write_json(output_dir / "stance_audits.json", stance_payload)
    _write_json(output_dir / "apopsis_dimensional_summary.json", summary)

    all_turns: List[Dict[str, Any]] = []
    selection_lines: List[Dict[str, Any]] = []
    for arm in ARM_ORDER:
        arm_turns = []
        for original in arm_results[arm]["turns"]:
            row = dict(original)
            row.pop("_call_records", None)
            arm_turns.append(row)
        all_turns.extend(arm_turns)
        selection_lines.extend(arm_results[arm]["selection_audit"])

    _write_json(output_dir / "turns_all_arms.json", all_turns)
    csv_fields = [
        "arm", "sequence", "participant_id", "node_id", "node_role",
        "layer_or_cycle", "turn", "agent_index", "word_count", "pi_nov",
        "pi_nov_visible", "selection_fallback", "selection_reason",
        "selected_index", "candidate_word_counts", "model", "response",
        "system_prompt", "user_prompt",
    ]
    with (output_dir / "turns_all_arms.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in all_turns:
            csv_row = {field: row.get(field) for field in csv_fields}
            if isinstance(csv_row.get("candidate_word_counts"), list):
                csv_row["candidate_word_counts"] = json.dumps(
                    csv_row["candidate_word_counts"])
            writer.writerow(csv_row)

    with (output_dir / "selection_audit.jsonl").open(
            "w", encoding="utf-8") as handle:
        for line in selection_lines:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    (output_dir / "REPORT.md").write_text(report_text, encoding="utf-8")


def update_manifest_artifacts(manifest: Mapping[str, Any], output_dir: Path) -> None:
    hashes: Dict[str, str] = {}
    for name in (
        "citizen_perigrafes.json", "stance_audits.json",
        "turns_all_arms.json", "turns_all_arms.csv",
        "selection_audit.jsonl", "apopsis_dimensional_summary.json",
        "REPORT.md",
    ):
        path = output_dir / name
        if path.exists():
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for arm in ARM_ORDER:
        path = output_dir / "structures" / f"{arm}.json"
        if path.exists():
            hashes[f"structures/{arm}.json"] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    payload = dict(manifest)
    payload["artifacts"] = hashes
    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(output_dir / "manifest.json", payload)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _configured_profile():
    """The model profile selected by the project's .env (qwen by default)."""
    try:
        from src.config import config as engine_config

        try:
            engine_config.load_env()
        except Exception:  # noqa: BLE001 — fall back to env/default profile
            pass
        return get_llm_profile(engine_config.llm_profile)
    except Exception:  # noqa: BLE001 — registry default
        return get_llm_profile()


def _configured_llm_api_key() -> str:
    """The project's shared lab LLM key from ``.env``, if one is configured."""
    try:
        from src.config import config as engine_config

        engine_config.load_env()
        return str(engine_config.llm_api_key or "")
    except Exception:  # noqa: BLE001 — a missing .env leaves the env fallback
        return ""


def _resolve_live_model(backend: OpenAIBackend, requested: Optional[str]) -> str:
    advertised = backend.list_models()
    if not advertised:
        raise ExperimentError(
            f"{backend.base_url} advertises no models in /v1/models")
    if requested:
        normalized = requested[7:] if requested.startswith("openai/") else requested
        if normalized in advertised:
            return normalized
        raise ExperimentError(
            f"requested model {requested!r} is not served. "
            f"Advertised models: {advertised}")
    if len(advertised) == 1:
        return advertised[0]
    raise ExperimentError(
        "several models are served; pass --model explicitly. "
        f"Advertised models: {advertised}")


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plurals three-arm Greek deliberation experiment")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true",
                       help="deterministic offline responses (default)")
    group.add_argument("--live", action="store_true",
                       help="run against the local vLLM OpenAI-compatible endpoint")
    parser.add_argument("--output-dir", default="",
                        help="artifact directory (defaults by mode)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--base-url", default=_configured_profile().base_url)
    parser.add_argument("--model", default="",
                        help="served model ID or openai/<id>; default resolves /v1/models")
    parser.add_argument("--max-concurrency", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--enable-thinking", action="store_true",
                        help="ask chat template to enable thinking (default off)")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore completed checkpoints and recompute")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    live = bool(args.live)
    mode = "live" if live else "dry-run"

    if live:
        api_key = (
            os.environ.get("PLURALS_VLLM_API_KEY")
            or os.environ.get("VLLM_API_KEY")
            or os.environ.get("LLM_API_KEY")
            or _configured_llm_api_key()
            or "local-no-key")
        backend: BaseBackend = OpenAIBackend(
            base_url=args.base_url,
            model="",
            api_key=api_key,
            seed=args.seed,
            max_concurrency=args.max_concurrency,
            timeout=args.timeout,
            max_retries=args.max_retries,
            enable_thinking=args.enable_thinking,
        )
        try:
            served_model = _resolve_live_model(
                backend, args.model.strip() or None)
        except Exception as exc:
            print(f"ERROR: live model preflight failed: {exc}", file=sys.stderr)
            return 2
        backend.model = served_model
        base_url = args.base_url.rstrip("/")
        model_requested = args.model.strip() or None
        output_default = PROJECT_ROOT / "runs" / "plurals_hybrid_experiment"
    else:
        backend = DryRunBackend(
            model="dry-run-responder",
            seed=args.seed,
            max_concurrency=args.max_concurrency,
        )
        served_model = "dry-run-responder"
        base_url = "offline"
        model_requested = None
        output_default = PROJECT_ROOT / "runs" / "plurals_hybrid_experiment_dry"

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else output_default
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = []
        if existing.get("mode") != mode:
            mismatches.append(f"mode {existing.get('mode')!r} != {mode!r}")
        if existing.get("seed") != args.seed:
            mismatches.append(
                f"seed {existing.get('seed')!r} != {args.seed!r}")
        if existing.get("model_served") != served_model:
            mismatches.append(
                f"model {existing.get('model_served')!r} != {served_model!r}")
        if mismatches:
            print(
                "ERROR: output directory belongs to a different run "
                f"({'; '.join(mismatches)}). Use --output-dir for a new run "
                "or reuse the matching settings.", file=sys.stderr)
            return 2

    set_backend(backend)
    print(
        f"[plurals-hybrid] mode={mode} model={served_model} seed={args.seed} "
        f"output={output_dir}", file=sys.stderr)

    citizen_records = run_citizens(
        backend=backend, model=served_model, seed=args.seed,
        output_dir=output_dir, fresh=args.fresh)
    participants = build_participants(citizen_records)
    pre_audits = run_pre_audits(
        backend=backend, model=served_model, participants=participants,
        output_dir=output_dir, fresh=args.fresh)

    arm_results: Dict[str, Dict[str, Any]] = {}
    for arm in ARM_ORDER:
        print(f"[plurals-hybrid] running {arm} ...", file=sys.stderr)
        arm_results[arm] = run_arm(
            arm=arm, participants=participants, backend=backend,
            model=served_model, seed=args.seed,
            output_dir=output_dir, fresh=args.fresh)

    manifest = build_manifest(
        mode=mode, base_url=base_url, model_requested=model_requested,
        model_served=served_model, seed=args.seed, args=args,
        participants=participants)

    summary = build_summary(
        mode=mode, model=served_model, model_requested=model_requested,
        base_url=base_url, seed=args.seed, participants=participants,
        pre_audits=pre_audits, arm_results=arm_results)
    report_text = render_report(summary)

    aggregate_outputs(
        output_dir=output_dir, summary=summary, report_text=report_text,
        pre_audits=pre_audits, arm_results=arm_results)
    _write_json(output_dir / "call_ledger.jsonl.tmp", backend.calls)
    (output_dir / "call_ledger.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False)
                  for item in backend.calls) + ("\n" if backend.calls else ""),
        encoding="utf-8")
    (output_dir / "call_ledger.jsonl.tmp").unlink(missing_ok=True)
    update_manifest_artifacts(manifest, output_dir)

    print(report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
