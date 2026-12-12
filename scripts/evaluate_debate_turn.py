#!/usr/bin/env python3
"""Before/after benchmark for one debate turn (R1_Q2, Tsipras).

Runs the same persona and question through:

* **before** — raw question for retrieval, an English memory block that still
  carries ``[grpar-…]`` ids, no concreteness rule;
* **after** — distilled policy query, Greek memory block without ids, the
  concreteness/oral-register rules and the id prohibition.

It reports ``Sim_bge`` (bge-m3 cosine against the ERT ground truth),
``Mech_F1`` (policy-mechanism overlap against curated anchors), chunk-id
occurrences in the prompt and the generated text, Greek share, and foreign
script bleed.

Run from the repository root with the cutoff root selected:

    TALOS_PROJECT_ROOT="$PWD/data/temporal_cutoff_20230509" \
      venv/bin/python scripts/evaluate_debate_turn.py --mode both
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import frontmatter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and loads the project .env

from talos_src.core.agent.language import (  # noqa: E402
    foreign_script_words,
    greek_ratio,
)
from talos_src.core.agent.persona_chat import resolve_chat_client  # noqa: E402
from talos_src.core.parliament.personas.mech import mech_f1  # noqa: E402
from talos_src.core.rag.embeddings import get_embedding_model  # noqa: E402
from talos_src.core.rag.prompts import format_context  # noqa: E402
from talos_src.core.rag.service import consult  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.turn import prepare_turn  # noqa: E402

DEFAULT_DATA = (
    PROJECT_ROOT / "data" / "users" / "Panos" / "projects"
    / "00.basline_experiment" / "ert_debate_2023_05_10.json")
DEFAULT_OUT = PROJECT_ROOT / "reports" / "GREEK_TURN_BENCHMARK.md"
DEFAULT_AGENT = "alexis_tsipras_agent"
DEFAULT_ERT_SPEAKER = "alexis_tsipras"
DEFAULT_JOURNALIST = "antonis_sroiter"
DEFAULT_QUESTION = "ert2023_r01_t007"
DEFAULT_ANSWER = "ert2023_r01_t008"

#: Curated mechanisms for the R1_Q2 costing question.  They are intentionally
#: concrete: a rhetorically aligned answer that names none of them scores low.
EXPECTED_ANCHORS = (
    "αναλυτική κοστολόγηση",
    "μέτρα ελάφρυνσης",
    "αύξηση μισθών",
    "13η σύνταξη",
    "φορολόγηση υπερκερδών",
    "προστασία πρώτης κατοικίας",
    "κόστος δαπανών",
    "έσοδα",
)

_ID_RE = re.compile(r"\[(?:grpar|epar)-[^\]]*\]")


def _find_turn(turns: List[Dict[str, Any]], *, turn_id: str,
               round_id: int, speaker: str, target: str,
               turn_type: str) -> Dict[str, Any]:
    for turn in turns:
        if turn.get("turn_id") == turn_id:
            return turn
    for turn in turns:
        if (turn.get("round_id") == round_id
                and turn.get("speaker_id") == speaker
                and turn.get("target_id") == target
                and turn.get("turn_type") == turn_type):
            return turn
    raise SystemExit(f"turn not found: {turn_id}")


def _persona_body(note_path: Path) -> str:
    post = frontmatter.load(note_path)
    return post.content.split("<details>")[0].strip()


def _generate(client: Any, model: str, *, system_prompt: str,
              user_prompt: str, temperature: float,
              max_tokens: int) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()


def _embed(text: str) -> Any:
    import numpy as np

    model = get_embedding_model("BAAI/bge-m3")
    vector = np.asarray(model.get_text_embedding(text or " "), dtype=float)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def _sim_bge(left: str, right: str) -> float:
    import numpy as np

    a, b = _embed(left), _embed(right)
    return float(np.dot(a, b))


def _metrics(text: str, truth: str,
             anchors: Tuple[str, ...]) -> Dict[str, Any]:
    mech = mech_f1(text, anchors)
    return {
        "sim_bge": round(_sim_bge(truth, text), 4),
        "mech_f1": mech["f1"],
        "mech_matched": mech["matched"],
        "mech_expected": mech["expected"],
        "greek_ratio": round(greek_ratio(text), 4),
        "foreign_script": list(foreign_script_words(text)),
        "chunk_ids_in_text": _ID_RE.findall(text),
        "chars": len(text),
    }


def _before(question: str, persona: str, *, user_id: str,
            agent_id: str) -> Tuple[str, str, str, Dict[str, Any]]:
    settings = replace(RagSettings.from_env(), query_distillation=False)
    context = consult(
        user_id=user_id, agent_id=agent_id, query=question,
        token_capital=6000, settings=settings)
    block = format_context(context, language="en") if context.used else ""
    system_prompt = persona + ("\n\n" + block if block else "")
    user_prompt = (
        "You are Alexis Tsipras in a televised leaders' debate. "
        f"A journalist asks:\n\n{question}\n\n"
        "Answer in Greek in 1–2 paragraphs, under 900 characters.")
    meta = {
        "retrieval_query": question,
        "retrieved_chunk_ids": list(context.chunk_ids),
        "prompt_chunk_ids": _ID_RE.findall(system_prompt),
    }
    return system_prompt, user_prompt, system_prompt, meta


def _after(question: str, persona: str, anchor: str, *, user_id: str,
           agent_id: str) -> Tuple[str, str, str, Dict[str, Any]]:
    settings = replace(RagSettings.from_env(), query_distillation=True)
    user_prompt = (
        "ΛΕΙΤΟΥΡΓΙΑ: ΔΗΜΟΣΙΑ ΤΟΠΟΘΕΤΗΣΗ\n\n"
        "Είσαι ο Αλέξης Τσίπρας σε τηλεοπτική αντιπαράθεση αρχηγών. "
        "Ο δημοσιογράφος Αντώνης Σρόιτερ σου θέτει:\n\n"
        f"«{question}»\n\n"
        "Απάντησε στον δημοσιογράφο με φυσικό ρυθμό τηλεοπτικής "
        "αντιπαράθεσης, σε 1–2 παραγράφους και κάτω από 900 χαρακτήρες. "
        "Ονόμασε 2–3 συγκεκριμένα μέτρα πολιτικής ή θεσμικούς μηχανισμούς "
        "σχετικούς με το ερώτημα. Η τελευταία πρόταση πρέπει να είναι "
        "συγκεκριμένη δέσμευση ή μέτρο, όχι αφηρημένη αρχή: απαγορεύεται "
        "κλείσιμο με «θεμελιώδη αρχή», «η διαφάνεια δεν είναι "
        "διαπραγματεύσιμη» ή παρόμοια διατύπωση. Μην επινοείς μέτρα· "
        "χρησιμοποίησε μόνο όσα αναφέρονται στο αγκύρωμα ή στα ανακτημένα "
        "τεκμήρια. Μην αναφέρεις κωδικούς τεκμηρίων, ημερομηνίες συνεδριάσεων "
        "ή αγκύλες `[...]` στον προφορικό σου λόγο.")
    system_prompt = persona + (
        f"\n\nΑΓΚΥΡΑ ΠΡΟΣΩΠΙΚΟΤΗΤΑΣ: {anchor}" if anchor else "")
    turn = prepare_turn(
        user_id=user_id, agent_id=agent_id, system_prompt=system_prompt,
        query=question, message=user_prompt, token_capital=6000,
        allow_tool=False, settings=settings)
    meta = {
        "retrieval_query": (turn.context.retrieval_query
                            if turn.context is not None else question),
        "retrieved_chunk_ids": (turn.context.chunk_ids
                                if turn.context is not None else []),
        "prompt_chunk_ids": _ID_RE.findall(turn.prompt),
    }
    return turn.prompt, user_prompt, turn.prompt, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--user", default="Panos")
    parser.add_argument("--agent", default=DEFAULT_AGENT)
    parser.add_argument("--note", default="",
                        help="Persona agent.md (defaults to the cutoff root path)")
    parser.add_argument("--mode", choices=("before", "after", "both"),
                        default="both")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=500)
    args = parser.parse_args()

    document = json.loads(Path(args.data).expanduser().read_text(
        encoding="utf-8"))
    turns = document.get("turns") or []
    question_turn = _find_turn(
        turns, turn_id=DEFAULT_QUESTION, round_id=1,
        speaker=DEFAULT_JOURNALIST, target=DEFAULT_ERT_SPEAKER,
        turn_type="primary_question")
    answer_turn = _find_turn(
        turns, turn_id=DEFAULT_ANSWER, round_id=1,
        speaker=DEFAULT_ERT_SPEAKER, target="", turn_type="primary_answer")
    question = str(question_turn.get("text_clean")
                   or question_turn.get("text_raw") or "").strip()
    truth = str(answer_turn.get("text_clean")
                or answer_turn.get("text_raw") or "").strip()

    note_path = (Path(args.note).expanduser().resolve()
                 if args.note else
                 PROJECT_ROOT / "data" / "temporal_cutoff_20230509" / "data"
                 / "users" / args.user / "agents" / args.agent / "agent.md")
    persona = _persona_body(note_path)
    anchor = str(frontmatter.load(note_path).metadata.get(
        "persona_anchor") or "").strip()
    client, model = resolve_chat_client(args.user, "default")

    results: Dict[str, Dict[str, Any]] = {}
    started = time.monotonic()
    for mode in (("before", "after") if args.mode == "both" else (args.mode,)):
        builder = _before if mode == "before" else _after
        if mode == "after":
            system_prompt, user_prompt, _, meta = builder(
                question, persona, anchor, user_id=args.user,
                agent_id=args.agent)
        else:
            system_prompt, user_prompt, _, meta = builder(
                question, persona, user_id=args.user, agent_id=args.agent)
        text = _generate(
            client, model, system_prompt=system_prompt,
            user_prompt=user_prompt, temperature=args.temperature,
            max_tokens=args.max_tokens)
        results[mode] = {
            "text": text,
            "prompt_chunk_ids": meta["prompt_chunk_ids"],
            "retrieval_query": meta["retrieval_query"],
            "retrieved_chunk_ids": meta["retrieved_chunk_ids"],
            **_metrics(text, truth, EXPECTED_ANCHORS),
        }
        print(f"[{mode}] chars={len(text)} sim={results[mode]['sim_bge']} "
              f"mech={results[mode]['mech_f1']} "
              f"ids_in_text={len(results[mode]['chunk_ids_in_text'])} "
              f"ids_in_prompt={len(meta['prompt_chunk_ids'])}")

    elapsed = round(time.monotonic() - started, 1)
    lines = [
        "# Greek debate turn benchmark — R1_Q2 (Tsipras / Sroiter)",
        "",
        f"Model: `{model}` · temperature {args.temperature} · "
        f"max tokens {args.max_tokens} · elapsed {elapsed}s",
        "",
        "The `before` arm uses the raw question and the legacy English memory "
        "block with stored-record ids; the `after` arm uses the distilled "
        "policy query, the id-free Greek block and the updated persona anchor.",
        "",
        "## Question",
        "",
        f"> {question}",
        "",
        "## Ground truth (ERT, 2023-05-10)",
        "",
        f"> {truth}",
        "",
        "## Results",
        "",
        "| Mode | Sim_bge | Mech_F1 | IDs in prompt | IDs in text | Greek share | Foreign script | Chars |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for mode, row in results.items():
        lines.append(
            f"| {mode} | {row['sim_bge']} | {row['mech_f1']} | "
            f"{len(row['prompt_chunk_ids'])} | "
            f"{len(row['chunk_ids_in_text'])} | {row['greek_ratio']} | "
            f"{', '.join(row['foreign_script']) or '—'} | {row['chars']} |")
    lines.append("")
    for mode, row in results.items():
        lines.extend([
            f"### {mode}",
            "",
            f"- Retrieval query: `{row['retrieval_query']}`",
            f"- Retrieved ids: {', '.join(row['retrieved_chunk_ids']) or '—'}",
            f"- Matched mechanisms: "
            f"{', '.join(row['mech_matched']) or '—'}",
            "",
            row["text"],
            "",
        ])
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
