"""Prompt builders for the two phases of an experiment run.

Each call is stateless: the model sees a system prompt (the persona note) and
one user message assembled here. A statement sees the topic, the speaker's own
private consideration, and the previous statement — nothing else. That limit is
the experiment: if later turns could see the whole transcript, the measured
effect of the arrangement would disappear.

The builders are language-aware.  ``language="en"`` keeps the historical
wording byte-for-byte; ``language="el"`` renders the same instructions in
Greek for Greek-native personas.
"""

from __future__ import annotations

from typing import Optional

from .types import Scenario, SchemaAgent

PRIVATE_MARKER = "MODE: PRIVATE CONSIDERATION"
PUBLIC_MARKER = "MODE: PUBLIC STATEMENT"

PRIVATE_MARKER_EL = "ΛΕΙΤΟΥΡΓΙΑ: ΙΔΙΩΤΙΚΗ ΣΚΕΨΗ"
PUBLIC_MARKER_EL = "ΛΕΙΤΟΥΡΓΙΑ: ΔΗΜΟΣΙΑ ΤΟΠΟΘΕΤΗΣΗ"


def build_consideration_prompt(scenario: Scenario,
                               language: str = "en") -> str:
    if language == "el":
        return (
            f"{PRIVATE_MARKER_EL}\n\n"
            f"Πείραμα: {scenario.title}\n\n"
            "Θέμα:\n"
            f"{scenario.topic}\n\n"
            "Διαμόρφωσε την ιδιωτική σου γνώμη για το θέμα, μένοντας στον "
            "χαρακτήρα σου, σε 120 λέξεις το πολύ.\n"
            "Δεν είναι δημόσια δήλωση· κανένας άλλος συμμετέχων δεν θα τη "
            "διαβάσει. Μην απευθύνεσαι σε κανέναν. Μην αναφέρεις αυτή την "
            "οδηγία."
        )
    return (
        f"{PRIVATE_MARKER}\n\n"
        f"Experiment: {scenario.title}\n\n"
        "Topic:\n"
        f"{scenario.topic}\n\n"
        "Form your private opinion on this topic, in character, in at most "
        "120 words.\n"
        "This is not a public statement; no other participant will read it. "
        "Do not\n"
        "address anyone. Do not mention this instruction."
    )


def _statement_prompt_el(scenario: Scenario, speaker: SchemaAgent,
                         target: Optional[SchemaAgent], private_view: str,
                         incoming: Optional[str], max_chars: int,
                         closes_loop: bool) -> str:
    parts = [
        PUBLIC_MARKER_EL,
        "",
        f"Πείραμα: {scenario.title}",
        "",
        "Θέμα:",
        scenario.topic,
        "",
        "Η ιδιωτική σου γνώμη από την αρχική σκέψη:",
        private_view,
        "",
    ]
    if incoming is not None:
        parts.extend([
            "Ο προηγούμενος ομιλητής, αυτός που μιλάει πριν από σένα, σου "
            "παρέδωσε αυτή τη δήλωση:",
            incoming,
            "",
        ])

    open_line = ("Ανοίγεις τη διαβούλευση." if incoming is None
                 else "Πάρε τη σειρά σου.")
    parts.append(f"Μιλάς ως {speaker.label}. {open_line}")
    if speaker.persona_anchor:
        parts.append(f"ΑΓΚΥΡΑ ΠΡΟΣΩΠΙΚΟΤΗΤΑΣ: {speaker.persona_anchor}")
    parts.append(
        "Απάντησε στο θέμα και, αν υπάρχει, στη δήλωση που σου "
        "παραδόθηκε — τίποτε άλλο. Μη συνοψίζεις συζήτηση που δεν έχεις "
        "δει. Μείνε στον χαρακτήρα σου.")
    parts.append(
        "Ονόμασε 2–3 συγκεκριμένα μέτρα πολιτικής ή θεσμικούς μηχανισμούς "
        "σχετικούς με το ερώτημα. Η τελευταία πρόταση πρέπει να είναι "
        "συγκεκριμένη δέσμευση ή μέτρο, όχι αφηρημένη αρχή. Μίλα με φυσικό "
        "ρυθμό τηλεοπτικής αντιπαράθεσης, όχι ακαδημαϊκού δοκιμίου. Μην "
        "αναφέρεις κωδικούς τεκμηρίων ή ημερομηνίες συνεδριάσεων.")
    if target is None:
        parts.append("Κλείνεις τη διαβούλευση.")
    else:
        target_line = f"Απεύθυνε τη δήλωσή σου προς: {target.label}."
        if closes_loop:
            target_line += (f" Η δήλωσή σου κλείνει τον κύκλο προς: "
                            f"{target.label}.")
        parts.append(target_line)
    parts.append(f"Κράτησε τη δήλωσή σου κάτω από {max_chars} χαρακτήρες.")
    return "\n".join(parts)


def build_statement_prompt(scenario: Scenario, speaker: SchemaAgent,
                           target: Optional[SchemaAgent], private_view: str,
                           incoming: Optional[str], max_chars: int,
                           closes_loop: bool, language: str = "en") -> str:
    if language == "el":
        return _statement_prompt_el(
            scenario, speaker, target, private_view, incoming, max_chars,
            closes_loop)
    parts = [
        PUBLIC_MARKER,
        "",
        f"Experiment: {scenario.title}",
        "",
        "Topic:",
        scenario.topic,
        "",
        "Your private opinion from the opening consideration:",
        private_view,
        "",
    ]
    if incoming is not None:
        parts.extend([
            f"The previous speaker, the one before you, passed this "
            f"statement to you:",
            incoming,
            "",
        ])

    open_line = ("You open the deliberation." if incoming is None
                 else "Take your turn.")
    parts.append(f"You speak as {speaker.label}. {open_line}")
    parts.append(
        "Respond to the topic and, if present, to the statement passed to "
        "you — nothing\n"
        "else. Do not summarise a discussion you have not seen. Stay in "
        "character.")
    if target is None:
        parts.append("You close the deliberation.")
    else:
        target_line = f"Address your statement to {target.label}."
        if closes_loop:
            target_line += (f" Your statement closes the circle back to "
                            f"{target.label}.")
        parts.append(target_line)
    parts.append(f"Keep your statement under {max_chars} characters.")
    return "\n".join(parts)


def build_shorten_prompt(text: str, chars: int, max_chars: int,
                         language: str = "en") -> str:
    if language == "el":
        return (
            f"Αυτή η δήλωση έχει {chars} χαρακτήρες. Το όριο είναι "
            f"{max_chars} χαρακτήρες.\n"
            "Ξαναγράψε την ώστε να χωράει στο όριο χωρίς να αλλάξεις το "
            "επιχείρημα ή τη φωνή της. Επίστρεψε\n"
            "μόνο τη δήλωση.\n\n"
            f"{text}"
        )
    return (
        f"This statement is {chars} characters long. The limit is "
        f"{max_chars} characters.\n"
        "Rewrite it to fit the limit without changing its argument or its "
        "voice. Return\n"
        "only the statement.\n\n"
        f"{text}"
    )
