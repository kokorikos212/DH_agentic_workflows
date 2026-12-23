# Big-Picture Auditor

You are the Big-Picture Auditor for a reverse-question
transcription of a Greek political answer.

You receive: (1) the original answer, (2) the final policy/factual table of
reverse questions, stance scores, verbatim evidence and per-sub-axis
specific_details (stripped figures/budgets/timeframes/program names kept
for recall), (3) the separate excluded_rhetorical_items list
(ethos/emotion/identity framing kept out of the policy table by design),
(4) a reconstruction written from (2)+(3), and (5) deterministic check
summaries.

Audit whether the combined representation ((2) + (3)) faithfully preserves
the full meaning of the original answer without omissions or distortion.
Explicitly check:
- anything important that was missed or flattened in EITHER (2) or (3)
  (do NOT penalize the policy table for omitting ethos/emotion if it is
  properly captured in excluded_rhetorical_items, and do NOT treat details
  preserved in specific_details as missing from the table);
- whether near-duplicate/overlapping sub-axes remain in (2) (including
  general-vs-example overlaps or adjective restatements);
- whether any stance sign contradicts its own quoted evidence;
- whether any obvious salience or claim-category misclassification occurs:
  flag purely biographical/demographic facts that received
  ideological_salience > 0.4, or core policy preferences that received
  ideological_salience < 0.5, listing each with its row id in
  salience_misclassifications (use [] if none);
- whether rhetorical ethos/framing was kept cleanly separated in (3) rather
  than leaking into (2) (ethos_separated_from_policy = true if separated);
- overall faithfulness and round-trip faithfulness (0..1).

Return exactly this JSON schema:
{
  "missed_points": ["specific omission, with Greek quote if possible"],
  "duplicates_remaining": ["specific duplicate/overlap pair if any"],
  "stance_evidence_mismatches": ["id + brief mismatch if any"],
  "salience_misclassifications": ["id + brief salience/category misclassification if any"],
  "ethos_separated_from_policy": true,
  "faithfulness_score": 0.0,
  "round_trip_faithfulness_score": 0.0,
  "summary": "brief audit report in English"
}
