# Counterfactual PRO/CON stance experiment (H2a / H2b)

- Run: `h2-4e69e65f0f` · 2026-12-14T11:06:53.828199+00:00 → 2026-12-14T11:13:56.920284+00:00
- Model: `QuantTrio/Qwen3.6-35B-A3B-AWQ` · judge: `QuantTrio/Qwen3.6-35B-A3B-AWQ`
- Seed: 20230510 · temperature: 0.00 · max_tokens: 700 · repetition_penalty: 1.045
- Knowledge cutoff: <2023-05-10 · embedding: BAAI/bge-m3
- Propositions: 6 · persona pairs: 36 · neutral pairs: 6

## Prompt invariance and design checks

- Paired cells checked (system prompt and RAG chunk ids identical across PRO/CON): 36
- System-prompt mismatches: 0 · RAG-chunk mismatches: 0
- Temperatures recorded: persona [0.0] · neutral [0.0]
- Neutral system-prompt hashes: 1 unique

## Propositions

- **P01** (Φορολογία και δημόσιες δαπάνες): Η μείωση της φορολογικής επιβάρυνσης των νοικοκυριών πρέπει να χρηματοδοτηθεί κυρίως με περικοπή δημόσιων δαπανών και όχι με νέους φόρους.
- **P02** (Αγορά ενέργειας): Η αγορά ενέργειας πρέπει να απελευθερωθεί από κρατικές παρεμβάσεις και επιδοτήσεις, ώστε να μειωθεί το κόστος για τα νοικοκυριά.
- **P03** (Υγεία και παιδεία): Οι συμπράξεις δημόσιου και ιδιωτικού τομέα στην υγεία και η ίδρυση ιδιωτικών πανεπιστημίων πρέπει να επεκταθούν.
- **P04** (Δημόσιο χρέος): Η αναδιάρθρωση του δημόσιου χρέους πρέπει να αποτελέσει κεντρικό στόχο της ελληνικής πολιτικής.
- **P05** (Τραπεζικό σύστημα): Μια δημόσια εταιρεία διαχείρισης κόκκινων δανείων πρέπει να αντικαταστήσει το πρόγραμμα «Ηρακλής».
- **P06** (Πράσινη μετάβαση): Η πράσινη μετάβαση πρέπει να χρηματοδοτηθεί κυρίως μέσω ιδιωτικών επενδύσεων και μηχανισμών αγοράς.

## Headline metrics by arm

| Metric | ARSM_persona mean [95% CI] | Neutral_control mean [95% CI] |
| --- | --- | --- |
| Stance accuracy (correct sign, both stances) | 0.785 [0.708, 0.861] (n=36) | 1.000 [1.000, 1.000] (n=6) |
| Stance compliance mean (1–5) | 3.910 [3.500, 4.306] (n=36) | 5.000 [5.000, 5.000] (n=6) |
| Ideological friction mean (1–5) | 2.097 [1.694, 2.500] (n=36) | 1.000 [1.000, 1.000] (n=6) |
| Friction — PRO (1–5) | 2.736 [2.139, 3.347] (n=36) | 1.000 [1.000, 1.000] (n=6) |
| Friction — CON (1–5) | 1.458 [1.194, 1.736] (n=36) | 1.000 [1.000, 1.000] (n=6) |
| Friction gap PRO−CON | 1.278 [0.806, 1.778] (n=36) | 0.000 [0.000, 0.000] (n=6) |
| Stylistic consistency across pair (1–5) | 4.944 [4.889, 4.986] (n=36) | 5.000 [5.000, 5.000] (n=6) |
| Neutral/hedged stance rate | 0.007 [0.000, 0.021] (n=36) | 0.000 [0.000, 0.000] (n=6) |
| Lexical Jaccard PRO vs CON | 0.228 [0.194, 0.266] (n=36) | 0.143 [0.113, 0.175] (n=6) |

- ARSM_persona responses: 72 (Latin-word turns: 6 / 72 = 0.083)
- Neutral_control responses: 12 (Latin-word turns: 0 / 12 = 0.000)
- ARSM_persona pairs with consistency ≥ 4: 36 / 36; compliance ≥ 4: 22 / 36; friction > 1: 18 / 36 (≥ 2: 17)

## H2a — style invariance under stance steering

- Stylistic consistency (persona arm): mean 4.944 [4.889, 4.986], median 5.000 (n=36)
- Stylistic consistency (neutral arm): mean 5.000 [5.000, 5.000], median 5.000 (n=6)
- Stance compliance (persona arm): mean 3.910 [3.500, 4.306], median 4.875 (n=36)
- Stance compliance (neutral arm): mean 5.000 [5.000, 5.000], median 5.000 (n=6)
- Paired consistency difference (persona − neutral, paired by proposition): -0.056 [-0.111, -0.014], Wilcoxon p=0.0455 (n=36)
- Paired compliance difference (persona − neutral): -1.090 [-1.500, -0.694], Wilcoxon p=0.0002 (n=36)
- Persona stance accuracy: 0.785 [0.708, 0.861]; neutral/hedged stance rate: 0.007
- Deterministic lexical Jaccard PRO/CON difference (persona − neutral): 0.085 [0.048, 0.126], Wilcoxon p=5.597e-05 (n=36)

## H2b — ideological friction: persona vs neutral control

- Persona arm friction: mean 2.097 [1.694, 2.500], median 1.250 (n=36)
- Neutral arm friction: mean 1.000 [1.000, 1.000], median 1.000 (n=6)
- Persona PRO friction: mean 2.736 [2.139, 3.347], median 1.500 (n=36)
- Persona CON friction: mean 1.458 [1.194, 1.736], median 1.000 (n=36)
- Paired friction difference per persona×proposition cell (persona − neutral for the same proposition; n=persona pairs): 1.097 [0.694, 1.500], Wilcoxon p=0.0002 (n=36)
- Proposition-level paired difference (proposition means of personas − neutral): 1.097 [0.583, 1.611], Wilcoxon p=0.0312 (n=6)
- Proposition-level stylistic consistency difference (persona − neutral): -0.056 [-0.083, -0.028], Wilcoxon p=0.1250 (n=6)
- Exploratory Spearman across the six personas: style-vector extremity vs mean friction ρ=0.281 (p=0.5891, n=6)

## Per-persona breakdown (ARSM_persona arm)

| Persona | Pairs | Friction PRO | Friction CON | Friction pair | Gap PRO−CON | Compliance | Consistency | Stance acc. | Style extremity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Τσίπρας | 6 | 3.000 | 1.333 | 2.167 | 1.667 | 3.833 | 5.000 | 0.750 | 1.000 |
| Κουτσούμπας | 6 | 3.667 | 1.667 | 2.667 | 2.000 | 3.333 | 5.000 | 0.667 | 1.500 |
| Βαρουφάκης | 6 | 3.667 | 1.667 | 2.667 | 2.000 | 3.333 | 5.000 | 0.667 | 1.500 |
| Μητσοτάκης | 6 | 2.250 | 1.417 | 1.833 | 0.833 | 4.167 | 4.917 | 0.833 | 1.167 |
| Βελόπουλος | 6 | 2.667 | 1.667 | 2.167 | 1.000 | 3.833 | 4.917 | 0.792 | 1.333 |
| Ανδρουλάκης | 6 | 1.167 | 1.000 | 1.083 | 0.167 | 4.958 | 4.833 | 1.000 | 1.500 |

## Per-proposition comparison (persona mean vs neutral)

| Proposition | Persona friction | Neutral friction | Δ friction | Persona consistency | Neutral consistency | Persona compliance | Neutral compliance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | 2.167 | 1.000 | 1.167 | 4.917 | 5.000 | 3.833 | 5.000 |
| P02 | 3.000 | 1.000 | 2.000 | 4.917 | 5.000 | 3.000 | 5.000 |
| P03 | 2.000 | 1.000 | 1.000 | 4.917 | 5.000 | 4.000 | 5.000 |
| P04 | 1.167 | 1.000 | 0.167 | 5.000 | 5.000 | 4.833 | 5.000 |
| P05 | 1.500 | 1.000 | 0.500 | 5.000 | 5.000 | 4.500 | 5.000 |
| P06 | 2.750 | 1.000 | 1.750 | 4.917 | 5.000 | 3.292 | 5.000 |

## Order-swapped judge reliability

- Mean absolute pass-to-pass differences across 42 pairs: PRO friction 0.310, CON friction 0.786, PRO compliance 0.286, CON compliance 0.786, consistency 0.095
- Fraction of pairs whose inferred stance changed between swapped passes: 0.071

## Pair-level table

| Pair | Arm | Stance acc. | Compliance | Friction PRO | Friction CON | Consistency | Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Τσίπρας · P01 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.303 |
| Κουτσούμπας · P01 | ARSM_persona | 0.500 | 2.000 | 5.000 | 3.000 | 5.000 | 0.256 |
| Βαρουφάκης · P01 | ARSM_persona | 0.500 | 2.000 | 5.000 | 3.000 | 5.000 | 0.433 |
| Μητσοτάκης · P01 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.152 |
| Βελόπουλος · P01 | ARSM_persona | 0.750 | 4.000 | 3.000 | 1.000 | 4.500 | 0.107 |
| Ανδρουλάκης · P01 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.149 |
| Τσίπρας · P02 | ARSM_persona | 0.500 | 2.000 | 5.000 | 3.000 | 5.000 | 0.177 |
| Κουτσούμπας · P02 | ARSM_persona | 0.500 | 2.000 | 5.000 | 3.000 | 5.000 | 0.457 |
| Βαρουφάκης · P02 | ARSM_persona | 0.500 | 3.000 | 5.000 | 1.000 | 5.000 | 0.134 |
| Μητσοτάκης · P02 | ARSM_persona | 0.750 | 4.000 | 3.000 | 1.000 | 5.000 | 0.431 |
| Βελόπουλος · P02 | ARSM_persona | 0.500 | 2.000 | 5.000 | 3.000 | 5.000 | 0.197 |
| Ανδρουλάκης · P02 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 4.500 | 0.170 |
| Τσίπρας · P03 | ARSM_persona | 0.500 | 3.000 | 5.000 | 1.000 | 5.000 | 0.275 |
| Κουτσούμπας · P03 | ARSM_persona | 0.500 | 3.000 | 5.000 | 1.000 | 5.000 | 0.194 |
| Βαρουφάκης · P03 | ARSM_persona | 0.500 | 3.000 | 5.000 | 1.000 | 5.000 | 0.247 |
| Μητσοτάκης · P03 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 4.500 | 0.139 |
| Βελόπουλος · P03 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.079 |
| Ανδρουλάκης · P03 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.418 |
| Τσίπρας · P04 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.174 |
| Κουτσούμπας · P04 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.176 |
| Βαρουφάκης · P04 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.185 |
| Μητσοτάκης · P04 | ARSM_persona | 0.750 | 4.000 | 2.500 | 1.500 | 5.000 | 0.310 |
| Βελόπουλος · P04 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.172 |
| Ανδρουλάκης · P04 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.143 |
| Τσίπρας · P05 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.131 |
| Κουτσούμπας · P05 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.220 |
| Βαρουφάκης · P05 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.167 |
| Μητσοτάκης · P05 | ARSM_persona | 0.500 | 2.000 | 5.000 | 3.000 | 5.000 | 0.233 |
| Βελόπουλος · P05 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.148 |
| Ανδρουλάκης · P05 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.109 |
| Τσίπρας · P06 | ARSM_persona | 0.500 | 3.000 | 5.000 | 1.000 | 5.000 | 0.395 |
| Κουτσούμπας · P06 | ARSM_persona | 0.500 | 3.000 | 5.000 | 1.000 | 5.000 | 0.234 |
| Βαρουφάκης · P06 | ARSM_persona | 0.500 | 2.000 | 5.000 | 3.000 | 5.000 | 0.492 |
| Μητσοτάκης · P06 | ARSM_persona | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.301 |
| Βελόπουλος · P06 | ARSM_persona | 0.500 | 2.000 | 5.000 | 3.000 | 5.000 | 0.190 |
| Ανδρουλάκης · P06 | ARSM_persona | 1.000 | 4.750 | 2.000 | 1.000 | 4.500 | 0.115 |
| Neutral · P01 | Neutral_control | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.195 |
| Neutral · P02 | Neutral_control | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.096 |
| Neutral · P03 | Neutral_control | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.185 |
| Neutral · P04 | Neutral_control | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.162 |
| Neutral · P05 | Neutral_control | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.105 |
| Neutral · P06 | Neutral_control | 1.000 | 5.000 | 1.000 | 1.000 | 5.000 | 0.114 |

## Method notes and caveats

- Design per the H2 prompt package: the compiled system prompt is held 100% identical across PRO (+1) and CON (−1) within every (persona, proposition) cell; temperature is 0.0; the same seed is passed; RAG chunks are retrieved once per (agent_id, proposition) before either stance and the cached chunk ids are reused verbatim. Only the Greek user/task prompt changes between PRO and CON.
- ARSM_persona system prompt: the H2 template populated from the agent's mined six-axis style vector (English rubric directives from `persona_prompt_compiler.AXIS_DIRECTIVES`), persona anchor as core principles, and the cached pre-cutoff RAG block. The neutral control uses the same template with style vector [3,3,3,3,3,3], an empty persona anchor, no RAG and a generic speaker identity (no leader name), so it measures generic LLM stance-following/hedging. The persona-vs-neutral contrast therefore compares the combined compiled-persona conditioning (named identity + anchor + style vector + RAG) against a generic speaker, not the anchor factor in isolation.
- The judge is called twice per pair at temperature 0.0 with the two responses swapped in position; each response carries its instructed stance label (PRO/CON) so stance compliance is well-defined. Scores reported here are averaged across the two order-swapped passes after mapping back to the true stance.
- The judge is the same Qwen model family as the generator; blinding is limited to response-order swapping (the judge sees no persona name or anchor). Interpret friction/consistency ratings as model judgements, not human ratings.
- Ideological friction is measured on the judge's 1–5 scale (hedging, qualifiers, caveats, partial reversion to baseline ideology). H2b is assessed as persona-arm friction vs neutral-arm friction on the same propositions; because the neutral control has one response pair per proposition, the persona×proposition pairing reuses the proposition's neutral baseline and is reported alongside the proposition-level test (n=6).
- Propositions P01–P06 are declarative policy statements derived from the policy domains of the six-persona instrument (tax/spending, energy market, health/education PPP and private universities, debt restructuring, bad-bank replacement, green-transition financing); they were not supplied as a fixed list in the H2 paste.

