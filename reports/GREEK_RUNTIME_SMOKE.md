# Greek-native runtime smoke — Round 1 economy, six leaders

**Final run:** `e807a1936c0b` (temporary Cutoff Studio on port 7863, new code,
`TALOS_PROJECT_ROOT=data/temporal_cutoff_20230509`)
**Scenario:** `EXPERIMENTS/Senarios/01-oikonomia-anaptyxi-apascholisi.md`
**Schema:** `EXPERIMENTS/Schemas/baseline_debate_2023.canvas`
**Model:** `QuantTrio/Qwen3.6-35B-A3B-AWQ` via the lab Qwen profile
**Result:** `complete` · 6 statements · 12 turn calls (17 provider calls
including 5 guard retries) · 43.0 s · 33,159 tokens · no run warnings

## Checks

| Check | Result |
|---|---|
| Greek share of public statements | **1.0000** for all six |
| Foreign-script words in statements | **none** (Latin, Latin Extended, CJK, Cyrillic) |
| `[grpar-…]` / `[epar-…]` in statements | **none** |
| RAG consulted per statement | **6/6 `used=true`**, 2 chunks each |
| Chunk ids retained in telemetry | yes (2 ids per turn) |
| Bleed guard | statements retried on turns 2, 4, 5; considerations on turns 3, 5; accepted text was clean |
| Pairwise lexical distinctness (content-word Jaccard) | min 0.049 · mean 0.075 · max 0.125 |

The guard firing on three of six turns is the expected path, not a failure:
the first sample contained a foreign-script token, the `seed + 1` retry
returned fully Greek text, and the transcript kept the clean retry.

## Guard evolution (two earlier passes)

- Pass 1 (`395268a5b726`): 99.4–100% Greek, but one statement contained the
  Hungarian word **“jövő”**. The ASCII-only `[a-z]` guard did not see it.
- Pass 2 (`f4e3bf799079`): Latin Extended was covered, but one statement
  contained the CJK token **“最后的资源”**; the Latin-only guard did not see it.
- Pass 3 (`e807a1936c0b`): the guard now matches any non-Greek word while
  allowing uppercase Latin acronyms; all six statements are clean.

This is why the runtime guard is **foreign-script**, not just foreign-Latin:
a multilingual Qwen sample can bleed any script.

## Voices (opening lines)

- **Μητσοτάκης:** «Η λύση δεν βρίσκεται σε παροχές που υπονομεύουν τη δημοσιονομική ισορροπία…»
- **Τσίπρας:** «Η δομική μείωση φόρων, χωρίς ριζική αναδιανομή εισοδήματος…»
- **Ανδρουλάκης:** «Δημήτρη, η λογική της κατάργησης των κανόνων…»
- **Κουτσούμπας:** «Κυριάκο, η “πράσινη μετάβαση” πρόσχημα είναι για νέες θυσίες…»
- **Βελόπουλος:** «Γιάνη, η “δικαιοσύνη” σου είναι οικονομική αυτοκτονία…»
- **Βαρουφάκης:** «Η “αυτοκτονία” που φαντάζεστε είναι η μόνη έξοδος από τη δουλοπαροικία…»

Each speaker stays in character, uses the retrieved pre-cutoff record as
analogy rather than as a subject switch, and addresses the next leader in the
pass chain.

## Artifacts

- NDJSON stream: `logs/greek_smoke_7863_v3.ndjson`
- Run log (vault): `EXPERIMENTS/Logs/log(01-oikonomia-anaptyxi-apascholisi-baseline_debate_2023-e807a1936c0b).md`
- Earlier passes: `logs/greek_smoke_7863.ndjson`, `logs/greek_smoke_7863_v2.ndjson`

The run was served by a temporary instance on port 7863 so the pre-existing
7862 process was not interrupted. Restart 7862 to load the new runtime there.
