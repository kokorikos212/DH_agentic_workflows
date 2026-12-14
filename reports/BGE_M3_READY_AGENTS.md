# bge-m3-ready agents

Generated: 2026-11-26

These are the three personas with a live 1024-d `BAAI/bge-m3` store under the
current `.env` configuration (`persona_memory`).

| Agent | Store points | Source chunks | Dossier | Vector + anchor | Curated tier |
| --- | ---: | ---: | --- | --- | --- |
| `athanasios_pafilis_agent` — Athanasios Pafilis | 5,543 | 2,574 | yes | yes | curated |
| `nikitas_kaklamanis_agent` — Nikitas Kaklamanis | 4,526 | 2,759 | yes | yes | curated |
| `georgios_georgantas_agent` — Georgios Georgantas | 5,525 | 2,857 | yes | **no** | not in complete set |

All three are bound in the `assembly_deliberation` project vault at:

`04_Workflows/parliamentary_deliberation/storage/<agent_id>.md`

## Inspection URLs

Open the Studio at <http://127.0.0.1:7860> and use the parliamentary
deliberation workspace. All three cards are in
`04_Workflows/parliamentary_deliberation/storage/top20_personas.canvas`.

## Notes

- **Cutover note (2026-11-26):** the live Studio is temporarily back on
  Granite while the staged top-20 bge-m3 cutover runs. The three bge-m3 stores
  are parked under
  `data/parliament_corpus/personas/rag/bge_m3/live_hold_20261126/`; they are
  restored to the live paths during the cutover swap. Until then these cards
  answer from their restored Granite stores.
- Pafilis and Kaklamanis are in the 96-person curated tier and are already
  indexed, so the 96 rebuild will skip them.
- Georgantas has a working bge-m3 archive but no mined `style_vector` or
  `persona_anchor`; his canonical note still carries the legacy static prompt.
  He is therefore not in the complete/curated registry. His store is left
  untouched by the 96 rebuild because he is not on that selection list.
- The old Studio process was holding Qdrant locks across the whole library
  after a stalled agent scan; it was stopped. The current Studio process is
  the one listening on port 7860.
