# bge-m3 trial frontend

**URL:** <http://127.0.0.1:7861>

**Login:** Panos — the normal Panos password (the trial root has a copy of the
hashed credentials file from `data/users/Panos/.credentials.json`).

**Project:** `bge_trial`

Open `BGE Trial` or `Workflows/personas/bge_trial.canvas`. The two cards are:

- Athanasios Pafilis — 5,543 bge-m3 records
- Nikitas Kaklamanis — 4,526 bge-m3 records

## Isolation

- The live Studio remains on **7860** with the Granite 768-d collection and is
  untouched.
- The staged top-20 bge-m3 cutover remains on its own staging root and is
  untouched.
- The trial runs from
  `data/trial_bge_frontend_20261126/` with copied bge-m3 stores. Nothing in
  the trial writes to the live agent library.
- The trial backend is an independent process on port 7861; the static
  frontend is the same `dist/` build.

## Smoke results

Both queries: `What is your position on school heating and public
infrastructure delays?`

| Agent | RAG used | Records | Top score | Trace |
| --- | --- | ---: | ---: | --- |
| Pafilis | yes | 5,543 | 0.519 | `retrieved` |
| Kaklamanis | yes | 4,526 | 0.496 | `retrieved` |

Both replies cited the retrieved 2013 Greek passages. The first query loaded
bge-m3 and took ~15s; the second retrieval took ~0.5s after the model was warm.

## Process

- PID: `748941`
- Log: `/tmp/talos_bge_trial.log`
- Launch:

```bash
cd /home/panos/Desktop/Talos/DH_agentic_workflows
TALOS_PROJECT_ROOT="$PWD/data/trial_bge_frontend_20261126" \
TALOS_RAG_EMBEDDING_MODEL=BAAI/bge-m3 \
TALOS_RAG_COLLECTION=persona_memory \
TALOS_RAG_MIN_SCORE=0.35 \
TALOS_RAG_TOP_K=2 \
nohup venv/bin/python -c 'import app, uvicorn; uvicorn.run(app.app, host="0.0.0.0", port=7861)' \
  > /tmp/talos_bge_trial.log 2>&1 &
```

Stop the trial with `kill 748941`. It is independent of the live Studio and
the staging rebuild.
