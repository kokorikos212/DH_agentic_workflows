"""Ingestion — corpus acquisition, staging, and the job system around it.

The path a source takes into the studio:

1. :mod:`.service` — accepts a source (upload, URL, or existing sandbox file),
   normalizes it, and runs whichever pipeline it needs: metadata resolution
   and download through yt-media-pipeline, transcription through
   ``core.audio``, and — when the corpus is meant for the graph canvas — the
   handoff to :mod:`talos_src.core.discourse_graph`.
2. :mod:`.jobs` — the job registry. Ingestion is long-running and failure-prone
   (network, ASR, rate limits), so every request becomes a tracked job whose
   state the frontend polls rather than a request that blocks until timeout.
3. :mod:`.persistence` — the durable record: what was ingested, where it landed
   in the sandbox, and which job produced it.

Staging is the contract that makes the rest work: nothing is promoted into
``documents/`` until it has been written, verified, and recorded, which is why
the frontend's "Load from Sandbox" list and the graph canvas can trust what
they read.
"""
