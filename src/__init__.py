"""Talos Discourse Studio backend package (loaded as ``talos_src``).

Everything the studio's server-side code does lives under this package, in
three layers:

* :mod:`~talos_src.routers` — the HTTP surface. FastAPI routers, one module
  per concern (``auth``, ``ingest``, ``discourse``, ``terminal``, ``agent``),
  each keeping the HTTP contract and delegating the work.
* :mod:`~talos_src.core` — the domain. ``discourse_graph`` (RDF synthesis,
  invariants, rendering, metrics), ``ingestion`` (acquisition, staging, jobs)
  and ``agent`` (the tool-calling loop). Engine-independent: it reaches
  Digital_Humanities and yt-media-pipeline through their published modules.
* :mod:`~talos_src.paths` — where the vendored engines are (``engines/``, see
  ``docs/VENDORED.md``), and the one function that binds them onto ``sys.path``
  and names this repository as the data owner.

Anything importing this package must use the ``talos_src`` name, never
``src``: the name ``src`` on ``sys.path`` belongs to Digital_Humanities, and
this package is loaded under the alias by ``app.py``. ``tests/conftest.py``
and each script under ``scripts/`` repeat that bootstrap for the same reason.
"""
