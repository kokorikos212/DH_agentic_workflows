"""The tool-calling agent — registry, base class, and the tools themselves.

A small, explicit alternative to a framework. :mod:`.base_tool` defines what a
tool is (a name, a description, a JSON parameter schema, and a ``run`` that
returns text); :mod:`.registry` holds the catalogue and the JSON-schema
projection the model is shown; :mod:`.tools` contains the implementations,
one module per domain:

* ``yt_tools`` — search, download and transcribe media (yt-media-pipeline);
* ``audio_tools`` — local audio inspection, transcription, diarization;
* ``db_tools`` — querying the ingested-media catalogue, and listing the
  project sandbox or the application source tree;
* ``files_tools`` — read-only file inspection of project artifacts and of the
  application code/docs that implement the tools.

Tools are registered explicitly in :mod:`.registry`, which builds the JSON
schema projection the model is shown. See :mod:`talos_src.routers.agent` for
the HTTP surface that drives the loop.
"""
