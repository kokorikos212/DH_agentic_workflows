"""Persona memory: local retrieval over stored stances (RAG, Phase A).

The package is import-light on purpose: it must be importable from the
FastAPI app and from scripts without loading torch, LlamaIndex or Qdrant.
Nothing here talks to a provider; embeddings and the vector store are local.
"""
