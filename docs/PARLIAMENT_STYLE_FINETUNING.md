# Style Fine-Tuning on the Parliamentary Corpus

This is a recipe, not a training run. The repository is CPU-only; run the
training on a GPU host after building the dataset with
`scripts/parliament_corpus.py`.

## What the data teaches

The corpus is split into two jobs:

1. **Style** — the per-author plain-text slices in
   `exports/style/<split>/<author_id>.txt`. Train only on the target author's
   file. This is domain/style adaptation, not a factual knowledge base.
2. **Debate behaviour** — `exports/sft/debate_sft.jsonl`, where the preceding
   debate is the prompt and the author's next turn is the target. Loss must be
   computed on the assistant turn only.

Facts are supplied at inference by RAG (`exports/rag/chunks.jsonl`). The model
must be instructed to ground claims in retrieved passages and to say when the
evidence is insufficient.

## Choosing an author

`exports/authors.jsonl` lists `author_id`, display name, turn counts, date
range and split counts. Filter by `author_id` or display name:

```bash
python scripts/parliament_corpus.py export \
  --speaker "Ευκλείδης Τσακαλώτος" \
  --formats style,sft,rag
```

Authors with fewer than 5 substantive turns are not given a style file by
default; inspect `authors.jsonl` before training on a small slice.

## LoRA recipe

Starting point for a 3B–8B Greek-capable model:

| Parameter | Value |
|---|---|
| LoRA rank / alpha / dropout | 32 / 64 / 0.05 |
| Target modules | all linear layers |
| Learning rate | 1e-4 cosine, warmup 3% |
| Epochs | 2 (style), 1–2 (SFT) |
| Precision | bf16 |
| Max sequence length | 4096 |
| Effective batch size | 16–32 |
| Gradient checkpointing | on |
| Packing | off, or generation-mask-preserving packing only |

For pure style adaptation, the plain-text slice can be packed into 4k-token
blocks; keep the author's own turns together. For SFT, do not pack across
examples unless the trainer preserves the assistant-generation mask.

## Loss masking

The SFT JSONL has exactly one assistant message per example. Use one of:

- TRL `SFTTrainer(..., assistant_only_loss=True)` with a chat template that
  marks the assistant span as generation;
- `DataCollatorForCompletionOnlyLM(response_template=...)`;
- Unsloth `train_on_responses_only(...)`;
- manual masking: tokenize the prompt with `add_generation_prompt=True`, then
  set `labels = [-100] * prompt_len + target_ids + [eos_id]`.

Never compute loss on the system or user prompt. Never truncate the target;
truncate the context from the oldest turn instead. Append EOS to the target.

## RAG grounding

1. Convert the RAG export to the ingestion input:
   `python scripts/rag_ingest.py --file exports/rag/memory_chunks.json`
   (the JSON array is accepted directly).
2. At inference, retrieve passages for the current topic and inject them into
   the system/user prompt.
3. Require citations to the retrieved `chunk_id` and instruct the model not to
   answer factual questions when retrieval returns nothing relevant.
4. Evaluate factuality with retrieval on and off. The style adapter should not
   be expected to improve factual accuracy on its own.

## Evaluation

- **Held-out perplexity** on the author's test split.
- **Authorship/style classifier**: train a small classifier on the author's
  train turns; measure how often held-out generations are attributed to the
  author. Compare against the base model.
- **Human review** of 30–50 generations for style, coherence and grounding.
- **Leakage check**: the exporter reports session overlap and long-text
  overlap across splits. A non-zero session overlap is a dataset bug; a few
  cross-split long texts are reported for review.

## Ethics and disclosure

- Outputs are **simulated**; the system prompt must say so and generated text
  shown to users should carry a simulation label.
- Do not present generated statements as the real person's positions.
- The corpus is public parliamentary record, but redistribution terms must be
  verified with the Hellenic Parliament before publishing raw or derived data.
- Keep the dataset card with any redistributed subset.
