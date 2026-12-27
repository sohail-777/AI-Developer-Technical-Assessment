# Task 4: Retrieval-Based AI Assistant

Setup is in the [top-level README](../README.md).

## Run

```bash
python -m rag ingest                 # chunk, embed, index into Chroma
python -m rag ask "How often should conveyor gearbox oil be changed?"
python -m rag ask                    # interactive
python -m rag ask --json "..."       # full record with retrieved chunks
python make_samples.py               # regenerate sample outputs
```

Add `--offline` to `ingest` and `ask` to make no API calls. Each mode has its own index, so ingest in the mode you will ask in.

## Flow

```
documents -> heading-aware chunks -> embeddings -> Chroma (cosine)
question  -> embed -> top 4 -> drop low scores -> LLM -> citation check -> answer + log
```

## Requirements covered

| Requirement | Where |
|---|---|
| Maintenance documents | `data/docs/` (self-written, illustrative) |
| Chunking | `rag/chunker.py` |
| Embeddings | `rag/embeddings.py` |
| Vector database | `rag/store.py` (Chroma, persisted) |
| Retrieval | `VectorStore.search` |
| Grounded LLM answer | `rag/generator.py`, `rag/assistant.py` |
| Show and log retrieved chunks | printed by the CLI, appended to `logs/queries.jsonl` |

## Sample (offline mode)

```
Question: How often should conveyor gearbox oil be changed?
Retrieved chunks:
  [used   ] conveyor_maintenance#2 ...
Answer: ... change the gearbox oil every 8,000 running hours or once a year, whichever comes first. ...
Citations: conveyor_maintenance#2
```

`What is the warranty period for the pump?` returns: `I don't know: the knowledge base does not cover this question.`

**Offline limit:** offline mode matches words, not meaning. A question that reuses most of a section's words but asks something the section does not say (for example "What is the price of a pump bearing?") gets that section quoted back. Judging whether the text really answers the question needs the LLM mode.

## How answers are kept grounded

1. Chunks below a similarity threshold are dropped, and if none remain the model is not called. In Gemini mode the default (`RAG_MIN_SCORE=0.3`) is not calibrated: in a live run unrelated chunks still scored about 0.66, against 0.83 for the right one. There, grounding relies on steps 2 and 3.
2. The prompt allows only facts from the supplied chunks and requires citations.
3. Code rejects any answer that cites nothing, or cites a chunk that was not retrieved.
4. If generation fails, no answer is invented. The retrieved chunks are still shown.

These reduce hallucination but cannot prove that every sentence is supported by the cited chunk. A production system should also check that with an evaluation set.

## Chunking

Each `##` section is one chunk. Sections over 120 words are split at sentence boundaries with one sentence of overlap. The document and section titles are included in the embedded text.

## Your own documents

Put `.md` or `.txt` files in `data/docs/` and run `ingest` again.