# Assumptions, trade-offs and production improvements

## Assumptions

- Complaints and documents are in English.
- One complaint describes one problem on at most one machine.
- A command line interface is enough; the brief does not ask for a web API or UI.
- The sample documents are written for this exercise and are not real maintenance guidance.
- Safety hazards and repeat faults justify High priority. A real plant would set these rules with its maintenance team.

## Trade-offs

| Decision | Benefit | Cost |
|---|---|---|
| Plain Python instead of an agent or RAG framework | Every step is visible and testable | More code written by hand |
| Gemini Flash-Lite | Low cost and latency | Weaker reasoning than larger models |
| SQLite | No server to set up | Limited concurrent writes |
| Embedded Chroma | No server to set up | Single process, small scale |
| Hard safety policies on top of the model | Predictable, auditable escalation | Keyword lists need upkeep and can over-escalate |
| Offline fallback | Runs and tests without a key | A second code path, much less capable |
| Fail closed in RAG, fall back in the agent | An unverified answer is withheld, a complaint is never lost | The user may get no answer during an outage |
| Full re-index on ingest | Simple, no stale chunks | Slow for large corpora |

## Not verified

The automated tests use stand-ins for the Gemini API. Quality of LLM classification and answers has not been measured, and the similarity threshold for Gemini embeddings (`RAG_MIN_SCORE`) has not been calibrated.

## Improvements for production

- **Evaluation**: a labelled set of complaints and questions, with accuracy, retrieval recall and faithfulness checked in CI.
- **Storage**: PostgreSQL with migrations; pgvector or a managed vector database.
- **Service**: a REST API with authentication, rate limits and request size limits.
- **Reliability**: retries with backoff, a queue for complaints, idempotency keys so a resent complaint is not counted twice.
- **Retrieval**: hybrid keyword and vector search, a reranker, PDF ingestion, incremental indexing.
- **Observability**: structured logs, traces, token and cost tracking, prompt versioning.
- **Data protection**: redact personal data before it reaches the model or logs; set a log retention period. Google's free tier may use submitted content to improve its products, so use a paid tier for real plant data.
- **Human in the loop**: a review queue for flagged tickets, with corrections fed back into the evaluation set.
