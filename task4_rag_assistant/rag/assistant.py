"""retrieve -> filter by similarity -> generate -> verify citations -> log."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from .generator import enforce_grounding, refusal
from .store import VectorStore

log = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 1000


class Assistant:
    def __init__(self, store: VectorStore, generator, log_path: str | Path = "logs/queries.jsonl", top_k: int = 4):
        self.store, self.generator, self.top_k = store, generator, top_k
        self.log_path = Path(log_path)

    def ask(self, question: str) -> dict:
        question = (question or "").strip()
        if not question:
            raise ValueError("question is empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question is longer than {MAX_QUESTION_CHARS} characters")

        threshold = self.store.embedder.min_score
        hits, used, error = [], [], None
        try:  # fail closed: never answer from a failed search or an unverified response
            hits = self.store.search(question, self.top_k)
            used = [h for h in hits if h.score >= threshold]
            # Nothing relevant: do not even call the model.
            answer = enforce_grounding(self.generator.generate(question, used), used) if used else refusal()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("could not answer: %s", error)
            answer = refusal()
            answer.answer = "The answer could not be generated. See the retrieved chunks and the error."

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question": question,
            **answer.model_dump(),
            "embedder": self.store.embedder.name,
            "generator": self.generator.name,
            "error": error,
            "retrieved": [
                {"id": h.chunk.id, "score": h.score, "used": h.score >= threshold,
                 "section": h.chunk.section, "text": h.chunk.text}
                for h in hits
            ],
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record
