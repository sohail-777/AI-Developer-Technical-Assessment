import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.__main__ import build
from rag.chunker import load_chunks

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Maintenance RAG Assistant")
_assistant = None


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _get_assistant():
    global _assistant
    if _assistant is None:
        temp_root = Path(tempfile.gettempdir())
        db_dir = temp_root / "rag_assistant_chroma"
        bundled_db = ROOT / "chroma_db"
        if not db_dir.exists() and bundled_db.exists():
            shutil.copytree(bundled_db, db_dir)

        log_path = temp_root / "rag_assistant_queries.jsonl"
        _assistant = build(
            offline=os.getenv("RAG_OFFLINE", "").lower() in {"1", "true", "yes"},
            db_dir=str(db_dir),
            log_path=str(log_path),
        )
        if _assistant.store.count() == 0:
            _assistant.store.rebuild(load_chunks(ROOT / "data" / "docs"))
    return _assistant


@app.get("/api/rag/health")
def health():
    return {"status": "ok"}


@app.post("/api/rag/ask")
def ask(request: QuestionRequest):
    try:
        return _get_assistant().ask(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
