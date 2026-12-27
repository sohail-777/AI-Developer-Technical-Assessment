"""Regenerate sample outputs: `python make_samples.py` (add --offline to skip the LLM)."""
import json
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from rag.__main__ import build
from rag.chunker import load_chunks

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

offline = "--offline" in sys.argv or not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
mode = "offline" if offline else "llm"

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    assistant = build(offline, str(Path(tmp) / "db"), str(Path(tmp) / "log.jsonl"))
    assistant.store.rebuild(load_chunks(HERE / "data" / "docs"))
    lines = (HERE / "samples" / "questions.txt").read_text(encoding="utf-8").splitlines()
    records = [assistant.ask(line) for line in lines if line.strip()]

target = HERE / "samples" / f"outputs_{mode}.json"
target.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
failed = sum(r["error"] is not None for r in records)
print(f"Wrote {len(records)} records to {target.name}" + (f"; WARNING: {failed} generation errors" if failed else ""))
