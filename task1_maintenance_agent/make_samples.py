"""Regenerate sample outputs: `python make_samples.py` (add --offline to skip the LLM)."""
import json
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from maintenance_agent.__main__ import build_agent

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

offline = "--offline" in sys.argv or not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
mode = "offline" if offline else "llm"

with tempfile.TemporaryDirectory() as tmp:  # fresh database, so history is reproducible
    agent = build_agent(str(Path(tmp) / "samples.db"), offline)
    lines = (HERE / "samples" / "inputs.txt").read_text(encoding="utf-8").splitlines()
    results = [agent.process(line).model_dump(mode="json") for line in lines if line.strip()]

target = HERE / "samples" / f"outputs_{mode}.json"
target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
failed = sum(r["fallback_reason"] is not None for r in results)
print(f"Wrote {len(results)} results to {target.name}" + (f"; WARNING: {failed} fell back to rules" if failed else ""))
