"""Command line interface: `python -m rag ingest` then `python -m rag ask "..."`."""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .assistant import Assistant
from .chunker import load_chunks
from .embeddings import GeminiEmbedder, HashingEmbedder
from .generator import ExtractiveGenerator, GeminiGenerator
from .store import VectorStore

ROOT = Path(__file__).resolve().parent.parent


def build(offline: bool, db_dir: str, log_path: str) -> Assistant:
    if not offline and not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        print("No GEMINI_API_KEY found: offline mode (lexical search, extractive answers).", file=sys.stderr)
        offline = True
    if offline:
        embedder = HashingEmbedder()
        generator = ExtractiveGenerator(embedder._terms)
    else:
        embedder, generator = GeminiEmbedder(), GeminiGenerator()
    return Assistant(VectorStore(db_dir, embedder), generator, log_path)


def show(record: dict) -> None:
    print(f"\nQuestion: {record['question']}")
    print("Retrieved chunks:")
    for c in record["retrieved"]:
        mark = "used   " if c["used"] else "skipped"
        print(f"  [{mark}] {c['id']}  score={c['score']:.3f}  {c['section']}\n            {c['text'][:110]}...")
    if record["error"]:
        print(f"Error: {record['error']}")
    print(f"\nAnswer: {record['answer']}")
    print(f"Citations: {', '.join(record['citations']) or 'none'}")


def main(argv=None) -> int:
    load_dotenv(Path.cwd() / ".env")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--offline", action="store_true", help="no API calls")
    common.add_argument("--db", default=str(ROOT / "chroma_db"))
    common.add_argument("--log", default=str(ROOT / "logs" / "queries.jsonl"))

    parser = argparse.ArgumentParser(prog="rag", description="Grounded maintenance assistant.")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", parents=[common], help="chunk, embed and index documents")
    ingest.add_argument("--docs", default=str(ROOT / "data" / "docs"))
    ask = sub.add_parser("ask", parents=[common], help="ask one question, or omit it to chat")
    ask.add_argument("question", nargs="?")
    ask.add_argument("--json", action="store_true", help="print the full record as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    try:
        assistant = build(args.offline, args.db, args.log)
        if args.command == "ingest":
            count = assistant.store.rebuild(load_chunks(args.docs))
            print(f"Indexed {count} chunks with {assistant.store.embedder.name}.")
            return 0

        def run(question: str) -> None:
            record = assistant.ask(question)
            print(json.dumps(record, indent=2)) if args.json else show(record)

        if args.question is not None:
            run(args.question)
            return 0
        print("Ask a question (empty line to quit).", file=sys.stderr)
        while question := input("> ").strip():
            run(question)
        return 0
    except (EOFError, KeyboardInterrupt):
        return 0
    except Exception as exc:  # show API, database and file errors without a traceback
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
