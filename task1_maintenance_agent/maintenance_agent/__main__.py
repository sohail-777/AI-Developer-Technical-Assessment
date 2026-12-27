"""Command line interface. Run `python -m maintenance_agent --help`."""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import MaintenanceAgent
from .db import TicketStore


def build_agent(db_path: str, offline: bool) -> MaintenanceAgent:
    store = TicketStore(db_path)
    llm = None
    if not offline and (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        from .llm import GeminiAgent

        llm = GeminiAgent(store)
    elif not offline:
        print("No GEMINI_API_KEY found: using the offline rule-based classifier.", file=sys.stderr)
    return MaintenanceAgent(store, llm)


def main(argv=None) -> int:
    load_dotenv(Path.cwd() / ".env")
    parser = argparse.ArgumentParser(prog="maintenance_agent", description="Triage maintenance complaints.")
    parser.add_argument("complaint", nargs="?", help="complaint text; omit for interactive mode")
    parser.add_argument("--file", help="file with one complaint per line")
    parser.add_argument("--list", action="store_true", help="print all stored tickets")
    parser.add_argument("--db", default="maintenance.db", help="SQLite file (default: %(default)s)")
    parser.add_argument("--offline", action="store_true", help="do not call any LLM")
    parser.add_argument("-v", "--verbose", action="store_true", help="log the agent's tool calls")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if args.verbose:
        logging.getLogger("maintenance_agent").setLevel(logging.INFO)

    if args.list:
        print(json.dumps(TicketStore(args.db).all(), indent=2))
        return 0

    agent = build_agent(args.db, args.offline)

    def handle(text: str) -> bool:
        try:
            print(agent.process(text).model_dump_json(indent=2))
            return True
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return False

    if args.file:
        try:
            lines = Path(args.file).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            print(f"error: cannot read {args.file}: {exc}", file=sys.stderr)
            return 1
        results = [handle(line) for line in lines if line.strip()]
        return 0 if all(results) else 1
    if args.complaint is not None:
        return 0 if handle(args.complaint) else 1

    print("Describe the problem (empty line to quit).", file=sys.stderr)
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not text:
            return 0
        handle(text)


if __name__ == "__main__":
    sys.exit(main())
