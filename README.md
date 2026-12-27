# AI Developer Technical Assessment

Two tasks, one from each group, as the brief requires.

| Folder | Task | What it does |
|---|---|---|
| [`task1_maintenance_agent`](task1_maintenance_agent/) | Task 1: Intelligent Maintenance Agent | Complaint in, validated JSON out, stored in SQL |
| [`task4_rag_assistant`](task4_rag_assistant/) | Task 4: Retrieval-Based AI Assistant | Grounded answers from maintenance documents |

Also see [ASSUMPTIONS_AND_TRADEOFFS.md](ASSUMPTIONS_AND_TRADEOFFS.md).

## Setup

Python 3.12 or newer. Each task is self-contained. Run from inside its folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp ../.env.example .env            # Windows: copy ..\.env.example .env
python -m pytest                   # no API key or network needed
```

## Two modes

| | With `GEMINI_API_KEY` | Without a key, or with `--offline` |
|---|---|---|
| Task 1 | LLM agent with tool calling | Keyword rules |
| Task 4 | Gemini embeddings and LLM answers | Keyword-style vectors, quotes the best chunk |

Offline mode is a fallback so the project can be run and tested anywhere. It is **not** an LLM and is much weaker at understanding phrasing.

Sample outputs are in each `samples/` folder. The file name shows which mode produced it (`outputs_offline.json` or `outputs_llm.json`).
