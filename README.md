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

## Vercel APIs

The root `vercel.json` deploys both Python services and routes these endpoints:

- `POST /api/maintenance/triage` with `{"complaint":"..."}`; health check: `GET /api/maintenance/health`.
- `POST /api/rag/ask` with `{"question":"..."}`; health check: `GET /api/rag/health`.

Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in Vercel to enable Gemini; otherwise the services use their offline behavior. The maintenance SQLite database and RAG query log use temporary function storage, so they are not durable across serverless instances.

Task 1

powershell
cd C:\Users\shaik\OneDrive\Desktop\opsflo-assessment-new\task1_maintenance_agent
.venv\Scripts\activate
python -m maintenance_agent -v --db demo.db "Motor M-12 breaker keeps tripping and there is a burning smell"
python -m maintenance_agent --db demo.db "Pump P-7 is vibrating a little"
python -m maintenance_agent --db demo.db "Pump P-7 is vibrating again"
python -m maintenance_agent -v --db demo.db "Pump P-7 vibration is back"
python -m maintenance_agent --db demo.db "Something is wrong in bay 4"
python -m maintenance_agent --db demo.db --list

Task 4
cd ..\task4_rag_assistant
.venv\Scripts\activate
python -m rag ingest
python -m rag ask "What should I check if the motor breaker keeps tripping?"
python -m rag ask "What is the warranty period for the pump?"
Get-Content logs\queries.jsonl -Tail 1