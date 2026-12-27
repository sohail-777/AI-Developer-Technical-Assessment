# Task 1: Intelligent Maintenance Agent

Setup is in the [top-level README](../README.md).

## Run

```bash
python -m maintenance_agent "Pump P-101 has a loud grinding noise"
python -m maintenance_agent --file samples/inputs.txt
python -m maintenance_agent              # interactive
python -m maintenance_agent --list       # everything stored so far
python -m maintenance_agent -v "..."     # also log the agent's tool calls
python make_samples.py                   # regenerate sample outputs
```

## Flow

```
complaint
  -> input check (not empty, max 2000 characters)
  -> LLM agent: get_equipment_history (SQL) -> submit_classification
       on any failure -> keyword rules
  -> policies: safety hazard or repeat fault -> High
  -> Pydantic validation -> SQLite -> JSON
```

## Requirements covered

| Requirement | Where |
|---|---|
| Natural language complaint | `__main__.py` |
| Electrical / Mechanical / Sensor / Unknown | `schemas.py`, `llm.py`, `rules.py` |
| Low / Medium / High | same, plus `policies.py` |
| Structured JSON | `TicketResult` in `schemas.py` |
| SQL database | `db.py` |

## Sample

Input: `Motor M-12 breaker keeps tripping and there is a burning smell from the control panel.`

Output (offline mode, some fields omitted):

```json
{
  "category": "Electrical",
  "priority": "High",
  "equipment_id": "M-12",
  "classified_by": "rules",
  "applied_policies": ["safety_hazard: burning smell"],
  "needs_human_review": false
}
```

All inputs: `samples/inputs.txt`. All outputs: `samples/outputs_*.json`.

## Design blocks

- **Agent loop (`llm.py`)**: the model must answer with a tool call. It can read a machine's history, then submits its result. Invalid arguments are sent back to it to correct, up to 4 steps. It has no tool that writes to the database.
- **Policies (`policies.py`)**: smoke, sparks, fire, gas leak, injury and similar force High, as do two or more earlier tickets on the same machine within 30 days. They only raise priority, and each one applied is recorded on the ticket.
- **Fallback (`agent.py`)**: if the LLM is unavailable, the complaint is still classified and stored, with `fallback_reason` set and `needs_human_review` true.
- **Human review**: also flagged for `Unknown` or confidence below 0.6.
- **Storage (`db.py`)**: parameterised queries and `CHECK` constraints.

## Limits

- The hazard check is a keyword list with simple negation handling ("no smoke"). It will miss unusual phrasing.
- Offline confidence is a score margin, not a probability. LLM confidence is self-reported and uncalibrated.
- History counts tickets on the same machine, whatever the fault was.
