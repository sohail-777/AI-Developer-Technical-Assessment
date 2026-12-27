import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from maintenance_agent.__main__ import build_agent

app = FastAPI(title="Maintenance Agent")
_agent = None


class TriageRequest(BaseModel):
    complaint: str = Field(min_length=1, max_length=2000)


def _get_agent():
    global _agent
    if _agent is None:
        offline = os.getenv("MAINTENANCE_OFFLINE", "").lower() in {"1", "true", "yes"}
        db_path = str(Path(tempfile.gettempdir()) / "maintenance.db")
        _agent = build_agent(db_path, offline)
    return _agent


@app.get("/api/maintenance/health")
def health():
    return {"status": "ok"}


@app.post("/api/maintenance/triage")
def triage(request: TriageRequest):
    try:
        return _get_agent().process(request.complaint).model_dump(mode="json")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
