"""Orchestration: classify -> apply policies -> validate -> store -> return JSON."""
import logging

from . import policies, rules
from .db import TicketStore
from .schemas import Category, TicketResult

log = logging.getLogger(__name__)

MAX_COMPLAINT_CHARS = 2000
REVIEW_BELOW_CONFIDENCE = 0.6


class MaintenanceAgent:
    def __init__(self, store: TicketStore, llm=None):
        """`llm` is any object with .classify(text) -> Classification. None means rules only."""
        self.store = store
        self.llm = llm

    def process(self, complaint: str) -> TicketResult:
        complaint = (complaint or "").strip()
        if not complaint:
            raise ValueError("complaint is empty")
        if len(complaint) > MAX_COMPLAINT_CHARS:
            raise ValueError(f"complaint is longer than {MAX_COMPLAINT_CHARS} characters")

        classification, source, fallback_reason = None, "rules", None
        if self.llm is not None:
            try:
                classification, source = self.llm.classify(complaint), "llm"
            except Exception as exc:  # network, quota, bad output: never drop a complaint
                fallback_reason = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("LLM failed, using rules: %s", fallback_reason)
        if classification is None:
            classification = rules.classify(complaint)

        # One canonical spelling per machine, so history lookups line up across backends.
        # The model's tag is trusted only if it is literally in the complaint (not invented).
        equipment_id = classification.equipment_id
        if not equipment_id or equipment_id.lower() not in complaint.lower():
            equipment_id = rules.extract_equipment_id(complaint)
        if equipment_id:
            equipment_id = equipment_id.strip().upper().replace(" ", "-")
        classification = classification.model_copy(update={"equipment_id": equipment_id or None})

        recent = self.store.history(classification.equipment_id, days=policies.REPEAT_WINDOW_DAYS)["count"]
        classification, applied = policies.apply(classification, complaint, recent)

        row = {
            **classification.model_dump(mode="json"),
            "complaint": complaint,
            "classified_by": source,
            "applied_policies": applied,
            "needs_human_review": (
                classification.category is Category.UNKNOWN
                or classification.confidence < REVIEW_BELOW_CONFIDENCE
                or fallback_reason is not None
            ),
            "fallback_reason": fallback_reason,
        }
        ticket_id, created_at = self.store.insert(row)
        return TicketResult(**row, ticket_id=ticket_id, created_at=created_at)
