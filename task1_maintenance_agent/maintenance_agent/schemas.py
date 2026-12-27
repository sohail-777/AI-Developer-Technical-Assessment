"""Data contracts. Everything the agent emits or stores is validated here."""
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class Category(str, Enum):
    ELECTRICAL = "Electrical"
    MECHANICAL = "Mechanical"
    SENSOR = "Sensor"
    UNKNOWN = "Unknown"


class Priority(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"

    @property
    def rank(self) -> int:
        return ["Low", "Medium", "High"].index(self.value)


class Classification(BaseModel):
    """What a classifier (LLM or rules) must produce."""

    model_config = ConfigDict(extra="forbid")

    category: Category
    priority: Priority
    equipment_id: Optional[str] = Field(
        default=None, max_length=30, description="Equipment tag such as P-101, or null."
    )
    summary: str = Field(min_length=1, max_length=200, description="One-line summary.")
    reasoning: str = Field(min_length=1, max_length=500, description="Why this category and priority.")
    confidence: float = Field(ge=0, le=1)


class TicketResult(Classification):
    """The structured JSON returned to the caller and stored in the database."""

    ticket_id: int
    complaint: str
    classified_by: str  # "llm" or "rules"
    applied_policies: list[str]
    needs_human_review: bool
    fallback_reason: Optional[str]
    created_at: str
