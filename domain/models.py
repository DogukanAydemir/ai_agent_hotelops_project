"""Strict Pydantic v2 domain models for HotelOps Agent."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


class _StrictModel(BaseModel):
    """Base model enforcing strict validation across all domain entities."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class Guest(_StrictModel):
    """Represents a registered hotel guest and room-scoped preferences."""

    room_number: str = Field(min_length=1)
    full_name: str = Field(min_length=1)
    check_in_date: str = Field(min_length=1)
    check_out_date: str = Field(min_length=1)
    late_checkout_eligible: bool = False
    late_checkout_until: str | None = None
    preferences: dict[str, Any] = Field(default_factory=dict)

    @field_validator("preferences", mode="before")
    @classmethod
    def _parse_preferences(cls, value: Any) -> dict[str, Any]:
        """Decode JSON-serialized preferences into a dictionary when needed."""
        if value is None or value == "":
            return {}
        if isinstance(value, str):
            parsed = json.loads(value)
            if not isinstance(parsed, dict):
                raise ValueError("Guest preferences JSON must decode to an object.")
            return parsed
        if isinstance(value, dict):
            return value
        raise ValueError("Guest preferences must be a dict or JSON object string.")


class HotelOp(_StrictModel):
    """Represents live operational hours and status for a hotel service."""

    service_key: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    hours: str = Field(min_length=1)
    status: Literal["open", "closed", "maintenance", "scheduled"] = "open"
    notes: str = ""
    updated_at: str = Field(default_factory=utc_now_iso)


class Ticket(_StrictModel):
    """Represents a housekeeping, maintenance, or concierge work order."""

    id: int | None = None
    room_number: str = Field(min_length=1)
    category: Literal[
        "housekeeping",
        "maintenance",
        "room_service",
        "concierge",
        "other",
    ] = "housekeeping"
    description: str = Field(min_length=1)
    priority: Literal["low", "medium", "high", "urgent"] = "medium"
    status: Literal["open", "in_progress", "completed"] = "open"
    created_at: str = Field(default_factory=utc_now_iso)


class Feedback(_StrictModel):
    """Represents guest satisfaction feedback for a specific agent interaction."""

    id: int | None = None
    log_id: int | None = None
    room_number: str = Field(min_length=1)
    rating: Literal["up", "down"]
    correct_answer: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)

    @field_validator("rating", mode="before")
    @classmethod
    def _normalize_rating(cls, value: Any) -> Literal["up", "down"]:
        """Normalize emoji, boolean-like, or text ratings to `'up'` or `'down'`."""
        raw = str(value).strip().lower()
        if raw in {"up", "👍", "positive", "1", "true"}:
            return "up"
        if raw in {"down", "👎", "negative", "-1", "0", "false"}:
            return "down"
        raise ValueError(f"Unsupported feedback rating: {value!r}")


class AgentLog(_StrictModel):
    """Minimal PEAS Observation -> Tool -> Action trace record."""

    id: int | None = None
    timestamp: str = Field(default_factory=utc_now_iso)
    room_number: str | None = None
    observation: str = Field(min_length=1)
    tool_used: str = Field(default="none", min_length=1)
    action_taken: str = Field(min_length=1)
    rating: str | None = None
    correct_answer: str | None = None


class AdminCommandResult(_StrictModel):
    """Structured outcome from executing an admin natural-language command."""

    action_type: Literal["update_hotel_op", "teach_lesson", "noop", "error"]
    success: bool
    summary: str = Field(min_length=1)
    target_key: str | None = None
    updated_op: HotelOp | None = None
    lesson_id: str | None = None


class KnowledgeDocument(_StrictModel):
    """Vector-store document representation for hotel knowledge and learned lessons."""

    doc_id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str = Field(min_length=1)
    category: str = Field(min_length=1)
    doc_type: str = Field(min_length=1)
    updated_at: str = Field(default_factory=utc_now_iso)
    score: float | None = None
    extra_metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
