"""Domain-specific exception hierarchy for HotelOps Agent."""

from __future__ import annotations

from typing import Any


class HotelOpsError(Exception):
    """Base exception for all HotelOps domain, storage, and agent errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        """Initialize the error with a human-readable message and optional metadata."""
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class GuestNotFoundError(HotelOpsError):
    """Raised when a guest or room record cannot be located."""


class UnauthorizedRoomAccessError(HotelOpsError):
    """Raised when a request attempts to read or modify another room's data."""


class RepositoryError(HotelOpsError):
    """Raised when SQLite persistence operations fail."""


class KnowledgeBaseError(HotelOpsError):
    """Raised when ChromaDB or embedding operations fail."""


class AgentExecutionError(HotelOpsError):
    """Raised when the LangGraph agent encounters an unrecoverable execution error."""
