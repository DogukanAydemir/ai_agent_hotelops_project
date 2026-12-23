"""LangGraph state schema, turn result dataclass, and message trimming helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State carried through the 4-node HotelOps LangGraph execution."""

    messages: Annotated[list[AnyMessage], add_messages]
    verified_room: str | None
    guest_profile: dict[str, Any] | None
    retrieved_context: list[str]
    iteration_count: int
    reflection_count: int
    reflection_critique: str | None
    tool_trace: list[dict[str, Any]]
    final_response: str
    last_log_id: int | None


@dataclass(slots=True)
class AgentTurnResult:
    """Structured result returned to the UI or caller after one conversation turn."""

    response: str
    verified_room: str | None
    guest_profile: dict[str, Any] | None
    messages: list[AnyMessage]
    tools_used: list[str]
    tool_trace: list[dict[str, Any]]
    reflection_count: int
    log_id: int | None


def extract_message_text(message: BaseMessage) -> str:
    """Safely extract plain text from a string or multimodal block list message."""
    content: Any = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content)


def trim_conversation_messages(
    messages: Sequence[BaseMessage],
    *,
    max_messages: int = 14,
    max_chars: int = 12000,
) -> list[BaseMessage]:
    """Trim conversation history while preserving valid HumanMessage-first turn boundaries."""
    non_system: list[BaseMessage] = [
        msg for msg in messages if not isinstance(msg, SystemMessage)
    ]
    if not non_system:
        return []

    sliced = non_system[-max_messages:] if len(non_system) > max_messages else list(non_system)

    # Enforce character budget by dropping oldest messages from the front
    while len(sliced) > 1 and sum(len(extract_message_text(m)) for m in sliced) > max_chars:
        sliced.pop(0)

    # Advance until the first message is a HumanMessage so Gemini never sees orphan ToolMessages
    start_idx = 0
    while start_idx < len(sliced) and not isinstance(sliced[start_idx], HumanMessage):
        start_idx += 1

    if start_idx < len(sliced):
        return sliced[start_idx:]

    # Fallback: find the latest HumanMessage in the original list
    for idx in range(len(non_system) - 1, -1, -1):
        if isinstance(non_system[idx], HumanMessage):
            return non_system[idx:]
    return non_system[-1:]
