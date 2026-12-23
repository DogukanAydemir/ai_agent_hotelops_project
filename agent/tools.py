"""Hotel concierge tools with room-level isolation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from domain.exceptions import HotelOpsError
from services.hotel_service import HotelService
from services.knowledge_service import KnowledgeService


@dataclass(slots=True)
class ToolSessionContext:
    """Mutable per-turn context shared across tools to enforce server-side room isolation."""

    verified_room: str | None = None
    guest_profile: dict[str, Any] | None = None
    retrieved_context: list[str] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


# Tool Input Schemas
class VerifyGuestInput(BaseModel):
    """Input schema for `verify_guest`."""

    room_number: str = Field(description="Guest room number, e.g. '101' or '204'.")
    guest_name: str = Field(
        description="Guest full name or surname/first name, e.g. 'Ahmet Yilmaz'."
    )


class SavePreferenceInput(BaseModel):
    """Input schema for `save_preference`."""

    category: str = Field(
        description="Preference category such as 'dietary', 'room', or 'amenities'."
    )
    preference: str = Field(
        description="Preference value to persist, e.g. 'oat milk' or 'extra pillows'."
    )
    room_number: str | None = Field(
        default=None,
        description="Optional room number; must match the verified room if provided.",
    )


class GetHotelInfoInput(BaseModel):
    """Input schema for `get_hotel_info`."""

    service_key: str | None = Field(
        default=None,
        description="Optional service key: 'breakfast', 'pool', 'spa', or 'daily_events'. "
        "Omit to fetch all live hotel services.",
    )


class SearchDocsInput(BaseModel):
    """Input schema for `search_docs`."""

    query: str = Field(description="Natural-language search query for hotel policies or menus.")
    category: str | None = Field(
        default=None,
        description="Optional category filter: 'dining', 'amenities', 'events', or 'policy'.",
    )


class CreateTicketInput(BaseModel):
    """Input schema for `create_ticket`."""

    description: str = Field(description="Clear description of the guest request or issue.")
    category: Literal["housekeeping", "maintenance", "room_service", "concierge", "other"] = Field(
        default="housekeeping",
        description="Work order category.",
    )
    priority: Literal["low", "medium", "high", "urgent"] = Field(
        default="medium",
        description="Work order priority level.",
    )
    room_number: str | None = Field(
        default=None,
        description="Optional room number; must match the verified room if provided.",
    )


class CheckBookingInput(BaseModel):
    """Input schema for `check_booking`."""

    room_number: str | None = Field(
        default=None,
        description="Optional room number; must match the verified room if provided.",
    )


def _record_error(
    ctx: ToolSessionContext,
    tool_name: str,
    args: dict[str, Any],
    exc: Exception,
    recovery_hint: str,
) -> str:
    """Append structured failure trace and return JSON error payload to the LLM."""
    ctx.tool_trace.append(
        {
            "tool": tool_name,
            "args": args,
            "status": "error",
            "error_type": type(exc).__name__,
            "summary": str(exc),
        }
    )
    return json.dumps(
        {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "recovery_hint": recovery_hint,
        },
        ensure_ascii=False,
    )


def build_hotel_tools(
    hotel_service: HotelService,
    knowledge_service: KnowledgeService,
    ctx: ToolSessionContext,
) -> list[BaseTool]:
    """Create the 6 LangChain tools bound to a per-turn `ToolSessionContext`."""

    @tool("verify_guest", args_schema=VerifyGuestInput)
    def verify_guest(room_number: str, guest_name: str) -> str:
        """Verify a guest's room number and full name against hotel reservations and load
        their preferences. Example: room_number='101', guest_name='Ahmet Yilmaz'.
        """
        args = {"room_number": room_number, "guest_name": guest_name}
        try:
            guest = hotel_service.verify_guest(
                room_number,
                guest_name,
                active_verified_room=ctx.verified_room,
            )
            ctx.verified_room = guest.room_number
            ctx.guest_profile = guest.model_dump()
            ctx.tool_trace.append(
                {
                    "tool": "verify_guest",
                    "args": args,
                    "status": "ok",
                    "summary": f"Verified Room {guest.room_number}",
                }
            )
            return json.dumps(
                {"status": "ok", "guest": ctx.guest_profile},
                ensure_ascii=False,
            )
        except HotelOpsError as exc:
            return _record_error(
                ctx,
                "verify_guest",
                args,
                exc,
                "Ask the guest to confirm their exact room number and registered name.",
            )

    @tool("save_preference", args_schema=SavePreferenceInput)
    def save_preference(
        category: str,
        preference: str,
        room_number: str | None = None,
    ) -> str:
        """Persist a standing dietary or room preference for the verified room
        (e.g., 'I am vegan', 'I prefer extra pillows', 'remember that...').
        Do NOT use create_ticket for standing preferences.
        Example: category='dietary', preference='oat milk'.
        """
        args = {"category": category, "preference": preference, "room_number": room_number}
        try:
            updated = hotel_service.save_guest_preference(
                verified_room=ctx.verified_room,
                category=category,
                preference=preference,
                requested_room=room_number,
            )
            ctx.guest_profile = updated.model_dump()
            ctx.tool_trace.append(
                {
                    "tool": "save_preference",
                    "args": args,
                    "status": "ok",
                    "summary": f"Saved {category}={preference} for Room {updated.room_number}",
                }
            )
            return json.dumps(
                {"status": "ok", "preferences": updated.preferences},
                ensure_ascii=False,
            )
        except HotelOpsError as exc:
            return _record_error(
                ctx,
                "save_preference",
                args,
                exc,
                "Ensure the guest is verified and only saving to their own room.",
            )

    @tool("get_hotel_info", args_schema=GetHotelInfoInput)
    def get_hotel_info(service_key: str | None = None) -> str:
        """Query live operating hours, status, and notes from hotel_ops.
        Example: service_key='breakfast' or omit for all services.
        """
        args = {"service_key": service_key}
        try:
            ops = hotel_service.list_hotel_ops(service_key=service_key)
            payload = [op.model_dump() for op in ops]
            ctx.tool_trace.append(
                {
                    "tool": "get_hotel_info",
                    "args": args,
                    "status": "ok",
                    "summary": f"Fetched {len(payload)} live service record(s)",
                }
            )
            return json.dumps({"status": "ok", "services": payload}, ensure_ascii=False)
        except HotelOpsError as exc:
            return _record_error(
                ctx,
                "get_hotel_info",
                args,
                exc,
                "Use one of: breakfast, pool, spa, daily_events, or omit service_key.",
            )

    @tool("search_docs", args_schema=SearchDocsInput)
    def search_docs(query: str, category: str | None = None) -> str:
        """Search hotel policies, dining/room-service menus, and verified learned lessons.
        Example: query='vegan breakfast options', category='dining'.
        """
        args = {"query": query, "category": category}
        try:
            docs = knowledge_service.search(query, top_k=4, category=category)
            formatted = knowledge_service.format_context_for_prompt(docs)
            if docs:
                ctx.retrieved_context.append(formatted)
            ctx.tool_trace.append(
                {
                    "tool": "search_docs",
                    "args": args,
                    "status": "ok",
                    "summary": f"Retrieved {len(docs)} knowledge document(s)",
                }
            )
            return json.dumps(
                {
                    "status": "ok",
                    "documents": [
                        {
                            "doc_id": d.doc_id,
                            "source": d.source,
                            "category": d.category,
                            "score": d.score,
                            "content": d.content,
                        }
                        for d in docs
                    ],
                },
                ensure_ascii=False,
            )
        except HotelOpsError as exc:
            return _record_error(
                ctx,
                "search_docs",
                args,
                exc,
                "Inform the guest if the knowledge base is temporarily unavailable.",
            )

    @tool("create_ticket", args_schema=CreateTicketInput)
    def create_ticket(
        description: str,
        category: Literal[
            "housekeeping", "maintenance", "room_service", "concierge", "other"
        ] = "housekeeping",
        priority: Literal["low", "medium", "high", "urgent"] = "medium",
        room_number: str | None = None,
    ) -> str:
        """Create a housekeeping, maintenance, or concierge work order ONLY when the
        verified guest explicitly requests immediate action, delivery, or repair
        (e.g., 'please bring...', 'send towels...', 'the AC is broken').
        Never call this for standing preference statements ('I prefer...', 'remember...').
        Example: description='Two extra hypoallergenic pillows', category='housekeeping'.
        """
        args = {
            "description": description,
            "category": category,
            "priority": priority,
            "room_number": room_number,
        }
        try:
            ticket = hotel_service.create_ticket(
                verified_room=ctx.verified_room,
                description=description,
                category=category,
                priority=priority,
                requested_room=room_number,
            )
            ticket_code = f"#HK-{ticket.id:04d}" if ticket.id is not None else "#HK-NEW"
            ctx.tool_trace.append(
                {
                    "tool": "create_ticket",
                    "args": args,
                    "status": "ok",
                    "summary": f"Created {ticket_code} for Room {ticket.room_number}",
                }
            )
            return json.dumps(
                {"status": "ok", "ticket_code": ticket_code, "ticket": ticket.model_dump()},
                ensure_ascii=False,
            )
        except HotelOpsError as exc:
            return _record_error(
                ctx,
                "create_ticket",
                args,
                exc,
                "Verify the guest first and only create tickets for their verified room.",
            )

    @tool("check_booking", args_schema=CheckBookingInput)
    def check_booking(room_number: str | None = None) -> str:
        """Check reservation check-in/out dates and late check-out eligibility for the
        verified room.
        """
        args = {"room_number": room_number}
        try:
            booking = hotel_service.check_booking(
                verified_room=ctx.verified_room,
                requested_room=room_number,
            )
            ctx.tool_trace.append(
                {
                    "tool": "check_booking",
                    "args": args,
                    "status": "ok",
                    "summary": f"Checked booking for Room {booking['room_number']}",
                }
            )
            return json.dumps({"status": "ok", "booking": booking}, ensure_ascii=False)
        except HotelOpsError as exc:
            return _record_error(
                ctx,
                "check_booking",
                args,
                exc,
                "Verify the guest first and only inspect their own verified room.",
            )

    return [
        verify_guest,
        save_preference,
        get_hotel_info,
        search_docs,
        create_ticket,
        check_booking,
    ]
