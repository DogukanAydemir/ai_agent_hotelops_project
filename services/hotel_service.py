"""Core hotel operations, room isolation, and admin command service."""

from __future__ import annotations

import hmac
import re
from collections.abc import Callable
from typing import Any, Final

from pydantic import ValidationError

from config.settings import Settings, get_settings
from domain.exceptions import (
    GuestNotFoundError,
    HotelOpsError,
    RepositoryError,
    UnauthorizedRoomAccessError,
)
from domain.models import AdminCommandResult, AgentLog, Feedback, Guest, HotelOp, Ticket
from repositories.sqlite_repo import SQLiteRepository
from services.knowledge_service import KnowledgeService

_SERVICE_ALIASES: Final[dict[str, str]] = {
    "breakfast": "breakfast",
    "kahvaltı": "breakfast",
    "kahvalti": "breakfast",
    "dining": "breakfast",
    "pool": "pool",
    "havuz": "pool",
    "swimming": "pool",
    "spa": "spa",
    "hamam": "spa",
    "hammam": "spa",
    "wellness": "spa",
    "massage": "spa",
    "daily_events": "daily_events",
    "daily events": "daily_events",
    "events": "daily_events",
    "event": "daily_events",
    "etkinlik": "daily_events",
    "etkinlikler": "daily_events",
    "jazz": "daily_events",
    "activities": "daily_events",
}

_HONORIFICS: Final[frozenset[str]] = frozenset(
    {"mr", "mrs", "ms", "miss", "dr", "prof", "bey", "hanim", "hanım"}
)
_ROOM_PREFIX_PATTERN = re.compile(r"^(?:room|oda|#)\s*", re.IGNORECASE)
_TIME_RANGE_PATTERN = re.compile(
    r"(\d{1,2}[:.]\d{2})\s*(?:-|to|–|—|ile)\s*(\d{1,2}[:.]\d{2})",
    re.IGNORECASE,
)
_SINGLE_TIME_BOUND_PATTERN = re.compile(
    r"\b(?:until|before|after|from|by)\s+(\d{1,2}[:.]\d{2})\b"
    r"|(\d{1,2}[:.]\d{2})(?:'?[ea]\s*kadar|'?(?:ten|tan|den|dan)\s*sonra)",
    re.IGNORECASE,
)
_LESSON_PREFIX_PATTERN = re.compile(
    r"^(?:correction|remember|lesson|teach|policy|düzeltme|not|kural)\s*:\s*",
    re.IGNORECASE,
)


class HotelService:
    """Business service enforcing room isolation, live hotel ops, and learning loops."""

    def __init__(
        self,
        sqlite_repo: SQLiteRepository | None = None,
        knowledge_service: KnowledgeService | None = None,
        *,
        settings: Settings | None = None,
        admin_parser: Callable[[str], dict[str, Any]] | None = None,
        auto_bootstrap: bool = True,
    ) -> None:
        """Initialize the service with SQLiteRepository and optional KnowledgeService."""
        self._settings = settings or get_settings()
        self._sqlite_repo = sqlite_repo or SQLiteRepository(db_path=self._settings.SQLITE_DB_PATH)
        self._knowledge_service = knowledge_service
        self._admin_parser = admin_parser
        if auto_bootstrap:
            self._sqlite_repo.bootstrap()

    def authenticate_admin(self, username: str, password: str) -> bool:
        """Verify demo administrator credentials using constant-time comparison."""
        user_clean = username.strip()
        if not user_clean or not password:
            return False
        expected_user = self._settings.ADMIN_DEMO_USERNAME
        expected_pass = self._settings.ADMIN_DEMO_PASSWORD
        return hmac.compare_digest(user_clean, expected_user) and hmac.compare_digest(
            password, expected_pass
        )

    def bootstrap_all(self, *, include_vectors: bool = False) -> None:
        """Bootstrap SQLite schema/seeds and optionally seed ChromaDB knowledge."""
        self._sqlite_repo.bootstrap()
        if include_vectors and self._knowledge_service is not None:
            self._knowledge_service.bootstrap()

    # Room Normalization & Isolation Guards
    @staticmethod
    def _normalize_room(room_number: str) -> str:
        """Normalize inputs like `'Room 204'` or `'#101'` to `'204'` / `'101'`."""
        cleaned = _ROOM_PREFIX_PATTERN.sub("", room_number.strip()).lstrip("#").strip()
        return cleaned

    def _assert_room_authorized(
        self,
        *,
        verified_room: str | None,
        requested_room: str | None = None,
    ) -> str:
        """Ensure session is verified and requested_room does not cross room boundaries."""
        if verified_room is None or not self._normalize_room(verified_room):
            raise UnauthorizedRoomAccessError(
                "Guest room verification is required before accessing room data."
            )
        norm_verified = self._normalize_room(verified_room)
        if requested_room is not None and requested_room.strip():
            norm_requested = self._normalize_room(requested_room)
            if norm_requested != norm_verified:
                raise UnauthorizedRoomAccessError(
                    f"Access denied: verified room {norm_verified!r} cannot access "
                    f"room {norm_requested!r}.",
                    details={
                        "verified_room": norm_verified,
                        "requested_room": norm_requested,
                    },
                )
        return norm_verified

    @staticmethod
    def _tokenize_name(name: str) -> list[str]:
        """Extract lowercase name tokens while ignoring common honorifics."""
        cleaned = re.sub(r"[^\w\s]", " ", name.lower())
        return [tok for tok in cleaned.split() if tok and tok not in _HONORIFICS]

    # Guest Verification & Room-Scoped Profile / Booking
    def verify_guest(
        self,
        room_number: str,
        guest_name: str,
        *,
        active_verified_room: str | None = None,
    ) -> Guest:
        """Verify room number and guest name against SQLite without leaking guest PII."""
        room = self._normalize_room(room_number)
        if not room:
            raise GuestNotFoundError("Room number is required for verification.")

        if active_verified_room is not None and self._normalize_room(active_verified_room):
            active_norm = self._normalize_room(active_verified_room)
            if active_norm != room:
                raise UnauthorizedRoomAccessError(
                    f"Session is already bound to room {active_norm!r}; "
                    "cross-room verification is not permitted.",
                    details={"verified_room": active_norm, "requested_room": room},
                )

        guest = self._sqlite_repo.get_guest_by_room(room)
        if guest is None:
            raise GuestNotFoundError(
                f"No reservation found for room {room!r}.",
                details={"room_number": room},
            )

        provided_tokens = self._tokenize_name(guest_name)
        registered_tokens = set(self._tokenize_name(guest.full_name))
        if not provided_tokens or not set(provided_tokens).issubset(registered_tokens):
            raise UnauthorizedRoomAccessError(
                f"Guest verification failed for room {room!r}: "
                "provided name does not match reservation.",
                details={"room_number": room},
            )
        return guest

    def get_guest_profile(
        self,
        *,
        verified_room: str | None,
        requested_room: str | None = None,
    ) -> Guest:
        """Return the guest profile for the verified room."""
        room = self._assert_room_authorized(
            verified_room=verified_room,
            requested_room=requested_room,
        )
        guest = self._sqlite_repo.get_guest_by_room(room)
        if guest is None:
            raise GuestNotFoundError(
                f"No reservation found for room {room!r}.",
                details={"room_number": room},
            )
        return guest

    def check_booking(
        self,
        *,
        verified_room: str | None,
        requested_room: str | None = None,
    ) -> dict[str, Any]:
        """Return reservation and late check-out details for the verified room."""
        guest = self.get_guest_profile(
            verified_room=verified_room,
            requested_room=requested_room,
        )
        return {
            "room_number": guest.room_number,
            "full_name": guest.full_name,
            "check_in_date": guest.check_in_date,
            "check_out_date": guest.check_out_date,
            "late_checkout_eligible": guest.late_checkout_eligible,
            "late_checkout_until": guest.late_checkout_until,
            "preferences": guest.preferences,
        }

    def save_guest_preference(
        self,
        *,
        verified_room: str | None,
        category: str,
        preference: str,
        requested_room: str | None = None,
    ) -> Guest:
        """Persist a new preference for the verified room with case-insensitive deduplication."""
        room = self._assert_room_authorized(
            verified_room=verified_room,
            requested_room=requested_room,
        )
        cat = category.strip().lower()
        pref = preference.strip()
        if not cat or not pref:
            raise HotelOpsError("Both preference category and value must be non-empty.")

        guest = self.get_guest_profile(verified_room=room)
        prefs = dict(guest.preferences)
        existing_raw = prefs.get(cat, [])
        existing_list = (
            [str(item) for item in existing_raw]
            if isinstance(existing_raw, list)
            else [str(existing_raw)]
        )
        if not any(item.strip().lower() == pref.lower() for item in existing_list):
            existing_list.append(pref)
        prefs[cat] = existing_list
        return self._sqlite_repo.update_guest_preferences(room, prefs)

    # Live Hotel Operations
    @staticmethod
    def resolve_service_key(service_key: str) -> str:
        """Resolve an English/Turkish service alias to a canonical `hotel_ops` key."""
        cleaned = service_key.strip().lower()
        if cleaned in _SERVICE_ALIASES:
            return _SERVICE_ALIASES[cleaned]
        for alias, canonical in _SERVICE_ALIASES.items():
            if alias in cleaned:
                return canonical
        return cleaned

    def get_hotel_op(self, service_key: str) -> HotelOp:
        """Fetch a single live hotel operation entry or raise RepositoryError."""
        canonical = self.resolve_service_key(service_key)
        op = self._sqlite_repo.get_hotel_op(canonical)
        if op is None:
            raise RepositoryError(
                f"Hotel service {service_key!r} was not found.",
                details={"service_key": service_key},
            )
        return op

    def list_hotel_ops(self, service_key: str | None = None) -> list[HotelOp]:
        """List all live hotel operation entries, or filter to a single service."""
        if service_key is not None and service_key.strip():
            return [self.get_hotel_op(service_key)]
        return self._sqlite_repo.list_hotel_ops()

    def update_hotel_op(
        self,
        service_key: str,
        *,
        hours: str | None = None,
        status: str | None = None,
        notes: str | None = None,
    ) -> HotelOp:
        """Update hours, status, or notes for an existing hotel service."""
        canonical = self.resolve_service_key(service_key)
        try:
            return self._sqlite_repo.update_hotel_op(
                canonical,
                hours=hours,
                status=status,
                notes=notes,
            )
        except ValidationError as exc:
            raise HotelOpsError(f"Invalid service update parameters: {exc}") from exc

    # Housekeeping & Maintenance Tickets
    def create_ticket(
        self,
        *,
        verified_room: str | None,
        description: str,
        category: str = "housekeeping",
        priority: str = "medium",
        requested_room: str | None = None,
    ) -> Ticket:
        """Create a work order ticket strictly for the verified guest room."""
        room = self._assert_room_authorized(
            verified_room=verified_room,
            requested_room=requested_room,
        )
        if self._sqlite_repo.get_guest_by_room(room) is None:
            raise GuestNotFoundError(
                f"No reservation found for room {room!r}.",
                details={"room_number": room},
            )
        try:
            ticket = Ticket(
                room_number=room,
                category=category.strip().lower(),  # type: ignore[arg-type]
                description=description,
                priority=priority.strip().lower(),  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            raise HotelOpsError(f"Invalid ticket parameters: {exc}") from exc
        return self._sqlite_repo.create_ticket(ticket)

    def list_tickets(
        self,
        *,
        verified_room: str | None = None,
        room_number: str | None = None,
        status: str | None = None,
        admin_override: bool = False,
    ) -> list[Ticket]:
        """List tickets scoped to verified_room unless admin_override=True."""
        if admin_override:
            norm_room = self._normalize_room(room_number) if room_number else None
            return self._sqlite_repo.list_tickets(room_number=norm_room, status=status)

        room = self._assert_room_authorized(
            verified_room=verified_room,
            requested_room=room_number,
        )
        return self._sqlite_repo.list_tickets(room_number=room, status=status)

    def update_ticket_status(self, ticket_id: int, status: str) -> Ticket:
        """Update ticket status (admin/staff action)."""
        return self._sqlite_repo.update_ticket_status(ticket_id, status)

    def complete_ticket(self, ticket_id: int) -> Ticket:
        """Mark a housekeeping/maintenance ticket as completed."""
        return self._sqlite_repo.update_ticket_status(ticket_id, "completed")

    # Agent Logs & Guest Feedback (Learning Element)
    def record_agent_log(
        self,
        *,
        observation: str,
        tool_used: str = "none",
        action_taken: str,
        room_number: str | None = None,
    ) -> AgentLog:
        """Record a minimal PEAS Observation -> Tool -> Action entry."""
        norm_room = self._normalize_room(room_number) if room_number else None
        try:
            log = AgentLog(
                room_number=norm_room or None,
                observation=observation,
                tool_used=tool_used or "none",
                action_taken=action_taken,
            )
        except ValidationError as exc:
            raise HotelOpsError(f"Invalid agent log input: {exc}") from exc
        return self._sqlite_repo.create_agent_log(log)

    def list_agent_logs(
        self,
        *,
        limit: int = 50,
        room_number: str | None = None,
    ) -> list[AgentLog]:
        """List recent PEAS agent logs."""
        norm_room = self._normalize_room(room_number) if room_number else None
        return self._sqlite_repo.list_agent_logs(limit=limit, room_number=norm_room)

    def count_agent_logs(self) -> int:
        """Return total count of recorded agent logs."""
        return self._sqlite_repo.count_agent_logs()

    def submit_feedback(
        self,
        *,
        room_number: str,
        rating: str,
        log_id: int | None = None,
        correct_answer: str | None = None,
        verified_room: str | None = None,
    ) -> Feedback:
        """Persist guest feedback and trigger Learning Element ingestion if eligible."""
        if verified_room is not None:
            room = self._assert_room_authorized(
                verified_room=verified_room,
                requested_room=room_number,
            )
        else:
            room = self._normalize_room(room_number)

        try:
            fb = self._sqlite_repo.create_feedback(
                Feedback(
                    log_id=log_id,
                    room_number=room,
                    rating=rating,  # type: ignore[arg-type]
                    correct_answer=correct_answer,
                )
            )
        except ValidationError as exc:
            raise HotelOpsError(f"Invalid feedback input: {exc}") from exc
        if self._knowledge_service is not None and log_id is not None:
            log_entry = self._sqlite_repo.get_agent_log(log_id)
            if log_entry is not None:
                self._knowledge_service.record_guest_feedback_lesson(
                    question=log_entry.observation,
                    answer=log_entry.action_taken,
                    rating=fb.rating,
                    correct_answer=fb.correct_answer,
                    room_number=room,
                    tool_used=log_entry.tool_used,
                )
        return fb

    def record_admin_log_correction(
        self,
        *,
        log_id: int,
        correction_text: str,
    ) -> None:
        """Record an admin's preferred answer on an agent log and teach `learned_lessons`."""
        cleaned = correction_text.strip()
        if not cleaned:
            raise HotelOpsError("Correction text cannot be empty.")

        existing = self._sqlite_repo.get_agent_log(log_id)
        if existing is None:
            raise RepositoryError(
                f"Agent log {log_id} was not found.",
                details={"log_id": log_id},
            )

        self._sqlite_repo.update_agent_log_feedback(
            log_id,
            existing.rating or "down",
            cleaned,
        )
        if self._knowledge_service is not None:
            self._knowledge_service.record_admin_correction(
                f"Question: {existing.observation}\nPreferred Answer: {cleaned}",
                category=self._infer_category(cleaned),
            )

    # Admin Natural-Language Command Dispatcher
    def _infer_category(self, text: str) -> str:
        lowered = text.lower()
        if any(w in lowered for w in ("breakfast", "kahvalt", "dining", "menu", "vegan", "food")):
            return "dining"
        if any(w in lowered for w in ("pool", "havuz", "spa", "sauna", "hammam", "gym")):
            return "amenities"
        if any(w in lowered for w in ("event", "jazz", "etkinlik", "music", "concert")):
            return "events"
        if any(w in lowered for w in ("check-out", "checkout", "check-in", "pet", "smoking")):
            return "policy"
        return "general"

    def _parse_admin_command_heuristic(self, command_text: str) -> dict[str, Any]:
        """Deterministically parse admin natural-language commands into structured actions."""
        if _LESSON_PREFIX_PATTERN.match(command_text):
            cleaned = _LESSON_PREFIX_PATTERN.sub("", command_text).strip()
            return {
                "action_type": "teach_lesson",
                "content": cleaned,
                "category": self._infer_category(cleaned),
            }

        lowered = command_text.lower()
        matched_service: str | None = None
        for alias, canonical in _SERVICE_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", lowered):
                matched_service = canonical
                break

        time_match = _TIME_RANGE_PATTERN.search(command_text)
        hours = (
            f"{time_match.group(1).replace('.', ':')} - {time_match.group(2).replace('.', ':')}"
            if time_match
            else None
        )

        status: str | None = None
        if any(w in lowered for w in ("maintenance", "bakım", "bakim")):
            status = "maintenance"
        elif any(w in lowered for w in ("close", "closed", "kapalı", "kapali", "kapat")):
            status = "closed"
        elif any(w in lowered for w in ("reopen", "open", "açık", "acik", "aç")):
            status = "open"
        elif any(w in lowered for w in ("schedule", "scheduled", "planlandı", "planlandi")):
            status = "scheduled"

        notes: str | None = None
        if "note:" in lowered or "notes:" in lowered:
            notes = re.split(r"notes?\s*:\s*", command_text, maxsplit=1, flags=re.IGNORECASE)[-1]
        elif (
            hours is None
            and status is not None
            and _SINGLE_TIME_BOUND_PATTERN.search(command_text)
        ):
            notes = command_text.strip()

        if matched_service and (hours is not None or status is not None or notes is not None):
            return {
                "action_type": "update_hotel_op",
                "service_key": matched_service,
                "hours": hours,
                "status": status,
                "notes": notes,
            }

        return {
            "action_type": "teach_lesson",
            "content": command_text,
            "category": self._infer_category(command_text),
        }

    def dispatch_admin_command(self, command_text: str) -> AdminCommandResult:
        """Parse and execute an admin natural-language rule update or knowledge correction."""
        cleaned = command_text.strip()
        if not cleaned:
            return AdminCommandResult(
                action_type="error",
                success=False,
                summary="Admin command cannot be empty.",
            )

        try:
            if self._admin_parser is not None:
                try:
                    parsed = self._admin_parser(cleaned)
                except Exception:
                    parsed = self._parse_admin_command_heuristic(cleaned)
            else:
                parsed = self._parse_admin_command_heuristic(cleaned)
            action = str(parsed.get("action_type", "teach_lesson"))

            if action == "update_hotel_op":
                service_key = str(parsed.get("service_key", "")).strip()
                updated_op = self.update_hotel_op(
                    service_key,
                    hours=parsed.get("hours"),
                    status=parsed.get("status"),
                    notes=parsed.get("notes"),
                )
                return AdminCommandResult(
                    action_type="update_hotel_op",
                    success=True,
                    summary=(
                        f"Updated {updated_op.display_name}: "
                        f"hours={updated_op.hours}, status={updated_op.status}."
                    ),
                    target_key=updated_op.service_key,
                    updated_op=updated_op,
                )

            if action == "teach_lesson":
                if self._knowledge_service is None:
                    return AdminCommandResult(
                        action_type="error",
                        success=False,
                        summary="KnowledgeService is not attached to HotelService.",
                    )
                content = str(parsed.get("content", cleaned)).strip()
                category = str(parsed.get("category", "general")).strip() or "general"
                doc = self._knowledge_service.record_admin_correction(
                    content,
                    category=category,
                )
                return AdminCommandResult(
                    action_type="teach_lesson",
                    success=True,
                    summary=f"Saved verified admin lesson ({doc.doc_id}) in category '{category}'.",
                    target_key=doc.doc_id,
                    lesson_id=doc.doc_id,
                )

            return AdminCommandResult(
                action_type="noop",
                success=True,
                summary="No operational or knowledge change required.",
            )
        except HotelOpsError as exc:
            return AdminCommandResult(
                action_type="error",
                success=False,
                summary=exc.message,
            )
