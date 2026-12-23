"""SQLite persistence repository for HotelOps Agent."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from config.settings import get_settings
from domain.exceptions import (
    GuestNotFoundError,
    RepositoryError,
    UnauthorizedRoomAccessError,
)
from domain.models import AgentLog, Feedback, Guest, HotelOp, Ticket, utc_now_iso

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS guests (
    room_number TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    check_in_date TEXT NOT NULL,
    check_out_date TEXT NOT NULL,
    late_checkout_eligible INTEGER NOT NULL DEFAULT 0,
    late_checkout_until TEXT,
    preferences TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS hotel_ops (
    service_key TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    hours TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    room_number TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'medium',
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    room_number TEXT,
    observation TEXT NOT NULL,
    tool_used TEXT NOT NULL DEFAULT 'none',
    action_taken TEXT NOT NULL,
    rating TEXT,
    correct_answer TEXT
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    log_id INTEGER,
    room_number TEXT NOT NULL,
    rating TEXT NOT NULL,
    correct_answer TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (log_id) REFERENCES agent_logs(id) ON DELETE SET NULL
);
"""


def _default_seed_guests() -> list[Guest]:
    """Return initial test guest records for rooms 101, 204, and 305."""
    return [
        Guest(
            room_number="101",
            full_name="Ahmet Yilmaz",
            check_in_date="2026-12-12",
            check_out_date="2026-12-16",
            late_checkout_eligible=True,
            late_checkout_until="14:00",
            preferences={"dietary": ["vegan"], "room": ["quiet floor"]},
        ),
        Guest(
            room_number="204",
            full_name="Elena Vance",
            check_in_date="2026-12-13",
            check_out_date="2026-12-15",
            late_checkout_eligible=False,
            late_checkout_until=None,
            preferences={"dietary": ["gluten-free"], "room": ["extra pillows"]},
        ),
        Guest(
            room_number="305",
            full_name="Marcus Chen",
            check_in_date="2026-12-14",
            check_out_date="2026-12-18",
            late_checkout_eligible=True,
            late_checkout_until="15:00",
            preferences={
                "dietary": ["nut allergy"],
                "room": ["hypoallergenic bedding", "high floor"],
            },
        ),
    ]


def _default_seed_hotel_ops() -> list[HotelOp]:
    """Return initial live operational hours for the 4 core hotel services."""
    now = utc_now_iso()
    return [
        HotelOp(
            service_key="breakfast",
            display_name="Breakfast Lounge",
            hours="07:00 - 10:30",
            status="open",
            notes="A la carte and buffet service on the Mezzanine floor; vegan options available.",
            updated_at=now,
        ),
        HotelOp(
            service_key="pool",
            display_name="Rooftop Infinity Pool",
            hours="07:00 - 22:00",
            status="open",
            notes="Heated to 29C. Towels and poolside refreshments provided.",
            updated_at=now,
        ),
        HotelOp(
            service_key="spa",
            display_name="Aurelia Thermal Spa",
            hours="09:00 - 21:00",
            status="open",
            notes="Advance reservation recommended for signature massage treatments.",
            updated_at=now,
        ),
        HotelOp(
            service_key="daily_events",
            display_name="Daily Events & Jazz Lounge",
            hours="18:30 - 23:00",
            status="scheduled",
            notes="Live acoustic jazz in the Atrium Lobby from 19:30 to 22:00.",
            updated_at=now,
        ),
    ]


class SQLiteRepository:
    """Pure CRUD repository for HotelOps SQLite persistence."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        """Initialize the repository with a target SQLite database path."""
        resolved = Path(db_path) if db_path is not None else get_settings().SQLITE_DB_PATH
        self.db_path = resolved
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a transaction-scoped SQLite connection and always close it."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise RepositoryError(f"SQLite operation failed: {exc}") from exc
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create all required tables if they do not already exist."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def seed_initial_data(self) -> None:
        """Idempotently seed initial guests and hotel_ops without overwriting live edits."""
        with self._connect() as conn:
            for guest in _default_seed_guests():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO guests (
                        room_number, full_name, check_in_date, check_out_date,
                        late_checkout_eligible, late_checkout_until, preferences
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        guest.room_number,
                        guest.full_name,
                        guest.check_in_date,
                        guest.check_out_date,
                        int(guest.late_checkout_eligible),
                        guest.late_checkout_until,
                        json.dumps(guest.preferences),
                    ),
                )

            for op in _default_seed_hotel_ops():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO hotel_ops (
                        service_key, display_name, hours, status, notes, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        op.service_key,
                        op.display_name,
                        op.hours,
                        op.status,
                        op.notes,
                        op.updated_at,
                    ),
                )

    def bootstrap(self) -> None:
        """Initialize the schema and apply idempotent seed data."""
        self.initialize_schema()
        self.seed_initial_data()

    # Guest CRUD
    @staticmethod
    def _row_to_guest(row: sqlite3.Row) -> Guest:
        return Guest(
            room_number=row["room_number"],
            full_name=row["full_name"],
            check_in_date=row["check_in_date"],
            check_out_date=row["check_out_date"],
            late_checkout_eligible=bool(row["late_checkout_eligible"]),
            late_checkout_until=row["late_checkout_until"],
            preferences=row["preferences"],
        )

    def get_guest_by_room(self, room_number: str) -> Guest | None:
        """Return a guest by room number, or None if not found."""
        cleaned = room_number.strip()
        if not cleaned:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM guests WHERE room_number = ?",
                (cleaned,),
            ).fetchone()
        return self._row_to_guest(row) if row is not None else None

    def list_guests(self) -> list[Guest]:
        """Return all guests ordered by room number."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM guests ORDER BY room_number ASC").fetchall()
        return [self._row_to_guest(row) for row in rows]

    def upsert_guest(self, guest: Guest) -> Guest:
        """Insert or update a guest record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO guests (
                    room_number, full_name, check_in_date, check_out_date,
                    late_checkout_eligible, late_checkout_until, preferences
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(room_number) DO UPDATE SET
                    full_name = excluded.full_name,
                    check_in_date = excluded.check_in_date,
                    check_out_date = excluded.check_out_date,
                    late_checkout_eligible = excluded.late_checkout_eligible,
                    late_checkout_until = excluded.late_checkout_until,
                    preferences = excluded.preferences
                """,
                (
                    guest.room_number,
                    guest.full_name,
                    guest.check_in_date,
                    guest.check_out_date,
                    int(guest.late_checkout_eligible),
                    guest.late_checkout_until,
                    json.dumps(guest.preferences),
                ),
            )
        return guest

    def update_guest_preferences(self, room_number: str, preferences: dict[str, Any]) -> Guest:
        """Update JSON preferences for an existing guest room."""
        room = room_number.strip()
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE guests SET preferences = ? WHERE room_number = ?",
                (json.dumps(preferences), room),
            )
            if cursor.rowcount == 0:
                raise GuestNotFoundError(
                    f"Guest room {room!r} was not found.",
                    details={"room_number": room},
                )
            row = conn.execute(
                "SELECT * FROM guests WHERE room_number = ?",
                (room,),
            ).fetchone()
        if row is None:
            raise GuestNotFoundError(f"Guest room {room!r} was not found.")
        return self._row_to_guest(row)

    # HotelOps CRUD
    @staticmethod
    def _row_to_hotel_op(row: sqlite3.Row) -> HotelOp:
        return HotelOp(
            service_key=row["service_key"],
            display_name=row["display_name"],
            hours=row["hours"],
            status=row["status"],
            notes=row["notes"],
            updated_at=row["updated_at"],
        )

    def get_hotel_op(self, service_key: str) -> HotelOp | None:
        """Return a single live hotel operation entry by key."""
        cleaned = service_key.strip().lower()
        if not cleaned:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM hotel_ops WHERE service_key = ?",
                (cleaned,),
            ).fetchone()
        return self._row_to_hotel_op(row) if row is not None else None

    def list_hotel_ops(self) -> list[HotelOp]:
        """Return all hotel operation entries ordered by service key."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM hotel_ops ORDER BY service_key ASC").fetchall()
        return [self._row_to_hotel_op(row) for row in rows]

    def upsert_hotel_op(self, op: HotelOp) -> HotelOp:
        """Insert or update a hotel operation entry."""
        updated = op.model_copy(update={"updated_at": utc_now_iso()})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO hotel_ops (
                    service_key, display_name, hours, status, notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(service_key) DO UPDATE SET
                    display_name = excluded.display_name,
                    hours = excluded.hours,
                    status = excluded.status,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (
                    updated.service_key,
                    updated.display_name,
                    updated.hours,
                    updated.status,
                    updated.notes,
                    updated.updated_at,
                ),
            )
        return updated

    def update_hotel_op(
        self,
        service_key: str,
        *,
        hours: str | None = None,
        status: str | None = None,
        notes: str | None = None,
    ) -> HotelOp:
        """Update specific fields of an existing hotel operation row."""
        key = service_key.strip().lower()
        existing = self.get_hotel_op(key)
        if existing is None:
            raise RepositoryError(
                f"Hotel operation {key!r} does not exist.",
                details={"service_key": key},
            )
        updated = HotelOp(
            service_key=existing.service_key,
            display_name=existing.display_name,
            hours=hours if hours is not None else existing.hours,
            status=status if status is not None else existing.status,  # type: ignore[arg-type]
            notes=notes if notes is not None else existing.notes,
            updated_at=utc_now_iso(),
        )
        return self.upsert_hotel_op(updated)

    # Tickets CRUD
    @staticmethod
    def _row_to_ticket(row: sqlite3.Row) -> Ticket:
        return Ticket(
            id=int(row["id"]),
            room_number=row["room_number"],
            category=row["category"],
            description=row["description"],
            priority=row["priority"],
            status=row["status"],
            created_at=row["created_at"],
        )

    def create_ticket(self, ticket: Ticket) -> Ticket:
        """Insert a new housekeeping or maintenance ticket."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO tickets (
                    room_number, category, description, priority, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket.room_number,
                    ticket.category,
                    ticket.description,
                    ticket.priority,
                    ticket.status,
                    ticket.created_at,
                ),
            )
            ticket_id = cursor.lastrowid
        return ticket.model_copy(update={"id": int(ticket_id) if ticket_id is not None else None})

    def get_ticket(self, ticket_id: int) -> Ticket | None:
        """Fetch a ticket by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return self._row_to_ticket(row) if row is not None else None

    def list_tickets(
        self,
        *,
        room_number: str | None = None,
        status: str | None = None,
    ) -> list[Ticket]:
        """List tickets optionally filtered by room number and/or status."""
        clauses: list[str] = []
        params: list[Any] = []
        if room_number is not None:
            clauses.append("room_number = ?")
            params.append(room_number.strip())
        if status is not None:
            clauses.append("status = ?")
            params.append(status.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM tickets {where_sql} ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [self._row_to_ticket(row) for row in rows]

    def update_ticket_status(self, ticket_id: int, status: str) -> Ticket:
        """Update the status of an existing ticket."""
        validated = Ticket(
            id=ticket_id,
            room_number="000",
            description="status-validation",
            status=status,  # type: ignore[arg-type]
        )
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE tickets SET status = ? WHERE id = ?",
                (validated.status, ticket_id),
            )
            if cursor.rowcount == 0:
                raise RepositoryError(
                    f"Ticket {ticket_id} was not found.",
                    details={"ticket_id": ticket_id},
                )
            row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        if row is None:
            raise RepositoryError(f"Ticket {ticket_id} was not found.")
        return self._row_to_ticket(row)

    # Agent Logs & Feedback CRUD
    @staticmethod
    def _row_to_agent_log(row: sqlite3.Row) -> AgentLog:
        return AgentLog(
            id=int(row["id"]),
            timestamp=row["timestamp"],
            room_number=row["room_number"],
            observation=row["observation"],
            tool_used=row["tool_used"],
            action_taken=row["action_taken"],
            rating=row["rating"],
            correct_answer=row["correct_answer"],
        )

    def create_agent_log(self, log: AgentLog) -> AgentLog:
        """Persist a PEAS Observation -> Tool -> Action log entry."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO agent_logs (
                    timestamp, room_number, observation, tool_used,
                    action_taken, rating, correct_answer
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.timestamp,
                    log.room_number,
                    log.observation,
                    log.tool_used,
                    log.action_taken,
                    log.rating,
                    log.correct_answer,
                ),
            )
            log_id = cursor.lastrowid
        return log.model_copy(update={"id": int(log_id) if log_id is not None else None})

    def get_agent_log(self, log_id: int) -> AgentLog | None:
        """Fetch an agent log entry by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM agent_logs WHERE id = ?", (log_id,)).fetchone()
        return self._row_to_agent_log(row) if row is not None else None

    def list_agent_logs(
        self,
        limit: int = 50,
        *,
        room_number: str | None = None,
    ) -> list[AgentLog]:
        """List recent agent logs ordered newest first, optionally filtered by room."""
        safe_limit = max(1, min(limit, 500))
        clauses: list[str] = []
        params: list[Any] = []
        if room_number is not None and room_number.strip():
            clauses.append("room_number = ?")
            params.append(room_number.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM agent_logs {where_sql} ORDER BY id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._row_to_agent_log(row) for row in rows]

    def count_agent_logs(self) -> int:
        """Return total number of rows in `agent_logs`."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM agent_logs").fetchone()
        return int(row[0]) if row is not None else 0

    def update_agent_log_feedback(
        self,
        log_id: int,
        rating: str,
        correct_answer: str | None = None,
    ) -> None:
        """Update rating and optional correction on an existing agent log."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE agent_logs
                SET rating = ?, correct_answer = COALESCE(?, correct_answer)
                WHERE id = ?
                """,
                (rating, correct_answer, log_id),
            )
            if cursor.rowcount == 0:
                raise RepositoryError(
                    f"Agent log {log_id} was not found.",
                    details={"log_id": log_id},
                )

    def create_feedback(self, fb: Feedback) -> Feedback:
        """Persist guest feedback and mirror rating/correction to the linked agent log."""
        with self._connect() as conn:
            if fb.log_id is not None:
                log_row = conn.execute(
                    "SELECT room_number FROM agent_logs WHERE id = ?",
                    (fb.log_id,),
                ).fetchone()
                if log_row is None:
                    raise RepositoryError(
                        f"Agent log {fb.log_id} was not found.",
                        details={"log_id": fb.log_id},
                    )
                log_room = log_row["room_number"]
                if log_room and str(log_room).strip() != fb.room_number:
                    raise UnauthorizedRoomAccessError(
                        f"Room {fb.room_number!r} cannot modify feedback "
                        f"for room {log_room!r}.",
                        details={
                            "room_number": fb.room_number,
                            "log_room_number": str(log_room),
                        },
                    )
            cursor = conn.execute(
                """
                INSERT INTO feedback (log_id, room_number, rating, correct_answer, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (fb.log_id, fb.room_number, fb.rating, fb.correct_answer, fb.created_at),
            )
            fb_id = cursor.lastrowid
            if fb.log_id is not None:
                conn.execute(
                    """
                    UPDATE agent_logs
                    SET rating = ?, correct_answer = COALESCE(?, correct_answer)
                    WHERE id = ?
                    """,
                    (fb.rating, fb.correct_answer, fb.log_id),
                )
        return fb.model_copy(update={"id": int(fb_id) if fb_id is not None else None})

    def list_feedback(
        self,
        limit: int = 50,
        *,
        room_number: str | None = None,
    ) -> list[Feedback]:
        """List recent guest feedback records ordered newest first."""
        safe_limit = max(1, min(limit, 500))
        clauses: list[str] = []
        params: list[Any] = []
        if room_number is not None and room_number.strip():
            clauses.append("room_number = ?")
            params.append(room_number.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM feedback {where_sql} ORDER BY id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [
            Feedback(
                id=int(row["id"]),
                log_id=int(row["log_id"]) if row["log_id"] is not None else None,
                room_number=row["room_number"],
                rating=row["rating"],
                correct_answer=row["correct_answer"],
                created_at=row["created_at"],
            )
            for row in rows
        ]
