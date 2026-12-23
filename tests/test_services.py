"""Hotel and knowledge service tests."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

from config.settings import APP_DIR
from domain.exceptions import (
    GuestNotFoundError,
    HotelOpsError,
    RepositoryError,
    UnauthorizedRoomAccessError,
)
from repositories.sqlite_repo import SQLiteRepository
from repositories.vector_repo import LEARNED_LESSONS_COLLECTION, VectorRepository
from services.hotel_service import HotelService
from services.knowledge_service import KnowledgeService
from tests.test_storage import DeterministicTestEmbeddings


@pytest.fixture()
def isolated_services(
    tmp_path: Path,
) -> Iterator[tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository]]:
    """Provide isolated SQLite + ChromaDB + Service instances per test."""
    sqlite_repo = SQLiteRepository(db_path=tmp_path / "services_hotelops.db")
    sqlite_repo.bootstrap()
    vector_repo = VectorRepository(
        persist_dir=tmp_path / "services_chroma",
        embedding_function=DeterministicTestEmbeddings(),
    )
    knowledge_svc = KnowledgeService(vector_repo=vector_repo, auto_seed_on_empty=True)
    hotel_svc = HotelService(
        sqlite_repo=sqlite_repo,
        knowledge_service=knowledge_svc,
        auto_bootstrap=False,
    )
    try:
        yield hotel_svc, knowledge_svc, sqlite_repo, vector_repo
    finally:
        knowledge_svc.close()


def test_layer3_import_boundaries() -> None:
    """Ensure services/ never imports from agent/, ui/, or streamlit."""
    forbidden = {"agent", "ui", "streamlit"}
    for py_file in (APP_DIR / "services").glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in forbidden, f"{py_file.name} must not import {top_pkg}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in forbidden, f"{py_file.name} must not import from {top_pkg}"


def test_room_verification_and_impersonation_rejection(
    isolated_services: tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository],
) -> None:
    """Verify exact/natural-language room verification and non-leaking rejection."""
    hotel_svc, _, _, _ = isolated_services

    guest_101 = hotel_svc.verify_guest("101", "Ahmet Yilmaz")
    assert guest_101.room_number == "101"
    assert guest_101.full_name == "Ahmet Yilmaz"

    guest_204 = hotel_svc.verify_guest("Room 204", "elena")
    assert guest_204.room_number == "204"
    assert guest_204.full_name == "Elena Vance"

    with pytest.raises(GuestNotFoundError):
        hotel_svc.verify_guest("999", "Nobody")

    with pytest.raises(UnauthorizedRoomAccessError) as exc_wrong:
        hotel_svc.verify_guest("204", "Ahmet Yilmaz")
    assert "Elena" not in str(exc_wrong.value)
    assert "Vance" not in str(exc_wrong.value)

    with pytest.raises(UnauthorizedRoomAccessError) as exc_partial:
        hotel_svc.verify_guest("204", "Elena Smith")
    assert "Vance" not in str(exc_partial.value)

    with pytest.raises(UnauthorizedRoomAccessError):
        hotel_svc.verify_guest("204", "   ")

    # Mid-session cross-room switch must be rejected
    with pytest.raises(UnauthorizedRoomAccessError):
        hotel_svc.verify_guest("204", "Elena Vance", active_verified_room="101")


def test_strict_room_isolation_across_service_methods(
    isolated_services: tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository],
) -> None:
    """Ensure unverified and cross-room calls are blocked across all guest-scoped methods."""
    hotel_svc, _, _, _ = isolated_services

    # Unverified session
    for unverified in ("", "   ", None):
        with pytest.raises(UnauthorizedRoomAccessError):
            hotel_svc.save_guest_preference(
                verified_room=unverified,
                category="dietary",
                preference="oat milk",
            )
        with pytest.raises(UnauthorizedRoomAccessError):
            hotel_svc.create_ticket(
                verified_room=unverified,
                description="Need fresh towels",
            )
        with pytest.raises(UnauthorizedRoomAccessError):
            hotel_svc.check_booking(verified_room=unverified)
        with pytest.raises(UnauthorizedRoomAccessError):
            hotel_svc.get_guest_profile(verified_room=unverified)
        with pytest.raises(UnauthorizedRoomAccessError):
            hotel_svc.list_tickets(verified_room=unverified)

    # Cross-room access (Room 101 trying to touch Room 204)
    with pytest.raises(UnauthorizedRoomAccessError):
        hotel_svc.save_guest_preference(
            verified_room="101",
            requested_room="204",
            category="dietary",
            preference="oat milk",
        )
    with pytest.raises(UnauthorizedRoomAccessError):
        hotel_svc.create_ticket(
            verified_room="101",
            requested_room="204",
            description="Send towels to 204",
        )
    with pytest.raises(UnauthorizedRoomAccessError):
        hotel_svc.check_booking(verified_room="101", requested_room="204")
    with pytest.raises(UnauthorizedRoomAccessError):
        hotel_svc.get_guest_profile(verified_room="101", requested_room="204")
    with pytest.raises(UnauthorizedRoomAccessError):
        hotel_svc.list_tickets(verified_room="101", room_number="204", admin_override=False)
    with pytest.raises(UnauthorizedRoomAccessError):
        hotel_svc.submit_feedback(
            room_number="204",
            rating="up",
            verified_room="101",
        )


def test_guest_preference_persistence_and_deduplication(
    isolated_services: tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository],
) -> None:
    """Verify preference persistence, case-insensitive deduplication, and booking details."""
    hotel_svc, _, _, _ = isolated_services

    updated = hotel_svc.save_guest_preference(
        verified_room="101",
        category="dietary",
        preference="oat milk",
    )
    assert updated.preferences["dietary"] == ["vegan", "oat milk"]

    # Case-insensitive duplicate should not append again
    deduped = hotel_svc.save_guest_preference(
        verified_room="101",
        category="dietary",
        preference="Oat Milk",
    )
    assert deduped.preferences["dietary"] == ["vegan", "oat milk"]

    booking = hotel_svc.check_booking(verified_room="101")
    assert booking["room_number"] == "101"
    assert booking["late_checkout_eligible"] is True
    assert booking["late_checkout_until"] == "14:00"
    assert booking["preferences"]["dietary"] == ["vegan", "oat milk"]


def test_live_hotel_ops_updates_and_aliases(
    isolated_services: tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository],
) -> None:
    """Verify live hotel_ops listing, alias resolution, and updates."""
    hotel_svc, _, _, _ = isolated_services

    ops = hotel_svc.list_hotel_ops()
    assert len(ops) == 4

    assert hotel_svc.get_hotel_op("kahvaltı").service_key == "breakfast"
    assert hotel_svc.get_hotel_op("havuz").service_key == "pool"
    assert hotel_svc.get_hotel_op("events").service_key == "daily_events"

    updated = hotel_svc.update_hotel_op(
        "breakfast",
        hours="06:30 - 11:00",
        notes="Early opening",
    )
    assert updated.hours == "06:30 - 11:00"
    assert updated.notes == "Early opening"

    with pytest.raises(RepositoryError):
        hotel_svc.get_hotel_op("nonexistent_service")


def test_ticket_lifecycle_guest_vs_admin(
    isolated_services: tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository],
) -> None:
    """Verify ticket creation, room-scoped vs admin listing, and completion."""
    hotel_svc, _, _, _ = isolated_services

    t_204 = hotel_svc.create_ticket(
        verified_room="204",
        category="housekeeping",
        description="Two extra hypoallergenic pillows",
        priority="high",
    )
    t_101 = hotel_svc.create_ticket(
        verified_room="101",
        category="maintenance",
        description="AC thermostat unresponsive",
        priority="urgent",
    )
    assert t_204.status == "open"
    assert t_204.id is not None
    assert t_101.id is not None

    guest_tickets = hotel_svc.list_tickets(verified_room="204")
    assert [t.room_number for t in guest_tickets] == ["204"]

    all_tickets = hotel_svc.list_tickets(admin_override=True)
    assert len(all_tickets) == 2

    completed = hotel_svc.complete_ticket(t_204.id)
    assert completed.status == "completed"


def test_learned_lessons_priority_and_topical_guard(
    isolated_services: tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository],
) -> None:
    """Verify admin corrections outrank static docs only when topically relevant."""
    _, knowledge_svc, _, _ = isolated_services
    knowledge_svc.bootstrap()

    knowledge_svc.record_admin_correction(
        "Vegan breakfast buffet now serves warm tofu scramble and almond croissants from 07:00.",
        category="dining",
    )

    breakfast_hits = knowledge_svc.search("vegan breakfast options", top_k=3)
    assert len(breakfast_hits) >= 1
    assert breakfast_hits[0].source == "admin_correction"

    # Unrelated admin correction must not hijack unrelated queries
    knowledge_svc.record_admin_correction(
        "Valet EV charger #2 is offline today.",
        category="policy",
    )
    room_service_hits = knowledge_svc.search("dining room service sea bass menu", top_k=3)
    assert len(room_service_hits) >= 1
    assert room_service_hits[0].doc_id == "dining_room_service_menu"


def test_admin_natural_language_dispatcher_and_feedback_learning(
    isolated_services: tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository],
) -> None:
    """Verify NL admin command routing and PII-scrubbed feedback learning."""
    hotel_svc, knowledge_svc, _, vector_repo = isolated_services

    res_hours = hotel_svc.dispatch_admin_command("Change breakfast hours to 06:45 - 11:15")
    assert res_hours.success is True
    assert res_hours.action_type == "update_hotel_op"
    assert res_hours.target_key == "breakfast"
    assert hotel_svc.get_hotel_op("breakfast").hours == "06:45 - 11:15"

    res_close = hotel_svc.dispatch_admin_command("Close the pool for maintenance")
    assert res_close.success is True
    assert res_close.action_type == "update_hotel_op"
    assert hotel_svc.get_hotel_op("pool").status == "maintenance"

    res_lesson = hotel_svc.dispatch_admin_command(
        "Correction: Complimentary late check-out on Sundays extends until 15:30 for VIP suites."
    )
    assert res_lesson.success is True
    assert res_lesson.action_type == "teach_lesson"
    assert res_lesson.lesson_id is not None
    assert vector_repo.count(LEARNED_LESSONS_COLLECTION) == 1

    res_empty = hotel_svc.dispatch_admin_command("   ")
    assert res_empty.success is False
    assert res_empty.action_type == "error"

    # Feedback learning with PII scrubbing
    log_info = hotel_svc.record_agent_log(
        room_number="101",
        observation="Room 101 asking about pet weight limit",
        tool_used="search_docs",
        action_taken="Pets up to 8kg",
    )
    assert log_info.id is not None

    hotel_svc.submit_feedback(
        room_number="101",
        verified_room="101",
        log_id=log_info.id,
        rating="down",
        correct_answer="Pets up to 10 kg are welcome on Floor 2 for Room 101.",
    )
    assert vector_repo.count(LEARNED_LESSONS_COLLECTION) == 2
    learned_hits = knowledge_svc.search("pet weight limit Floor 2", top_k=3)
    assert any("10 kg" in doc.content for doc in learned_hits)
    for doc in learned_hits:
        assert "101" not in doc.content

    # Down feedback without correct_answer adds 0 lessons
    before_count = vector_repo.count(LEARNED_LESSONS_COLLECTION)
    hotel_svc.submit_feedback(
        room_number="101",
        verified_room="101",
        log_id=log_info.id,
        rating="down",
        correct_answer=None,
    )
    assert vector_repo.count(LEARNED_LESSONS_COLLECTION) == before_count

    # Up feedback on private create_ticket tool adds 0 shared lessons
    log_ticket = hotel_svc.record_agent_log(
        room_number="101",
        observation="Room 101 requested extra pillows",
        tool_used="create_ticket",
        action_taken="Created ticket #1",
    )
    hotel_svc.submit_feedback(
        room_number="101",
        verified_room="101",
        log_id=log_ticket.id,
        rating="up",
    )
    assert vector_repo.count(LEARNED_LESSONS_COLLECTION) == before_count


def test_service_validation_translation_and_admin_fallback(
    isolated_services: tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository],
) -> None:
    """Verify Pydantic validation errors translate to HotelOpsError and parser falls back."""
    hotel_svc, _, sqlite_repo, vector_repo = isolated_services

    with pytest.raises(HotelOpsError):
        hotel_svc.update_hotel_op("breakfast", hours="   ")

    with pytest.raises(HotelOpsError):
        hotel_svc.create_ticket(
            verified_room="101",
            description="Need towels",
            category="invalid_category",
        )

    def _failing_parser(_: str) -> dict[str, object]:
        raise RuntimeError("Simulated Gemini outage")

    resilient_svc = HotelService(
        sqlite_repo=sqlite_repo,
        knowledge_service=isolated_services[1],
        admin_parser=_failing_parser,
        auto_bootstrap=False,
    )
    res = resilient_svc.dispatch_admin_command("Change spa hours to 10:00 - 22:00")
    assert res.success is True
    assert res.action_type == "update_hotel_op"
    assert resilient_svc.get_hotel_op("spa").hours == "10:00 - 22:00"

    log = resilient_svc.record_agent_log(
        room_number="101",
        observation="What time does the spa close?",
        tool_used="get_hotel_info",
        action_taken="Spa closes at 21:00.",
    )
    assert log.id is not None
    resilient_svc.record_admin_log_correction(
        log_id=log.id,
        correction_text="Spa is open until 22:00 on weekdays.",
    )
    updated_log = sqlite_repo.get_agent_log(log.id)
    assert updated_log is not None
    assert updated_log.correct_answer == "Spa is open until 22:00 on weekdays."
    assert vector_repo.count(LEARNED_LESSONS_COLLECTION) == 1

    # Demo admin authentication checks
    assert resilient_svc.authenticate_admin("demo", "demo") is True
    assert resilient_svc.authenticate_admin(" demo ", "demo") is True
    assert resilient_svc.authenticate_admin("demo", "wrong") is False
    assert resilient_svc.authenticate_admin("admin", "demo") is False
    assert resilient_svc.authenticate_admin("", "demo") is False
    assert resilient_svc.authenticate_admin("demo", "") is False


def test_single_time_boundary_admin_command_and_log_count(
    isolated_services: tuple[HotelService, KnowledgeService, SQLiteRepository, VectorRepository],
) -> None:
    """Single-time maintenance commands preserve hours and store timing in notes."""
    hotel_svc, _, _, _ = isolated_services

    res = hotel_svc.dispatch_admin_command("Pool is closed until 14:00 for maintenance")
    assert res.success is True
    assert res.action_type == "update_hotel_op"
    pool_op = hotel_svc.get_hotel_op("pool")
    assert pool_op.status == "maintenance"
    assert pool_op.hours == "07:00 - 22:00"
    assert "until 14:00" in pool_op.notes

    assert hotel_svc.count_agent_logs() == 0
    hotel_svc.record_agent_log(
        room_number="101",
        observation="Pool status?",
        tool_used="none",
        action_taken="Pool is closed until 14:00 for maintenance.",
    )
    assert hotel_svc.count_agent_logs() == 1
