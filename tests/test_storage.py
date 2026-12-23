"""Storage, settings, and domain tests."""

from __future__ import annotations

import ast
import math
import os
import re
import sqlite3
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from pydantic import ValidationError

from config.settings import APP_DIR, Settings, get_settings
from domain.exceptions import (
    AgentExecutionError,
    GuestNotFoundError,
    HotelOpsError,
    KnowledgeBaseError,
    RepositoryError,
    UnauthorizedRoomAccessError,
)
from domain.models import (
    AdminCommandResult,
    AgentLog,
    Feedback,
    Guest,
    HotelOp,
    KnowledgeDocument,
    Ticket,
)
from repositories.sqlite_repo import SQLiteRepository
from repositories.vector_repo import (
    HOTEL_KNOWLEDGE_COLLECTION,
    LEARNED_LESSONS_COLLECTION,
    VectorRepository,
)


class DeterministicTestEmbeddings(Embeddings):
    """Offline deterministic 32-dim embeddings for repeatable ChromaDB tests."""

    _KEYWORDS: tuple[str, ...] = (
        "breakfast",
        "vegan",
        "gluten",
        "pool",
        "spa",
        "checkout",
        "pillow",
        "room_service",
        "jazz",
        "policy",
        "correction",
        "dining",
        "hours",
        "maintenance",
        "housekeeping",
        "allergy",
    )

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0] * 32
        for idx, keyword in enumerate(self._KEYWORDS):
            if keyword in lowered:
                vec[idx] += 3.0
        for i in range(max(1, len(lowered) - 2)):
            trigram = lowered[i : i + 3]
            bucket = 16 + (sum(ord(ch) for ch in trigram) % 16)
            vec[bucket] += 0.25
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents deterministically."""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query deterministically."""
        return self._embed(text)


def test_layer1_and_layer2_import_boundaries() -> None:
    """Ensure strict one-way dependency rules for Layer 1 and Layer 2."""
    layer1_forbidden = {"repositories", "services", "agent", "ui"}
    layer2_forbidden = {"services", "agent", "ui"}

    for layer_dir, forbidden in (
        (APP_DIR / "config", layer1_forbidden),
        (APP_DIR / "domain", layer1_forbidden),
        (APP_DIR / "repositories", layer2_forbidden),
    ):
        for py_file in layer_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_pkg = alias.name.split(".")[0]
                        assert top_pkg not in forbidden, (
                            f"{py_file.name} must not import {top_pkg}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top_pkg = node.module.split(".")[0]
                    assert top_pkg not in forbidden, (
                        f"{py_file.name} must not import from {top_pkg}"
                    )


def test_settings_defaults_and_path_normalization() -> None:
    """Verify Settings defaults and relative path normalization under App/."""
    s1 = Settings(
        GEMINI_API_KEY="",
        SQLITE_DB_PATH="data/hotelops.db",  # type: ignore[arg-type]
        CHROMA_PERSIST_DIR="App/data/chroma_db",  # type: ignore[arg-type]
    )
    assert s1.SQLITE_DB_PATH == (APP_DIR / "data" / "hotelops.db").resolve()
    assert s1.CHROMA_PERSIST_DIR == (APP_DIR / "data" / "chroma_db").resolve()
    assert s1.GEMINI_CHAT_MODEL == "gemini-3.6-flash"
    assert s1.GEMINI_EMBEDDING_MODEL == "models/gemini-embedding-001"
    assert s1.MAX_AGENT_ITERATIONS == 6
    assert s1.MAX_REFLECTION_RETRIES == 2
    assert s1.has_gemini_api_key is False

    s2 = Settings(GEMINI_API_KEY="your_gemini_api_key_here")
    assert s2.has_gemini_api_key is False

    s3 = Settings(GEMINI_API_KEY="test_configured_gemini_key_placeholder")
    assert s3.has_gemini_api_key is True


def test_configure_langsmith_env_agent_addressing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify LangSmith endpoint and agent-addressing env propagation."""
    for var in (
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_AGENT_ID",
        "LANGSMITH_AGENT_ENVIRONMENT",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
        "LANGCHAIN_SESSION",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("LANGSMITH_PROJECT", "Legacy-Project")
    monkeypatch.setenv("LANGCHAIN_PROJECT", "Legacy-Project")
    monkeypatch.setenv("LANGCHAIN_SESSION", "Legacy-Session")

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        LANGSMITH_TRACING=True,
        LANGSMITH_API_KEY="test_langsmith_key_placeholder",
        LANGSMITH_ENDPOINT="https://api.smith.langchain.com",
        LANGSMITH_AGENT_ID="hotelops",
        LANGSMITH_AGENT_ENVIRONMENT="local",
    )
    cfg.configure_langsmith_env()

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://api.smith.langchain.com"
    assert os.environ["LANGSMITH_AGENT_ID"] == "hotelops"
    assert os.environ["LANGSMITH_AGENT_ENVIRONMENT"] == "local"
    assert "LANGSMITH_PROJECT" not in os.environ
    assert "LANGCHAIN_PROJECT" not in os.environ
    assert "LANGCHAIN_SESSION" not in os.environ


def test_no_hardcoded_api_keys() -> None:
    """Verify no Google or LangSmith API keys are hardcoded in Python source files."""
    assert Settings.model_fields["GEMINI_API_KEY"].default == ""
    assert Settings.model_fields["LANGSMITH_API_KEY"].default == ""

    secret_patterns = (
        re.compile(r"AIza[0-9A-Za-z_-]{10,}"),
        re.compile(r"lsv2_[a-z]+_[0-9A-Za-z_-]{10,}"),
    )
    for py_file in APP_DIR.rglob("*.py"):
        if any(part in {"venv", ".pytest_cache", "__pycache__"} for part in py_file.parts):
            continue
        content = py_file.read_text(encoding="utf-8")
        for pattern in secret_patterns:
            assert pattern.search(content) is None, (
                f"Potential hardcoded API key detected in {py_file}"
            )


def test_domain_models_and_exceptions() -> None:
    """Verify Pydantic v2 models, JSON preference decoding, and exception hierarchy."""
    for exc_cls in (
        GuestNotFoundError,
        UnauthorizedRoomAccessError,
        RepositoryError,
        KnowledgeBaseError,
        AgentExecutionError,
    ):
        assert issubclass(exc_cls, HotelOpsError)

    guest = Guest(
        room_number="101",
        full_name="Ahmet Yilmaz",
        check_in_date="2026-12-12",
        check_out_date="2026-12-16",
        late_checkout_eligible=True,
        late_checkout_until="14:00",
        preferences='{"dietary": ["vegan"]}',  # type: ignore[arg-type]
    )
    assert guest.preferences == {"dietary": ["vegan"]}

    fb_up = Feedback(room_number="101", rating="👍")  # type: ignore[arg-type]
    fb_down = Feedback(room_number="101", rating="👎")  # type: ignore[arg-type]
    assert fb_up.rating == "up"
    assert fb_down.rating == "down"

    op = HotelOp(service_key="pool", display_name="Pool", hours="07:00 - 22:00")
    ticket = Ticket(room_number="101", description="Extra towels needed")
    log = AgentLog(room_number="101", observation="Asked for towels", action_taken="Created ticket")
    cmd = AdminCommandResult(action_type="noop", success=True, summary="No change")
    doc = KnowledgeDocument(
        doc_id="d1",
        content="Pool is open",
        source="admin",
        category="amenities",
        doc_type="policy",
    )
    assert op.status == "open"
    assert ticket.status == "open"
    assert log.tool_used == "none"
    assert cmd.success is True
    assert doc.doc_id == "d1"


def test_sqlite_schema_and_idempotent_seed(tmp_path: Path) -> None:
    """Verify SQLite table creation, 3 seeded guests, 4 hotel_ops rows, and idempotency."""
    db_path = tmp_path / "hotelops.db"
    repo = SQLiteRepository(db_path=db_path)
    repo.bootstrap()

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {"guests", "hotel_ops", "tickets", "feedback", "agent_logs"}.issubset(tables)

    guests = repo.list_guests()
    assert len(guests) == 3
    assert {g.room_number for g in guests} == {"101", "204", "305"}
    guest_101 = repo.get_guest_by_room("101")
    assert guest_101 is not None
    assert isinstance(guest_101.preferences, dict)
    assert "vegan" in guest_101.preferences.get("dietary", [])

    ops = repo.list_hotel_ops()
    assert len(ops) == 4
    assert {op.service_key for op in ops} == {"breakfast", "pool", "spa", "daily_events"}

    # Update breakfast hours and ensure re-bootstrapping does NOT overwrite live edits
    repo.update_hotel_op("breakfast", hours="06:30 - 11:00", notes="Extended weekend")
    repo.bootstrap()

    assert len(repo.list_guests()) == 3
    assert len(repo.list_hotel_ops()) == 4
    breakfast = repo.get_hotel_op("breakfast")
    assert breakfast is not None
    assert breakfast.hours == "06:30 - 11:00"
    assert breakfast.notes == "Extended weekend"


def test_sqlite_crud_operations(tmp_path: Path) -> None:
    """Verify SQLite CRUD operations for guests, tickets, agent_logs, and feedback."""
    repo = SQLiteRepository(db_path=tmp_path / "hotelops_crud.db")
    repo.bootstrap()

    updated = repo.update_guest_preferences("101", {"dietary": ["vegan", "no-garlic"]})
    assert updated.preferences["dietary"] == ["vegan", "no-garlic"]

    with pytest.raises(GuestNotFoundError):
        repo.update_guest_preferences("999", {"dietary": ["vegan"]})

    created_ticket = repo.create_ticket(
        Ticket(
            room_number="204",
            category="housekeeping",
            description="Need two feather-free pillows",
            priority="high",
        )
    )
    assert created_ticket.id is not None
    tickets = repo.list_tickets(room_number="204")
    assert len(tickets) == 1
    assert tickets[0].status == "open"

    completed = repo.update_ticket_status(created_ticket.id, "completed")
    assert completed.status == "completed"

    log_entry = repo.create_agent_log(
        AgentLog(
            room_number="101",
            observation="Guest asked for vegan breakfast hours",
            tool_used="get_hotel_info",
            action_taken="Returned 07:00 - 10:30",
        )
    )
    assert log_entry.id is not None

    fb = repo.create_feedback(
        Feedback(
            log_id=log_entry.id,
            room_number="101",
            rating="down",
            correct_answer="Vegan station opens at 07:00 until 10:30.",
        )
    )
    assert fb.id is not None

    refreshed_log = repo.get_agent_log(log_entry.id)
    assert refreshed_log is not None
    assert refreshed_log.rating == "down"
    assert refreshed_log.correct_answer == "Vegan station opens at 07:00 until 10:30."


def test_chromadb_seed_insert_and_query_mock(tmp_path: Path) -> None:
    """Verify ChromaDB seeding, idempotency, metadata, query, and persistence."""
    chroma_dir = tmp_path / "chroma_db"
    embeddings = DeterministicTestEmbeddings()

    repo = VectorRepository(persist_dir=chroma_dir, embedding_function=embeddings)
    try:
        inserted = repo.seed_initial_knowledge()
        assert inserted >= 6
        assert repo.count(HOTEL_KNOWLEDGE_COLLECTION) >= 6

        # Idempotent re-seed inserts 0 duplicates
        assert repo.seed_initial_knowledge() == 0

        # Empty collection returns empty list safely
        assert repo.query_collection(LEARNED_LESSONS_COLLECTION, "breakfast", top_k=3) == []

        # Insert an admin correction into learned_lessons
        lesson = KnowledgeDocument(
            doc_id="lesson_breakfast_vegan_01",
            content="Admin correction: Vegan breakfast buffet includes oat milk and tofu scramble.",
            source="admin_correction",
            category="dining",
            doc_type="correction",
        )
        repo.upsert_documents(LEARNED_LESSONS_COLLECTION, [lesson])

        results = repo.query_collection(
            LEARNED_LESSONS_COLLECTION,
            "breakfast vegan options",
            top_k=3,
            where={"category": "dining"},
        )
        assert len(results) == 1
        assert results[0].doc_id == "lesson_breakfast_vegan_01"
        assert results[0].source == "admin_correction"
        assert results[0].category == "dining"
        assert results[0].doc_type == "correction"
        assert results[0].updated_at
        assert results[0].score is not None
    finally:
        repo.close()

    # Re-open on same persist directory to verify persistence
    reopened = VectorRepository(persist_dir=chroma_dir, embedding_function=embeddings)
    try:
        assert reopened.count(HOTEL_KNOWLEDGE_COLLECTION) >= 6
        assert reopened.count(LEARNED_LESSONS_COLLECTION) == 1
        persisted = reopened.get_document(LEARNED_LESSONS_COLLECTION, "lesson_breakfast_vegan_01")
        assert persisted is not None
        assert "oat milk" in persisted.content
    finally:
        reopened.close()


def test_vector_repo_requires_api_key_without_injected_embeddings(tmp_path: Path) -> None:
    """Ensure missing GEMINI_API_KEY raises KnowledgeBaseError when embedding."""
    settings = Settings(GEMINI_API_KEY="", CHROMA_PERSIST_DIR=tmp_path / "chroma_no_key")
    repo = VectorRepository(
        persist_dir=tmp_path / "chroma_no_key",
        embedding_function=None,
        settings=settings,
    )
    try:
        doc = KnowledgeDocument(
            doc_id="no_key_doc",
            content="Pool hours are 07:00 - 22:00.",
            source="test",
            category="amenities",
            doc_type="policy",
        )
        with pytest.raises(KnowledgeBaseError):
            repo.upsert_documents(HOTEL_KNOWLEDGE_COLLECTION, [doc])
    finally:
        repo.close()


def test_chromadb_live_gemini_embeddings(tmp_path: Path) -> None:
    """Live Gemini embedding check (skipped automatically if GEMINI_API_KEY is unset)."""
    settings = get_settings()
    if not settings.has_gemini_api_key:
        pytest.skip("GEMINI_API_KEY is not configured; skipping live Gemini embedding check.")

    repo = VectorRepository(persist_dir=tmp_path / "live_chroma", settings=settings)
    try:
        doc = KnowledgeDocument(
            doc_id="live_test_01",
            content="The rooftop infinity pool is heated to 29C and open until 22:00.",
            source="live_test",
            category="amenities",
            doc_type="policy",
        )
        repo.upsert_documents(LEARNED_LESSONS_COLLECTION, [doc])
        results = repo.query_collection(
            LEARNED_LESSONS_COLLECTION,
            "What temperature is the rooftop pool?",
            top_k=1,
        )
        assert len(results) == 1
        assert results[0].doc_id == "live_test_01"
    finally:
        repo.close()


def test_storage_edge_cases_and_security_boundaries(tmp_path: Path) -> None:
    """Verify loop-limit guardrails, blank input rejection, and cross-room feedback isolation."""
    # Loop limit bounds in Settings
    with pytest.raises(ValidationError):
        Settings(MAX_AGENT_ITERATIONS=0)
    with pytest.raises(ValidationError):
        Settings(MAX_AGENT_ITERATIONS=100)
    with pytest.raises(ValidationError):
        Settings(MAX_REFLECTION_RETRIES=-1)
    with pytest.raises(ValidationError):
        Settings(MAX_REFLECTION_RETRIES=10)

    # Whitespace-only domain inputs rejected
    with pytest.raises(ValidationError):
        Guest(
            room_number="   ",
            full_name="Test",
            check_in_date="2026-12-12",
            check_out_date="2026-12-13",
        )
    with pytest.raises(ValidationError):
        Ticket(room_number="101", description="   ")

    # SQLite cross-room feedback isolation & missing log error handling
    repo = SQLiteRepository(db_path=tmp_path / "edge.db")
    repo.bootstrap()
    assert repo.get_guest_by_room("   ") is None
    assert repo.get_hotel_op("   ") is None

    log_101 = repo.create_agent_log(
        AgentLog(
            room_number="101",
            observation="Asked about pool",
            tool_used="get_hotel_info",
            action_taken="Returned pool hours",
        )
    )
    assert log_101.id is not None

    with pytest.raises(UnauthorizedRoomAccessError):
        repo.create_feedback(
            Feedback(
                log_id=log_101.id,
                room_number="204",
                rating="down",
                correct_answer="Unauthorized overwrite attempt",
            )
        )

    with pytest.raises(RepositoryError):
        repo.update_agent_log_feedback(9999, "up")

    with pytest.raises(RepositoryError):
        repo.create_feedback(Feedback(log_id=9999, room_number="101", rating="up"))

    repo.create_feedback(Feedback(log_id=log_101.id, room_number="101", rating="up"))
    assert len(repo.list_agent_logs(room_number="101")) == 1
    assert len(repo.list_agent_logs(room_number="204")) == 0
    assert len(repo.list_feedback(room_number="101")) == 1
    assert len(repo.list_feedback(room_number="204")) == 0

    # VectorRepository blank query & invalid collection guards
    vec_repo = VectorRepository(
        persist_dir=tmp_path / "edge_chroma",
        embedding_function=DeterministicTestEmbeddings(),
    )
    try:
        vec_repo.seed_initial_knowledge()
        assert vec_repo.query_collection(HOTEL_KNOWLEDGE_COLLECTION, "   ") == []
        with pytest.raises(KnowledgeBaseError):
            vec_repo.query_collection("invalid_collection", "pool")
    finally:
        vec_repo.close()
