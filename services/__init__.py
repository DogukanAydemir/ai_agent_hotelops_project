"""Business services and composition factory."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from config.settings import Settings, get_settings
from repositories.sqlite_repo import SQLiteRepository
from repositories.vector_repo import VectorRepository
from services.hotel_service import HotelService
from services.knowledge_service import KnowledgeService


def create_default_services(
    settings: Settings | None = None,
    *,
    admin_parser: Callable[[str], dict[str, Any]] | None = None,
) -> tuple[HotelService, KnowledgeService]:
    """Build default SQLite- and Chroma-backed Layer 3 services for upper layers."""
    cfg = settings or get_settings()
    sqlite_repo = SQLiteRepository(db_path=cfg.SQLITE_DB_PATH)
    vector_repo = VectorRepository(persist_dir=cfg.CHROMA_PERSIST_DIR, settings=cfg)
    knowledge_service = KnowledgeService(
        vector_repo=vector_repo,
        auto_seed_on_empty=cfg.has_gemini_api_key,
    )
    hotel_service = HotelService(
        sqlite_repo=sqlite_repo,
        knowledge_service=knowledge_service,
        settings=cfg,
        admin_parser=admin_parser,
        auto_bootstrap=True,
    )
    return hotel_service, knowledge_service


__all__ = ["HotelService", "KnowledgeService", "create_default_services"]
