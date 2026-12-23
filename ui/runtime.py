"""Shared Streamlit runtime caching, theme injection, and auth state helpers."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from agent import HotelOpsAgent, build_gemini_admin_parser
from config.settings import Settings, get_settings
from services import HotelService, KnowledgeService, create_default_services

APP_ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource(max_entries=2)
def _build_cached_runtime(
    sqlite_path: str,
    chroma_path: str,
    has_gemini_key: bool,
) -> tuple[HotelService, KnowledgeService, HotelOpsAgent]:
    """Initialize and cache shared services and agent per storage target."""
    _ = (sqlite_path, chroma_path, has_gemini_key)
    settings = get_settings()
    settings.configure_langsmith_env()
    admin_parser = build_gemini_admin_parser(settings)
    hotel_service, knowledge_service = create_default_services(
        settings,
        admin_parser=admin_parser,
    )
    agent = HotelOpsAgent(
        hotel_service=hotel_service,
        knowledge_service=knowledge_service,
        settings=settings,
    )
    return hotel_service, knowledge_service, agent


def get_app_runtime() -> tuple[Settings, HotelService, KnowledgeService, HotelOpsAgent]:
    """Return Settings alongside the cached Services and Agent runtime."""
    settings = get_settings()
    hotel_service, knowledge_service, agent = _build_cached_runtime(
        str(settings.SQLITE_DB_PATH),
        str(settings.CHROMA_PERSIST_DIR),
        settings.has_gemini_api_key,
    )
    return settings, hotel_service, knowledge_service, agent


def inject_brand_styles() -> None:
    """Inject keyed luxury container accents without touching private selectors."""
    css_path = APP_ROOT / "ui" / "styles.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.html(f"<style>{css_text}</style>")


def init_auth_session_state() -> None:
    """Initialize admin authentication flags in Session State once per session."""
    if "admin_authenticated" not in st.session_state:
        st.session_state["admin_authenticated"] = False
    if "admin_username" not in st.session_state:
        st.session_state["admin_username"] = None
