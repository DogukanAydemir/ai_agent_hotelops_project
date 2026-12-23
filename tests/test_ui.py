"""Streamlit UI and navigation tests."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from config.settings import APP_DIR, Settings, get_settings
from services import HotelService, KnowledgeService, create_default_services
from ui.runtime import get_app_runtime


def test_layer5_ui_import_boundaries_and_no_deprecated_width() -> None:
    """Ensure ui/ & app.py respect 5-layer boundaries and avoid deprecated use_container_width."""
    forbidden = {"repositories", "sqlite3", "chromadb", "langgraph"}
    targets = [*(APP_DIR / "ui").rglob("*.py"), APP_DIR / "app.py"]

    for py_file in targets:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in forbidden, f"{py_file.name} must not import {top_pkg}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in forbidden, f"{py_file.name} must not import from {top_pkg}"

        lowered = source.lower()
        assert "select * from" not in lowered
        assert "insert into" not in lowered
        assert "use_container_width" not in source, (
            f"Deprecated use_container_width found in {py_file.name}"
        )


def test_ui_modules_import_and_css_tokens_present() -> None:
    """Verify UI modules import cleanly and theme CSS tokens are present."""
    for mod_name in (
        "ui.runtime",
        "ui.guest_view",
        "ui.admin_login_view",
        "ui.admin_view",
        "app",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None

    css_path = APP_DIR / "ui" / "styles.css"
    assert css_path.exists()
    css_text = css_path.read_text(encoding="utf-8")
    for token in (
        "#0E1117",
        "#161B22",
        "#D4AF37",
        "#2A2416",
        "Plus Jakarta Sans",
        "Source Code Pro",
    ):
        assert token in css_text


def test_create_default_services_wiring(tmp_path: Path) -> None:
    """Verify create_default_services builds operational services without UI touching storage."""
    cfg = Settings(
        GEMINI_API_KEY="",
        SQLITE_DB_PATH=tmp_path / "ui_wiring.db",
        CHROMA_PERSIST_DIR=tmp_path / "ui_chroma",
    )
    hotel_svc, knowledge_svc = create_default_services(cfg)
    try:
        assert isinstance(hotel_svc, HotelService)
        assert isinstance(knowledge_svc, KnowledgeService)
        assert len(hotel_svc.list_hotel_ops()) == 4
        assert hotel_svc.verify_guest("101", "Ahmet Yilmaz").room_number == "101"
        assert hotel_svc.authenticate_admin("demo", "demo") is True
    finally:
        knowledge_svc.close()


def test_streamlit_multipage_and_admin_auth_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multipage separation and strict demo/demo auth gate before Hotel admin access."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "apptest.db"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "apptest_chroma"))
    get_settings.cache_clear()
    get_app_runtime_cache = getattr(get_app_runtime, "__wrapped__", None)
    if callable(get_app_runtime_cache):
        get_app_runtime_cache.clear()

    try:
        # 1. Default page (Guest concierge) loads cleanly while unauthenticated
        at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=15).run()
        assert not at.exception
        assert at.session_state["admin_authenticated"] is False

        # 2. Unauthenticated user cannot switch directly to hotel_admin.py
        with pytest.raises(ValueError):
            at.switch_page("ui/pages/hotel_admin.py").run()

        # 3. Switch to Admin sign in and test wrong credentials
        at.switch_page("ui/pages/admin_login.py").run()
        assert not at.exception
        at.text_input(key="admin_login_username").set_value("demo")
        at.text_input(key="admin_login_password").set_value("wrong")
        at.form_submit_button[0].click().run()
        assert not at.exception
        assert at.error
        assert at.session_state["admin_authenticated"] is False

        with pytest.raises(ValueError):
            at.switch_page("ui/pages/hotel_admin.py").run()

        # 4. Sign in with demo / demo -> redirects into Hotel admin
        at.text_input(key="admin_login_username").set_value("demo")
        at.text_input(key="admin_login_password").set_value("demo")
        at.form_submit_button[0].click().run()
        assert not at.exception
        assert at.session_state["admin_authenticated"] is True
        assert at.session_state["admin_username"] == "demo"

        # 5. Switch across all 3 Hotel admin sections cleanly
        at.segmented_control(key="admin_section_nav").set_value("Housekeeping tickets").run()
        assert not at.exception
        at.segmented_control(key="admin_section_nav").set_value("Agent activity log").run()
        assert not at.exception
        at.segmented_control(key="admin_section_nav").set_value("Live operations").run()
        assert not at.exception

        # 6. Sign out -> clears auth and blocks Hotel admin again
        at.button(key="admin_logout_btn").click().run()
        assert not at.exception
        assert at.session_state["admin_authenticated"] is False
        with pytest.raises(ValueError):
            at.switch_page("ui/pages/hotel_admin.py").run()
    finally:
        _, _, knowledge_svc, _ = get_app_runtime()
        knowledge_svc.close()
        get_settings.cache_clear()


def test_admin_nl_command_updates_cards_and_toast_survives_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify NL command updates cards, toast survives rerun, and login hint toggles."""
    from streamlit.testing.v1 import AppTest

    from config.settings import get_settings
    from ui.runtime import get_app_runtime

    get_settings.cache_clear()
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "ui_admin_qa.db"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "ui_admin_chroma"))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("SHOW_ADMIN_DEMO_HINT", "false")

    try:
        _, hotel_svc, _, _ = get_app_runtime()
        hotel_svc.create_ticket(
            verified_room="101",
            description="Two extra pillows",
            category="housekeeping",
            requested_room="101",
        )

        at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=20.0)
        at.run()
        assert not at.exception

        # Sign-in page hides demo hint when SHOW_ADMIN_DEMO_HINT=false
        at.switch_page("ui/pages/admin_login.py").run()
        assert not any("username demo" in b.value.lower() for b in at.markdown)
        at.text_input(key="admin_login_username").set_value("demo")
        at.text_input(key="admin_login_password").set_value("demo")
        at.button[0].click().run()
        assert at.session_state["admin_authenticated"] is True

        # Test 7: NL command updates Quick Service Control inputs immediately on rerun
        at.text_input(key="admin_nl_command_input").set_value(
            "Update breakfast hours to 07:30 - 11:30 today"
        )
        apply_btn = next(b for b in at.button if "Apply update" in str(b.label))
        apply_btn.click().run()
        assert not at.exception
        assert at.text_input(key="hours_breakfast_v1").value == "07:30 - 11:30"
        assert any("07:30 - 11:30" in s.value for s in at.success)

        # Mark complete queues toast and removes completed ticket from Live operations
        complete_btn = next(
            b for b in at.button if b.key and b.key.startswith("complete_ticket_live_")
        )
        complete_btn.click().run()
        assert not at.exception
        assert any("marked completed." in t.value for t in at.toast)
        assert not any(
            b.key and b.key.startswith("complete_ticket_live_") for b in at.button
        )
        assert len(hotel_svc.list_tickets(status="completed", admin_override=True)) == 1
    finally:
        _, _, knowledge_svc, _ = get_app_runtime()
        knowledge_svc.close()
        get_settings.cache_clear()


def test_scheduled_status_badge_color_matches_guest_view() -> None:
    """Verify scheduled status uses blue badge color in admin view."""
    from ui.admin_view import _status_badge_color

    assert _status_badge_color("scheduled") == "blue"
    assert _status_badge_color("closed") == "red"
    assert _status_badge_color("maintenance") == "orange"
    assert _status_badge_color("open") == "green"
