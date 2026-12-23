"""Demo hotel admin sign-in page script."""

from __future__ import annotations

from ui.admin_login_view import render_admin_login_view
from ui.runtime import get_app_runtime

settings, hotel_service, _knowledge, _agent = get_app_runtime()
render_admin_login_view(
    hotel_service,
    show_demo_hint=settings.SHOW_ADMIN_DEMO_HINT,
)
