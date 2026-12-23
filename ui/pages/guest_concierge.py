"""Guest concierge page script."""

from __future__ import annotations

from ui.guest_view import render_guest_view
from ui.runtime import get_app_runtime

settings, hotel_service, _, agent = get_app_runtime()
render_guest_view(hotel_service, agent, settings)
