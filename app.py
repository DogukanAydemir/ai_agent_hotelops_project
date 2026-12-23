"""HotelOps Streamlit application entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from ui.runtime import init_auth_session_state, inject_brand_styles  # noqa: E402


def main() -> None:
    """Configure multipage navigation with an authenticated Hotel Admin gate."""
    st.set_page_config(
        page_icon=":material/concierge:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_auth_session_state()
    inject_brand_styles()

    guest_page = st.Page(
        "ui/pages/guest_concierge.py",
        title="Guest concierge",
        icon=":material/concierge:",
        url_path="concierge",
        default=True,
        help=(
            "Chat with the autonomous hotel concierge, verify your room, "
            "and check live service hours."
        ),
    )

    if st.session_state.get("admin_authenticated", False):
        admin_page = st.Page(
            "ui/pages/hotel_admin.py",
            title="Hotel admin",
            icon=":material/admin_panel_settings:",
            url_path="hotel-admin",
            help=(
                "Manage live hotel service hours, complete housekeeping tickets, "
                "and teach concierge rules."
            ),
        )
        current_page = st.navigation([guest_page, admin_page], position="top")
        if st.session_state.pop("redirect_to_admin", False):
            st.switch_page(admin_page)
    else:
        login_page = st.Page(
            "ui/pages/admin_login.py",
            title="Admin sign in",
            icon=":material/lock:",
            url_path="admin-login",
            help="Sign in with demo credentials to access the hotel administration portal.",
        )
        current_page = st.navigation([guest_page, login_page], position="top")
        if st.session_state.pop("redirect_to_login", False):
            st.switch_page(login_page)

    current_page.run()


if __name__ == "__main__":
    main()
