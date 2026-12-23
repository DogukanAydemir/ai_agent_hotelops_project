"""Authenticated hotel admin page script."""

from __future__ import annotations

import streamlit as st

from ui.admin_view import render_admin_view
from ui.runtime import get_app_runtime

if not st.session_state.get("admin_authenticated", False):
    st.error(
        "You must sign in before accessing the hotel administration portal.",
        title="Authentication required",
        icon=":material/lock:",
    )
    st.stop()

_settings, hotel_service, knowledge_service, _agent = get_app_runtime()
render_admin_view(hotel_service, knowledge_service)
