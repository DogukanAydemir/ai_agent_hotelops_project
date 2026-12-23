"""Demo administrator sign-in view."""

from __future__ import annotations

import streamlit as st

from services.hotel_service import HotelService


def render_admin_login_view(
    hotel_service: HotelService,
    *,
    show_demo_hint: bool = True,
) -> None:
    """Render the dedicated Hotel Admin sign-in page (demo credentials only)."""
    _, center_col, _ = st.columns([1, 1.35, 1])
    with center_col:
        st.space("medium")
        with st.container(border=True, key="admin_login_card"):
            st.subheader("Hotel admin sign in", icon=":material/lock:")
            st.caption(
                "Sign in to manage live service hours, housekeeping work orders, "
                "and concierge learning rules."
            )
            if show_demo_hint:
                st.badge(
                    "Demo access: username demo • password demo",
                    icon=":material/info:",
                    color="orange",
                )

            with st.form("admin_login_form", border=False):
                username = st.text_input(
                    "Username",
                    placeholder="demo",
                    key="admin_login_username",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="demo",
                    key="admin_login_password",
                )
                submitted = st.form_submit_button(
                    "Sign in",
                    type="primary",
                    icon=":material/login:",
                    width="stretch",
                )

            if submitted:
                if hotel_service.authenticate_admin(username, password):
                    st.session_state["admin_authenticated"] = True
                    st.session_state["admin_username"] = username.strip()
                    st.session_state["redirect_to_admin"] = True
                    st.rerun()
                else:
                    err_msg = (
                        "Invalid username or password. Use 'demo' and 'demo' for this demo portal."
                        if show_demo_hint
                        else "Invalid username or password."
                    )
                    st.error(
                        err_msg,
                        title="Sign-in failed",
                        icon=":material/error:",
                    )
