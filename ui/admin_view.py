"""Hotel Admin view with auth guard."""

from __future__ import annotations

from typing import Final, Literal

import pandas as pd
import streamlit as st

from domain.exceptions import HotelOpsError
from services.hotel_service import HotelService
from services.knowledge_service import KnowledgeService

_SERVICE_ICONS: Final[dict[str, str]] = {
    "breakfast": ":material/restaurant:",
    "pool": ":material/pool:",
    "spa": ":material/spa:",
    "daily_events": ":material/celebration:",
}


def _status_badge_color(status: str) -> Literal["red", "orange", "blue", "green"]:
    """Map service operational status to its Streamlit badge color."""
    if status == "closed":
        return "red"
    if status == "maintenance":
        return "orange"
    if status == "scheduled":
        return "blue"
    return "green"


def _queue_admin_toast(message: str) -> None:
    """Queue a toast message in session state so it survives `st.rerun()`."""
    st.session_state["admin_pending_toast"] = message


def _flush_admin_toast() -> None:
    """Display and clear any queued admin toast message."""
    if pending_toast := st.session_state.pop("admin_pending_toast", None):
        st.toast(str(pending_toast))


def _sign_out_admin() -> None:
    """Clear admin authentication state and redirect back to Admin sign in."""
    st.session_state["admin_authenticated"] = False
    st.session_state["admin_username"] = None
    st.session_state["redirect_to_login"] = True
    st.rerun()


def _render_admin_sidebar(hotel_service: HotelService) -> None:
    """Render authenticated admin session info and sign-out action in the sidebar."""
    admin_user = str(st.session_state.get("admin_username") or "demo")
    with st.sidebar:
        with st.container(border=True):
            st.markdown("**:material/admin_panel_settings: Admin session**")
            st.badge(
                f"Signed in as {admin_user}",
                icon=":material/verified_user:",
                color="green",
            )
            st.caption("The Obsidian Grand • Operations Portal")
            if st.button(
                "Sign out",
                icon=":material/logout:",
                width="stretch",
                key="admin_sidebar_logout_btn",
            ):
                _sign_out_admin()

        with st.container(border=True):
            st.markdown("**Live service summary**")
            for op in hotel_service.list_hotel_ops():
                short_name = op.display_name.replace("Lounge", "").strip()
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.caption(short_name)
                    st.badge(op.status.title(), color=_status_badge_color(op.status))


def _render_tickets_action_list(
    hotel_service: HotelService,
    *,
    status_filter: str | None = None,
    exclude_completed: bool = False,
    key_prefix: str = "live",
) -> None:
    """Render actionable housekeeping and maintenance tickets."""
    tickets = hotel_service.list_tickets(status=status_filter, admin_override=True)
    if exclude_completed:
        tickets = [t for t in tickets if t.status != "completed"]
    if not tickets:
        empty_msg = (
            "No active housekeeping or maintenance tickets."
            if exclude_completed
            else "No housekeeping or maintenance tickets recorded yet."
        )
        st.caption(empty_msg)
        return

    for ticket in tickets:
        t_id = ticket.id or 0
        code = f"#HK-{t_id:04d}"
        is_done = ticket.status == "completed"
        with st.container(border=True):
            c_id, c_desc, c_status, c_action = st.columns(
                [1.0, 3.0, 1.3, 1.7],
                vertical_alignment="center",
            )
            with c_id:
                st.markdown(f"`{code}`")
                st.caption(f"Room {ticket.room_number}")
            with c_desc:
                st.markdown(ticket.description)
                st.caption(f"{ticket.category} • {ticket.priority} priority")
            with c_status:
                if is_done:
                    st.badge("Completed", icon=":material/check_circle:", color="green")
                else:
                    st.badge("Pending", icon=":material/schedule:", color="orange")
            with c_action:
                if is_done:
                    st.caption("Done")
                elif st.button(
                    "Mark complete",
                    icon=":material/task_alt:",
                    width="stretch",
                    key=f"complete_ticket_{key_prefix}_{t_id}",
                ):
                    try:
                        hotel_service.complete_ticket(t_id)
                        _queue_admin_toast(f"{code} marked completed.")
                        st.rerun()
                    except HotelOpsError as exc:
                        st.error(exc.message, icon=":material/error:")


def _render_activity_logs_list(
    hotel_service: HotelService,
    *,
    limit: int = 5,
    key_prefix: str = "compact",
) -> None:
    """Render Agent Activity Log cards with inline correction teaching."""
    logs = hotel_service.list_agent_logs(limit=limit)
    if not logs:
        st.caption("No agent interactions logged yet.")
        return

    for log in logs:
        log_id = log.id or 0
        ts_short = log.timestamp[:19].replace("T", " ")
        room_label = f"Room {log.room_number}" if log.room_number else "Unverified"
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{room_label}**")
                st.caption(ts_short)
                if log.rating == "up":
                    st.badge("Helpful", icon=":material/thumb_up:", color="green")
                elif log.rating == "down":
                    st.badge("Needs review", icon=":material/thumb_down:", color="red")
                else:
                    st.badge("Unrated", color="gray")

            st.markdown(
                f"{log.observation[:140]} → `{log.tool_used}` → {log.action_taken[:180]}"
            )
            if log.correct_answer:
                st.caption(f"Preferred answer: {log.correct_answer}")

            with st.expander(f"Teach correction (#{log_id})", icon=":material/school:"):
                with st.form(key=f"admin_corr_{key_prefix}_{log_id}", border=False):
                    c_in, c_btn = st.columns([4, 1.2], vertical_alignment="bottom")
                    with c_in:
                        corr_text = st.text_input(
                            "Preferred response or policy",
                            placeholder="Enter verified correction for learned_lessons...",
                            key=f"admin_corr_in_{key_prefix}_{log_id}",
                        )
                    with c_btn:
                        save_clicked = st.form_submit_button(
                            "Save",
                            type="primary",
                            width="stretch",
                        )
                    if save_clicked:
                        if corr_text.strip():
                            try:
                                hotel_service.record_admin_log_correction(
                                    log_id=log_id,
                                    correction_text=corr_text.strip(),
                                )
                                _queue_admin_toast(
                                    "Correction saved to Agent Log and learned_lessons."
                                )
                                st.rerun()
                            except HotelOpsError as exc:
                                st.error(exc.message, icon=":material/error:")
                        else:
                            st.warning("Please enter a non-empty correction.")


def render_admin_view(
    hotel_service: HotelService,
    knowledge_service: KnowledgeService,
) -> None:
    """Render the Hotel Admin workspace (requires verified admin session)."""
    if not st.session_state.get("admin_authenticated", False):
        st.error(
            "You must sign in before accessing the hotel administration portal.",
            title="Authentication required",
            icon=":material/lock:",
        )
        return

    _render_admin_sidebar(hotel_service)
    _flush_admin_toast()

    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Hotel operations & learning", icon=":material/admin_panel_settings:")
        st.badge("Autonomous agent active", icon=":material/check_circle:", color="green")
        if st.button("Sign out", icon=":material/logout:", key="admin_logout_btn"):
            _sign_out_admin()

    # 4 Equal-Height KPI Cards
    ops = hotel_service.list_hotel_ops()
    all_tickets = hotel_service.list_tickets(admin_override=True)
    open_ops_count = sum(1 for op in ops if op.status in {"open", "scheduled"})
    pending_tickets_count = sum(1 for t in all_tickets if t.status != "completed")
    lessons_count = knowledge_service.list_learned_lessons_count()
    logs_count = hotel_service.count_agent_logs()

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Open services", open_ops_count, border=True, height="stretch")
    kpi_cols[1].metric("Pending tickets", pending_tickets_count, border=True, height="stretch")
    kpi_cols[2].metric("Learned lessons", lessons_count, border=True, height="stretch")
    kpi_cols[3].metric("Agent logs", logs_count, border=True, height="stretch")

    section = st.segmented_control(
        "Admin section",
        ["Live operations", "Housekeeping tickets", "Agent activity log"],
        default="Live operations",
        required=True,
        label_visibility="collapsed",
        key="admin_section_nav",
    )

    if section == "Live operations":
        ops_ver = int(st.session_state.get("ops_form_version", 0))
        if pending_notice := st.session_state.pop("admin_pending_notice", None):
            st.success(str(pending_notice), icon=":material/check_circle:")

        # NL Admin Command
        with st.container(border=True, key="admin_policy_card"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**:material/auto_awesome: Natural language admin command**")
                st.badge("policy_sync", color="orange")
            st.caption(
                "Update live hotel_ops hours/status or teach a permanent lesson to ChromaDB."
            )
            with st.form("admin_nl_command_form", border=False):
                cmd_col, btn_col = st.columns([4.0, 1.6], vertical_alignment="bottom")
                with cmd_col:
                    cmd_text = st.text_input(
                        "Admin rule or correction",
                        label_visibility="collapsed",
                        placeholder=(
                            "e.g. 'Pool is closed until 14:00 for maintenance' or "
                            "'Correction: Vegan breakfast includes tofu scramble.'"
                        ),
                        key="admin_nl_command_input",
                    )
                with btn_col:
                    apply_clicked = st.form_submit_button(
                        "Apply update",
                        type="primary",
                        icon=":material/bolt:",
                        width="stretch",
                    )
                if apply_clicked:
                    result = hotel_service.dispatch_admin_command(cmd_text)
                    if result.success:
                        st.session_state["ops_form_version"] = ops_ver + 1
                        for key in list(st.session_state.keys()):
                            if isinstance(key, str) and key.startswith(
                                ("hours_", "status_", "notes_")
                            ):
                                st.session_state.pop(key, None)
                        st.session_state["admin_pending_notice"] = result.summary
                        st.rerun()
                    else:
                        st.error(result.summary, icon=":material/error:")

        # Quick Service Controls
        st.markdown("**Quick service controls**")
        st.caption("Real-time hours synced to Guest concierge")
        status_options = ["open", "closed", "maintenance", "scheduled"]
        for row_start in range(0, len(ops), 2):
            grid_cols = st.columns(2)
            for col_idx, op in enumerate(ops[row_start : row_start + 2]):
                with grid_cols[col_idx]:
                    with st.container(border=True, height="stretch"):
                        icon = _SERVICE_ICONS.get(op.service_key, ":material/schedule:")
                        with st.container(horizontal=True, vertical_alignment="center"):
                            st.markdown(f"**{icon} {op.display_name}**")
                            st.badge(op.status.title(), color=_status_badge_color(op.status))

                        with st.form(key=f"op_form_{op.service_key}_v{ops_ver}", border=False):
                            c1, c2 = st.columns([1.25, 1.15])
                            with c1:
                                new_hours = st.text_input(
                                    "Hours",
                                    value=op.hours,
                                    key=f"hours_{op.service_key}_v{ops_ver}",
                                )
                            with c2:
                                default_idx = (
                                    status_options.index(op.status)
                                    if op.status in status_options
                                    else 0
                                )
                                new_status = st.selectbox(
                                    "Status",
                                    options=status_options,
                                    index=default_idx,
                                    key=f"status_{op.service_key}_v{ops_ver}",
                                )
                            new_notes = st.text_input(
                                "Notes",
                                value=op.notes,
                                key=f"notes_{op.service_key}_v{ops_ver}",
                            )
                            if st.form_submit_button(
                                "Save changes",
                                icon=":material/save:",
                                width="stretch",
                            ):
                                try:
                                    hotel_service.update_hotel_op(
                                        op.service_key,
                                        hours=new_hours,
                                        status=new_status,
                                        notes=new_notes,
                                    )
                                    _queue_admin_toast(f"{op.display_name} updated.")
                                    st.rerun()
                                except HotelOpsError as exc:
                                    st.error(exc.message, icon=":material/error:")

        # Active Tickets
        st.markdown("**Active housekeeping tickets**")
        _render_tickets_action_list(hotel_service, key_prefix="live", exclude_completed=True)

        # Activity Log
        st.markdown("**Recent agent activity log**")
        _render_activity_logs_list(hotel_service, limit=5, key_prefix="compact")

    elif section == "Housekeeping tickets":
        choice = st.segmented_control(
            "Filter tickets by status",
            ["All", "open", "in_progress", "completed"],
            default="All",
            required=True,
            key="admin_ticket_filter",
        )
        status_filter = None if choice == "All" else str(choice)
        filtered_tickets = hotel_service.list_tickets(status=status_filter, admin_override=True)
        if filtered_tickets:
            ticket_rows = [
                {
                    "Ticket": f"#HK-{(t.id or 0):04d}",
                    "Room": t.room_number,
                    "Category": t.category,
                    "Priority": t.priority,
                    "Description": t.description,
                    "Status": t.status,
                    "Created": t.created_at[:19].replace("T", " "),
                }
                for t in filtered_tickets
            ]
            st.dataframe(
                pd.DataFrame(ticket_rows),
                hide_index=True,
                width="stretch",
                alt=(
                    "Housekeeping and maintenance tickets with room numbers, "
                    "priority, and completion status"
                ),
            )
        _render_tickets_action_list(
            hotel_service,
            status_filter=status_filter,
            key_prefix="filtered",
        )

    else:
        logs = hotel_service.list_agent_logs(limit=50)
        if logs:
            log_rows = [
                {
                    "Timestamp": entry.timestamp[:19].replace("T", " "),
                    "Room": entry.room_number or "Unverified",
                    "Observation": entry.observation,
                    "Tool": entry.tool_used,
                    "Action": entry.action_taken,
                    "Rating": entry.rating or "—",
                    "Correct Answer": entry.correct_answer or "—",
                }
                for entry in logs
            ]
            st.dataframe(
                pd.DataFrame(log_rows),
                hide_index=True,
                width="stretch",
                alt=(
                    "PEAS agent activity log showing timestamps, rooms, "
                    "observations, tools used, actions, and ratings"
                ),
            )
        _render_activity_logs_list(hotel_service, limit=50, key_prefix="full")
