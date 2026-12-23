"""Guest Concierge view."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Final, Literal

import streamlit as st

from agent.graph import HotelOpsAgent
from config.settings import Settings
from domain.exceptions import HotelOpsError
from services.hotel_service import HotelService

_STARTER_PROMPTS: Final[dict[str, str]] = {
    ":material/restaurant: Breakfast hours & vegan options": (
        "What are today's breakfast hours and do you have vegan options?"
    ),
    ":material/pool: Rooftop pool & spa schedule": (
        "Are the rooftop pool and spa open right now?"
    ),
    ":material/bed: Request extra pillows": (
        "I am Ahmet Yilmaz in Room 101. Could we get two extra pillows?"
    ),
    ":material/event: Tonight's hotel events": (
        "What events are happening at the hotel this evening?"
    ),
}


logger = logging.getLogger(__name__)

_QUOTA_WARNING_TEXT: Final[str] = (
    "Our concierge assistant is momentarily experiencing high demand. "
    "Live hotel hours, room verification, and the front desk remain "
    "available. Please try again in a moment."
)


def _render_quota_warning(status: Any) -> None:
    """Update status widget and display a luxury-concierge quota warning."""
    status.update(label="Concierge temporarily busy", state="error")
    st.warning(_QUOTA_WARNING_TEXT, icon=":material/hourglass_top:")


def _is_quota_message(message: str) -> bool:
    """Return True when an error message represents a Gemini 429 / quota notice."""
    lowered = message.lower()
    return (
        "429" in lowered
        or "resource_exhausted" in lowered
        or "quota" in lowered
        or "high demand" in lowered
    )


def _ensure_guest_session_state() -> None:
    """Initialize guest-specific session keys in `st.session_state`."""
    defaults: dict[str, Any] = {
        "verified_room": None,
        "guest_profile": None,
        "lc_messages": [],
        "ui_turns": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_memory_card(guest_profile: dict[str, Any] | None) -> None:
    """Render Active Memory preference badges inside the sidebar."""
    pills: list[tuple[str, str]] = []
    if guest_profile:
        prefs = guest_profile.get("preferences") or {}
        if isinstance(prefs, dict):
            for category, values in prefs.items():
                items = values if isinstance(values, list) else [values]
                icon = ":material/eco:" if category == "dietary" else ":material/bed:"
                for val in items:
                    pills.append((icon, str(val)))
        if guest_profile.get("late_checkout_eligible"):
            until = guest_profile.get("late_checkout_until") or "Eligible"
            pills.append((":material/schedule:", f"Late check-out ({until})"))

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Active memory**")
            st.caption(f"{len(pills)} saved")
        if pills:
            with st.container(horizontal=True):
                for icon, label in pills:
                    st.badge(label, icon=icon, color="orange")
        else:
            st.caption("Verify your room to load dietary and room preferences.")


def render_guest_sidebar(hotel_service: HotelService) -> None:
    """Render Guest session, Active memory, and Today's live hours in the sidebar."""
    _ensure_guest_session_state()
    verified_room: str | None = st.session_state["verified_room"]
    guest_profile: dict[str, Any] | None = st.session_state["guest_profile"]

    with st.sidebar:
        with st.container(border=True):
            st.markdown("**:material/hotel: The Obsidian Grand**")
            st.caption("Autonomous 5-star concierge")

        with st.container(border=True):
            st.markdown("**Guest session**")
            if verified_room and guest_profile:
                full_name = str(guest_profile.get("full_name", "Guest"))
                checkout = str(guest_profile.get("check_out_date", ""))
                st.badge(
                    f"Room {verified_room} • Verified",
                    icon=":material/verified_user:",
                    color="green",
                )
                st.caption(f"{full_name} • Check-out {checkout}")
                if st.button(
                    "Switch or reset session",
                    icon=":material/restart_alt:",
                    width="stretch",
                    key="reset_guest_session_btn",
                ):
                    st.session_state["verified_room"] = None
                    st.session_state["guest_profile"] = None
                    st.session_state["lc_messages"] = []
                    st.session_state["ui_turns"] = []
                    st.rerun()
            else:
                st.badge(
                    "Unverified guest",
                    icon=":material/person_alert:",
                    color="red",
                )
                st.caption("Mention your room number in chat or verify below.")
                with st.expander("Quick room verification", icon=":material/key:"):
                    with st.form("quick_verify_form", border=False):
                        room_in = st.text_input("Room number", placeholder="e.g. 101, 204, 305")
                        name_in = st.text_input("Guest full name", placeholder="e.g. Ahmet Yilmaz")
                        submitted = st.form_submit_button(
                            "Verify room",
                            type="primary",
                            width="stretch",
                        )
                        if submitted:
                            try:
                                guest = hotel_service.verify_guest(room_in, name_in)
                                st.session_state["verified_room"] = guest.room_number
                                st.session_state["guest_profile"] = guest.model_dump()
                                st.rerun()
                            except HotelOpsError as exc:
                                st.error(exc.message, icon=":material/error:")
                    st.caption(
                        "Demo guests: 101 (Ahmet Yilmaz) • 204 (Elena Vance) • 305 (Marcus Chen)"
                    )

        _render_memory_card(guest_profile)

        with st.container(border=True):
            st.markdown("**Today's live hours**")
            for op in hotel_service.list_hotel_ops():
                short_name = op.display_name.replace("Lounge", "").strip()
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.caption(short_name)
                    if op.status == "closed":
                        st.badge("Closed", color="red")
                    elif op.status == "maintenance":
                        st.badge("Maintenance", color="orange")
                    elif op.status == "scheduled":
                        st.badge(op.hours, color="blue")
                    else:
                        st.badge(op.hours, color="green")


def _on_feedback_change(
    hotel_service: HotelService,
    turn_idx: int,
    fb_key: str,
) -> None:
    """Persist thumbs feedback immediately when the user clicks `st.feedback`."""
    turns: list[dict[str, Any]] = st.session_state.get("ui_turns", [])
    if turn_idx >= len(turns):
        return
    turn = turns[turn_idx]
    val = st.session_state.get(fb_key)
    if val is None:
        return

    rating = "up" if val == 1 else "down"
    log_id: int | None = turn.get("log_id")
    room_number = str(turn.get("room_number") or st.session_state.get("verified_room") or "000")
    try:
        hotel_service.submit_feedback(
            room_number=room_number,
            rating=rating,
            log_id=log_id,
            verified_room=st.session_state.get("verified_room"),
        )
        turn["rating"] = rating
        turn["show_correction"] = rating == "down"
    except HotelOpsError as exc:
        st.session_state["guest_feedback_error"] = exc.message


def _render_tool_timeline(turn: dict[str, Any]) -> None:
    """Render compact collapsible PEAS tool execution steps for an assistant turn."""
    trace: list[dict[str, Any]] = turn.get("tool_trace") or []
    if not trace:
        return

    step_word = "step" if len(trace) == 1 else "steps"
    with st.status(f"Completed {len(trace)} tool {step_word}", type="compact", state="complete"):
        for step in trace:
            tool_name = str(step.get("tool", "tool"))
            status = str(step.get("status", "ok"))
            summary = str(step.get("summary", ""))
            step_state: Literal["complete", "error"] = "error" if status == "error" else "complete"
            with st.status(f"{tool_name}", type="step", state=step_state):
                st.caption(summary or status)


def render_guest_view(
    hotel_service: HotelService,
    agent: HotelOpsAgent,
    settings: Settings,
) -> None:
    """Render the Guest Concierge chat experience."""
    _ensure_guest_session_state()
    render_guest_sidebar(hotel_service)

    turns: list[dict[str, Any]] = st.session_state["ui_turns"]

    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Guest concierge", icon=":material/concierge:")
        st.badge("Live hotel rules active", icon=":material/sync:", color="green")
        if turns and st.button(
            "New conversation",
            icon=":material/edit_square:",
            type="tertiary",
            key="new_guest_chat_btn",
        ):
            st.session_state["ui_turns"] = []
            st.session_state["lc_messages"] = []
            st.rerun()

    if guest_toast := st.session_state.pop("guest_pending_toast", None):
        st.toast(str(guest_toast))

    if fb_err := st.session_state.pop("guest_feedback_error", None):
        st.error(fb_err, icon=":material/error:")

    if not settings.has_gemini_api_key:
        st.warning(
            "Room verification, live hours, and the admin portal work offline. "
            "Add `GEMINI_API_KEY` in `App/.env` to enable live Gemini chat responses.",
            title="Gemini API key not configured",
            icon=":material/vpn_key:",
        )

    if not turns:
        with st.chat_message("assistant", avatar=":material/concierge:"):
            with st.container(border=True, key="guest_welcome_card"):
                st.markdown(
                    "Good day and welcome to **The Obsidian Grand**. Ask about live breakfast, "
                    "pool, or spa hours, or share your room number and name to personalize your "
                    "stay or request housekeeping."
                )

    for idx, turn in enumerate(turns):
        turn_id = str(turn.get("id") or f"t_{idx}")
        if turn["role"] == "guest":
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(str(turn["content"]))
        else:
            with st.chat_message("assistant", avatar=":material/concierge:"):
                _render_tool_timeline(turn)
                st.markdown(str(turn["content"]))

                tools = turn.get("tools_used") or []
                log_id: int | None = turn.get("log_id")
                with st.container(horizontal=True, vertical_alignment="center"):
                    if tools:
                        st.badge(
                            f"Tool: {', '.join(str(t) for t in tools)}",
                            icon=":material/terminal:",
                            color="orange",
                        )
                    st.caption(str(turn.get("timestamp", "")))
                    if log_id is not None:
                        fb_key = f"fb_{turn_id}"
                        st.feedback(
                            "thumbs",
                            key=fb_key,
                            persist_state="session",
                            on_change=_on_feedback_change,
                            args=(hotel_service, idx, fb_key),
                        )

                if turn.get("show_correction") and log_id is not None:
                    with st.form(key=f"corr_form_{turn_id}", border=False):
                        corr_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
                        with corr_col:
                            correction = st.text_input(
                                "Preferred answer",
                                placeholder="Optional: what should the concierge have answered?",
                                key=f"corr_input_{turn_id}",
                            )
                        with btn_col:
                            save_corr = st.form_submit_button(
                                "Save",
                                icon=":material/send:",
                                width="stretch",
                            )
                        if save_corr and correction.strip():
                            room_number = str(
                                turn.get("room_number")
                                or st.session_state.get("verified_room")
                                or "000"
                            )
                            try:
                                hotel_service.submit_feedback(
                                    room_number=room_number,
                                    rating="down",
                                    log_id=log_id,
                                    correct_answer=correction.strip(),
                                    verified_room=st.session_state.get("verified_room"),
                                )
                                turn["show_correction"] = False
                                st.session_state["guest_pending_toast"] = (
                                    "Correction saved to Learning Element."
                                )
                                st.rerun()
                            except HotelOpsError as exc:
                                st.error(exc.message, icon=":material/error:")
                        elif save_corr:
                            st.warning("Please enter a non-empty preferred answer.")

    prompt = st.chat_input(
        "Ask about hotel hours, request housekeeping, or mention your room number...",
        submit_mode="disable",
        key="guest_chat_input",
    )

    if not turns:
        suggestions_slot = st.empty()
        selected = suggestions_slot.pills(
            "Suggested requests",
            list(_STARTER_PROMPTS.keys()),
            label_visibility="collapsed",
            key="guest_starter_pills",
        )
        if selected and not prompt:
            prompt = _STARTER_PROMPTS[str(selected)]
        if prompt:
            suggestions_slot.empty()

    if prompt:
        if not settings.has_gemini_api_key:
            st.error(
                "Please set `GEMINI_API_KEY` in `App/.env` and restart Streamlit.",
                title="API key required",
                icon=":material/error:",
            )
            return

        now_time = datetime.now().strftime("%H:%M")
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=":material/concierge:"):
            with st.status(":shimmer[Attending to your request]", type="compact") as status:
                try:
                    result = agent.run_turn(
                        prompt,
                        verified_room=st.session_state["verified_room"],
                        guest_profile=st.session_state["guest_profile"],
                        chat_history=st.session_state["lc_messages"],
                    )
                    status.update(label="Completed concierge request", state="complete")
                except HotelOpsError as exc:
                    logger.warning("Concierge turn error: %s", exc.message)
                    if _is_quota_message(exc.message):
                        _render_quota_warning(status)
                    else:
                        status.update(label="Could not complete request", state="error")
                        st.error(exc.message, icon=":material/error:")
                    return
                except Exception as exc:
                    logger.exception("Unexpected error during concierge turn")
                    if _is_quota_message(str(exc)):
                        _render_quota_warning(status)
                    else:
                        status.update(label="Could not complete request", state="error")
                        st.error(
                            "We encountered a temporary issue attending to your request. "
                            "Please try again in a moment or contact the front desk.",
                            icon=":material/error:",
                        )
                    return

            st.markdown(result.response)

        st.session_state["verified_room"] = result.verified_room
        st.session_state["guest_profile"] = result.guest_profile
        st.session_state["lc_messages"] = result.messages
        turns.append(
            {
                "id": uuid.uuid4().hex,
                "role": "guest",
                "content": prompt,
                "timestamp": now_time,
            }
        )
        turns.append(
            {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": result.response,
                "timestamp": datetime.now().strftime("%H:%M"),
                "tools_used": result.tools_used,
                "tool_trace": result.tool_trace,
                "log_id": result.log_id,
                "room_number": result.verified_room,
                "rating": None,
                "show_correction": False,
            }
        )
        st.rerun()
