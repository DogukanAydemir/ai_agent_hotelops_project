"""4-node LangGraph StateGraph for HotelOps Autonomous Concierge Agent."""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable
from typing import Any, Final

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import SecretStr

from agent.prompts import (
    ADMIN_INTENT_SYSTEM_PROMPT,
    REFLECTION_SYSTEM_PROMPT,
    AdminIntentSchema,
    ReflectionVerdict,
    build_concierge_system_prompt,
    build_reflection_user_prompt,
)
from agent.state import (
    AgentState,
    AgentTurnResult,
    extract_message_text,
    trim_conversation_messages,
)
from agent.tools import ToolSessionContext, build_hotel_tools
from config.settings import Settings, get_settings
from domain.exceptions import AgentExecutionError, HotelOpsError
from domain.models import HotelOp
from services.hotel_service import HotelService
from services.knowledge_service import KnowledgeService

_SERVICE_KEYWORDS: Final[dict[str, tuple[str, ...]]] = {
    "breakfast": ("breakfast", "kahvalt", "brunch", "morning buffet"),
    "pool": ("pool", "havuz", "swimming"),
    "spa": ("spa", "hamam", "hammam", "sauna", "massage"),
    "daily_events": ("event", "etkinlik", "jazz", "music", "concert"),
}

_TIME_MENTION_PATTERN = re.compile(r"\b\d{1,2}[:.]\d{2}\b")
_HOURS_INTENT_PATTERN = re.compile(
    r"\b(hour|hours|time|open|close|when|until|saat|kaç|kaça|açık|kapalı)\b",
    re.IGNORECASE,
)
_PREFERENCE_DETECTORS: Final[tuple[tuple[str, str, str], ...]] = (
    ("dietary", "vegan", r"\bvegan\b"),
    ("dietary", "vegetarian", r"\bvegetarian\b"),
    ("dietary", "gluten-free", r"\bgluten[- ]free\b"),
    ("dietary", "lactose-free", r"\blactose[- ]free\b"),
    ("dietary", "nut allergy", r"\b(?:nut|peanut)\s+allerg(?:y|ic)\b"),
    ("dietary", "oat milk", r"\boat\s+milk\b"),
    ("room", "extra pillows", r"\bextra\s+pillows?\b"),
    ("room", "hypoallergenic bedding", r"\bhypoallergenic\b"),
    ("room", "quiet floor", r"\bquiet\s+(?:room|floor)\b"),
)

logger = logging.getLogger(__name__)

USER_SAFE_QUOTA_MESSAGE: Final[str] = (
    "Our concierge assistant is momentarily experiencing high demand. Live hotel hours, "
    "room verification, and the front desk remain available. Please try again in a moment."
)

_POLICY_OR_BOOKING_KEYWORDS: Final[tuple[str, ...]] = (
    "booking",
    "reservation",
    "checkout",
    "check-out",
    "policy",
    "menu",
    "ticket",
    "housekeeping",
    "room ",
)


def _is_quota_exhausted_error(exc: BaseException) -> bool:
    """Return True when an exception or its cause chain indicates a 429/quota error."""
    visited: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        text = str(current).lower()
        if "429" in text or "resource_exhausted" in text or "quota" in text:
            return True
        current = current.__cause__ or current.__context__
    return False


def _needs_llm_reflection(state: AgentState, user_query: str, draft: str) -> bool:
    """Return True only when optional LLM reflection adds value beyond deterministic checks."""
    if state.get("retrieved_context") or state.get("tool_trace"):
        return True
    combined = f"{user_query} {draft}".lower()
    for keywords in _SERVICE_KEYWORDS.values():
        if any(kw in combined for kw in keywords):
            return True
    return any(kw in combined for kw in _POLICY_OR_BOOKING_KEYWORDS)


def _normalize_hours_text(text: str) -> str:
    """Normalize dashes and whitespace for reliable hours comparison."""
    return re.sub(r"\s*[–—-]\s*", "-", text.replace(".", ":").lower())


def _latest_human_text(messages: list[AnyMessage]) -> str:
    """Return text of the most recent HumanMessage in state."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return extract_message_text(msg)
    return ""


def _latest_ai_message(messages: list[AnyMessage]) -> AIMessage | None:
    """Return the most recent AIMessage in state."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return msg
    return None


def _check_live_ops_compliance(
    *,
    user_query: str,
    draft: str,
    live_ops: list[HotelOp],
) -> str | None:
    """Deterministic reflection check against live `hotel_ops` hours and statuses."""
    query_lower = user_query.lower()
    draft_lower = draft.lower()
    draft_norm = _normalize_hours_text(draft)
    asks_about_hours = bool(_HOURS_INTENT_PATTERN.search(query_lower)) or bool(
        _TIME_MENTION_PATTERN.search(draft)
    )

    for op in live_ops:
        keywords = _SERVICE_KEYWORDS.get(op.service_key, (op.service_key,))
        mentioned = any(kw in query_lower or kw in draft_lower for kw in keywords)
        if not mentioned:
            continue

        if op.status in {"closed", "maintenance"}:
            acknowledges_closure = any(
                marker in draft_lower
                for marker in ("closed", "maintenance", "kapalı", "bakım", "unavailable")
            )
            if not acknowledges_closure:
                return (
                    f"Live hotel_ops shows {op.display_name} status is '{op.status}' "
                    f"(hours: {op.hours}). Update your answer to reflect this live status."
                )

        if asks_about_hours and op.hours:
            expected_norm = _normalize_hours_text(op.hours)
            if expected_norm not in draft_norm:
                return (
                    f"Live hotel_ops hours for {op.display_name} are '{op.hours}' "
                    f"(status: {op.status}). Update your answer to use these exact live hours."
                )

    return None


def build_gemini_admin_parser(
    settings: Settings | None = None,
) -> Callable[[str], dict[str, Any]] | None:
    """Build an optional Gemini structured-output parser for Admin NL commands."""
    cfg = settings or get_settings()
    cfg.configure_langsmith_env()
    if not cfg.has_gemini_api_key:
        return None

    llm = ChatGoogleGenerativeAI(
        model=cfg.GEMINI_CHAT_MODEL,
        google_api_key=SecretStr(cfg.GEMINI_API_KEY),
        temperature=0.0,
        timeout=25.0,
        max_retries=1,
    ).with_structured_output(AdminIntentSchema)

    agent_id = cfg.LANGSMITH_AGENT_ID.strip() or "hotelops"
    agent_env = cfg.LANGSMITH_AGENT_ENVIRONMENT.strip() or "local"

    def _parse(command_text: str) -> dict[str, Any]:
        result = llm.invoke(
            [
                SystemMessage(content=ADMIN_INTENT_SYSTEM_PROMPT),
                HumanMessage(content=command_text),
            ],
            config={
                "run_name": "hotelops_admin_intent_parser",
                "tags": ["hotelops", "admin", agent_env],
                "metadata": {
                    "agent_id": agent_id,
                    "environment": agent_env,
                },
            },
        )
        if isinstance(result, AdminIntentSchema):
            return result.model_dump()
        if isinstance(result, dict):
            return result
        return {"action_type": "teach_lesson", "content": command_text, "category": "general"}

    return _parse


class HotelOpsAgent:
    """Orchestrates the 4-node LangGraph concierge workflow (`agent->tools->reflection->memory`)."""

    def __init__(
        self,
        hotel_service: HotelService,
        knowledge_service: KnowledgeService,
        *,
        settings: Settings | None = None,
        chat_model: BaseChatModel | None = None,
        fallback_chat_model: BaseChatModel | None = None,
        reflection_model: BaseChatModel | None = None,
    ) -> None:
        """Initialize the agent with services, settings, and optional injected LLM models."""
        self._hotel_service = hotel_service
        self._knowledge_service = knowledge_service
        self._settings = settings or get_settings()
        self._settings.configure_langsmith_env()
        self._chat_model = chat_model
        self._fallback_chat_model = fallback_chat_model
        self._reflection_model = reflection_model

    def _get_chat_model(self) -> BaseChatModel:
        """Return injected chat model or initialize `ChatGoogleGenerativeAI`."""
        if self._chat_model is not None:
            return self._chat_model
        if not self._settings.has_gemini_api_key:
            raise AgentExecutionError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env to run the agent."
            )
        self._chat_model = ChatGoogleGenerativeAI(
            model=self._settings.GEMINI_CHAT_MODEL,
            google_api_key=SecretStr(self._settings.GEMINI_API_KEY),
            temperature=0.2,
            timeout=25.0,
            max_retries=1,
        )
        return self._chat_model

    def _get_fallback_chat_model(self) -> BaseChatModel | None:
        """Return injected fallback chat model or initialize `GEMINI_FALLBACK_MODEL`."""
        if self._fallback_chat_model is not None:
            return self._fallback_chat_model
        fallback_name = self._settings.GEMINI_FALLBACK_MODEL.strip()
        if (
            not fallback_name
            or fallback_name == self._settings.GEMINI_CHAT_MODEL
            or not self._settings.has_gemini_api_key
        ):
            return None
        self._fallback_chat_model = ChatGoogleGenerativeAI(
            model=fallback_name,
            google_api_key=SecretStr(self._settings.GEMINI_API_KEY),
            temperature=0.2,
            timeout=25.0,
            max_retries=1,
        )
        return self._fallback_chat_model

    def _build_compiled_graph(self, ctx: ToolSessionContext) -> Any:
        """Compile the 4-node StateGraph bound to a per-turn `ToolSessionContext`."""
        base_model = self._get_chat_model()
        tools = build_hotel_tools(self._hotel_service, self._knowledge_service, ctx)
        tool_map = {t.name: t for t in tools}
        model_with_tools = base_model.bind_tools(tools)

        def agent_node(state: AgentState) -> dict[str, Any]:
            live_ops = self._hotel_service.list_hotel_ops()
            system_prompt = build_concierge_system_prompt(
                live_ops=live_ops,
                verified_room=state.get("verified_room"),
                guest_profile=state.get("guest_profile"),
                retrieved_context=state.get("retrieved_context"),
                reflection_critique=state.get("reflection_critique"),
            )
            trimmed = trim_conversation_messages(state["messages"])
            prompt_messages: list[BaseMessage] = [SystemMessage(content=system_prompt), *trimmed]

            at_iteration_cap = state["iteration_count"] >= self._settings.MAX_AGENT_ITERATIONS
            try:
                if at_iteration_cap:
                    response = base_model.invoke(prompt_messages)
                else:
                    response = model_with_tools.invoke(prompt_messages)
            except Exception as exc:
                if not _is_quota_exhausted_error(exc):
                    raise
                logger.warning(
                    "Primary Gemini chat model hit 429/quota limit: %s",
                    exc,
                    exc_info=True,
                )
                fallback_model = self._get_fallback_chat_model()
                if fallback_model is None:
                    raise AgentExecutionError(USER_SAFE_QUOTA_MESSAGE) from exc
                try:
                    if at_iteration_cap:
                        response = fallback_model.invoke(prompt_messages)
                    else:
                        response = fallback_model.bind_tools(tools).invoke(prompt_messages)
                except Exception as fallback_exc:
                    if _is_quota_exhausted_error(fallback_exc):
                        logger.warning(
                            "Fallback Gemini chat model also hit 429/quota limit: %s",
                            fallback_exc,
                            exc_info=True,
                        )
                        raise AgentExecutionError(USER_SAFE_QUOTA_MESSAGE) from fallback_exc
                    raise

            if not isinstance(response, AIMessage):
                response = AIMessage(content=str(response))
            if not response.id:
                response.id = str(uuid.uuid4())

            has_tool_calls = bool(response.tool_calls) and not at_iteration_cap
            final_text = "" if has_tool_calls else extract_message_text(response)
            return {
                "messages": [response],
                "reflection_critique": None,
                "final_response": final_text,
            }

        def route_after_agent(state: AgentState) -> str:
            last_msg = state["messages"][-1] if state["messages"] else None
            if (
                isinstance(last_msg, AIMessage)
                and bool(last_msg.tool_calls)
                and state["iteration_count"] < self._settings.MAX_AGENT_ITERATIONS
            ):
                return "tools"
            return "reflection"

        def tools_node(state: AgentState) -> dict[str, Any]:
            last_msg = state["messages"][-1]
            tool_messages: list[ToolMessage] = []
            if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
                for call in last_msg.tool_calls:
                    name = str(call.get("name", ""))
                    call_id = str(call.get("id") or uuid.uuid4())
                    args = call.get("args") or {}
                    tool_obj = tool_map.get(name)
                    if tool_obj is None:
                        output = json.dumps(
                            {
                                "status": "error",
                                "error_type": "UnknownToolError",
                                "message": f"Tool {name!r} is not registered.",
                            }
                        )
                    else:
                        try:
                            output = str(tool_obj.invoke(args))
                        except Exception as exc:
                            output = json.dumps(
                                {
                                    "status": "error",
                                    "error_type": type(exc).__name__,
                                    "message": str(exc),
                                }
                            )
                    tool_messages.append(
                        ToolMessage(
                            content=output,
                            tool_call_id=call_id,
                            name=name,
                        )
                    )

            return {
                "messages": tool_messages,
                "verified_room": ctx.verified_room,
                "guest_profile": ctx.guest_profile,
                "retrieved_context": list(ctx.retrieved_context),
                "tool_trace": list(ctx.tool_trace),
                "iteration_count": state["iteration_count"] + 1,
            }

        def reflection_node(state: AgentState) -> dict[str, Any]:
            draft = state.get("final_response", "").strip()
            user_query = _latest_human_text(state["messages"])
            live_ops = self._hotel_service.list_hotel_ops()

            critique = _check_live_ops_compliance(
                user_query=user_query,
                draft=draft,
                live_ops=live_ops,
            )

            if (
                critique is None
                and self._reflection_model is not None
                and draft
                and _needs_llm_reflection(state, user_query, draft)
            ):
                try:
                    verdict = self._reflection_model.with_structured_output(
                        ReflectionVerdict
                    ).invoke(
                        [
                            SystemMessage(content=REFLECTION_SYSTEM_PROMPT),
                            HumanMessage(
                                content=build_reflection_user_prompt(
                                    user_query=user_query,
                                    draft_response=draft,
                                    live_ops=live_ops,
                                    guest_profile=state.get("guest_profile"),
                                    retrieved_context=state.get("retrieved_context", []),
                                )
                            ),
                        ]
                    )
                    if isinstance(verdict, ReflectionVerdict) and not verdict.passed:
                        critique = verdict.critique or "Align response with live hotel rules."
                except Exception:
                    critique = None

            if critique and state["reflection_count"] < self._settings.MAX_REFLECTION_RETRIES:
                updates: dict[str, Any] = {
                    "reflection_count": state["reflection_count"] + 1,
                    "reflection_critique": critique,
                }
                last_ai = _latest_ai_message(state["messages"])
                if last_ai is not None and last_ai.id:
                    updates["messages"] = [RemoveMessage(id=last_ai.id)]
                return updates

            return {"reflection_critique": None}

        def route_after_reflection(state: AgentState) -> str:
            if state.get("reflection_critique"):
                return "agent"
            return "memory_updater"

        def memory_updater_node(state: AgentState) -> dict[str, Any]:
            verified_room = state.get("verified_room")
            guest_profile = state.get("guest_profile")
            user_text = _latest_human_text(state["messages"])
            trace = list(state.get("tool_trace", []))

            if verified_room and user_text:
                saved_in_turn = any(
                    entry.get("tool") == "save_preference" and entry.get("status") == "ok"
                    for entry in trace
                )
                if not saved_in_turn:
                    for category, pref_value, pattern in _PREFERENCE_DETECTORS:
                        if re.search(pattern, user_text, re.IGNORECASE):
                            try:
                                updated_guest = self._hotel_service.save_guest_preference(
                                    verified_room=verified_room,
                                    category=category,
                                    preference=pref_value,
                                )
                                guest_profile = updated_guest.model_dump()
                            except HotelOpsError:
                                pass

            tools_used = list(
                dict.fromkeys(
                    str(entry.get("tool", "")) for entry in trace if entry.get("tool")
                )
            )
            tool_used_str = ", ".join(tools_used) if tools_used else "none"
            last_ai = _latest_ai_message(state["messages"])
            fallback_text = extract_message_text(last_ai) if last_ai is not None else ""
            final_answer = (
                state.get("final_response", "").strip()
                or fallback_text
                or "I am here to assist you."
            )

            log_entry = self._hotel_service.record_agent_log(
                room_number=verified_room,
                observation=user_text or "(empty input)",
                tool_used=tool_used_str,
                action_taken=final_answer[:600],
            )
            return {
                "guest_profile": guest_profile,
                "final_response": final_answer,
                "last_log_id": log_entry.id,
            }

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tools_node)
        graph.add_node("reflection", reflection_node)
        graph.add_node("memory_updater", memory_updater_node)

        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent",
            route_after_agent,
            {"tools": "tools", "reflection": "reflection"},
        )
        graph.add_edge("tools", "agent")
        graph.add_conditional_edges(
            "reflection",
            route_after_reflection,
            {"agent": "agent", "memory_updater": "memory_updater"},
        )
        graph.add_edge("memory_updater", END)
        return graph.compile()

    def run_turn(
        self,
        user_message: str,
        *,
        verified_room: str | None = None,
        guest_profile: dict[str, Any] | None = None,
        chat_history: list[AnyMessage] | None = None,
    ) -> AgentTurnResult:
        """Execute one full concierge turn through the 4-node LangGraph workflow."""
        cleaned_input = user_message.strip()
        if not cleaned_input:
            raise AgentExecutionError("User message cannot be empty.")

        ctx = ToolSessionContext(
            verified_room=verified_room,
            guest_profile=guest_profile,
        )
        compiled = self._build_compiled_graph(ctx)
        initial_messages: list[AnyMessage] = list(chat_history or [])
        initial_messages.append(HumanMessage(content=cleaned_input))

        initial_state: AgentState = {
            "messages": initial_messages,
            "verified_room": verified_room,
            "guest_profile": guest_profile,
            "retrieved_context": [],
            "iteration_count": 0,
            "reflection_count": 0,
            "reflection_critique": None,
            "tool_trace": [],
            "final_response": "",
            "last_log_id": None,
        }

        recursion_limit = max(
            15,
            self._settings.MAX_AGENT_ITERATIONS * 3
            + self._settings.MAX_REFLECTION_RETRIES * 3
            + 6,
        )
        agent_id = self._settings.LANGSMITH_AGENT_ID.strip() or "hotelops"
        agent_env = self._settings.LANGSMITH_AGENT_ENVIRONMENT.strip() or "local"
        invoke_config: dict[str, Any] = {
            "recursion_limit": recursion_limit,
            "run_name": "hotelops_concierge_turn",
            "tags": ["hotelops", "concierge", agent_env],
            "metadata": {
                "agent_id": agent_id,
                "environment": agent_env,
                "has_verified_room": verified_room is not None,
                "reflection_cap": self._settings.MAX_REFLECTION_RETRIES,
            },
        }
        try:
            final_state: dict[str, Any] = compiled.invoke(
                initial_state,
                config=invoke_config,
            )
        except HotelOpsError:
            raise
        except Exception as exc:
            if _is_quota_exhausted_error(exc):
                logger.warning("Gemini API quota exhausted during turn: %s", exc, exc_info=True)
                raise AgentExecutionError(USER_SAFE_QUOTA_MESSAGE) from exc
            raise AgentExecutionError(f"Agent execution failed: {exc}") from exc

        trace = list(final_state.get("tool_trace", []))
        tools_used = list(
            dict.fromkeys(str(entry.get("tool", "")) for entry in trace if entry.get("tool"))
        )
        return AgentTurnResult(
            response=str(final_state.get("final_response", "")),
            verified_room=final_state.get("verified_room"),
            guest_profile=final_state.get("guest_profile"),
            messages=list(final_state.get("messages", [])),
            tools_used=tools_used,
            tool_trace=trace,
            reflection_count=int(final_state.get("reflection_count", 0)),
            log_id=final_state.get("last_log_id"),
        )
