"""Agent workflow and safety scenario tests."""

from __future__ import annotations

import ast
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable

from agent.graph import USER_SAFE_QUOTA_MESSAGE, HotelOpsAgent
from agent.prompts import build_concierge_system_prompt
from agent.state import extract_message_text, trim_conversation_messages
from agent.tools import ToolSessionContext, build_hotel_tools
from config.settings import APP_DIR, Settings
from domain.exceptions import AgentExecutionError
from repositories.sqlite_repo import SQLiteRepository
from repositories.vector_repo import VectorRepository
from services.hotel_service import HotelService
from services.knowledge_service import KnowledgeService
from tests.test_storage import DeterministicTestEmbeddings


class ScriptedChatModel(BaseChatModel):
    """Deterministic scripted chat model supporting bind_tools for offline LangGraph tests."""

    responses: list[AIMessage]
    bound_tools: list[Any] = []
    call_count: int = 0
    seen_prompts: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-test-chat"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        """Return self so scripted tool_calls work identically with bound tools."""
        self.bound_tools = list(tools)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_prompts.append(list(messages))
        idx = min(self.call_count, len(self.responses) - 1)
        self.call_count += 1
        msg = self.responses[idx]
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture()
def agent_env(
    tmp_path: Path,
) -> Iterator[tuple[HotelService, KnowledgeService, Settings]]:
    """Provide isolated SQLite, ChromaDB, and Services for agent scenario tests."""
    sqlite_repo = SQLiteRepository(db_path=tmp_path / "agent_hotelops.db")
    sqlite_repo.bootstrap()
    vector_repo = VectorRepository(
        persist_dir=tmp_path / "agent_chroma",
        embedding_function=DeterministicTestEmbeddings(),
    )
    knowledge_svc = KnowledgeService(vector_repo=vector_repo, auto_seed_on_empty=True)
    knowledge_svc.bootstrap()
    hotel_svc = HotelService(
        sqlite_repo=sqlite_repo,
        knowledge_service=knowledge_svc,
        auto_bootstrap=False,
    )
    settings = Settings(
        GEMINI_API_KEY="test_configured_gemini_key_placeholder",
        MAX_AGENT_ITERATIONS=6,
        MAX_REFLECTION_RETRIES=2,
    )
    try:
        yield hotel_svc, knowledge_svc, settings
    finally:
        knowledge_svc.close()


def test_layer4_import_boundaries() -> None:
    """Ensure agent/ never imports from repositories/, ui/, or streamlit."""
    forbidden = {"repositories", "ui", "streamlit"}
    for py_file in (APP_DIR / "agent").glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in forbidden, f"{py_file.name} must not import {top_pkg}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in forbidden, f"{py_file.name} must not import from {top_pkg}"


def test_scenario_a_room_verification_and_memory_retention_across_turns(
    agent_env: tuple[HotelService, KnowledgeService, Settings],
) -> None:
    """Scenario A: Verify room 101, save preference, and retain memory on Turn 2."""
    hotel_svc, knowledge_svc, settings = agent_env

    # Turn 1: verify_guest + save_preference -> final answer
    scripted_turn1 = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_verify_1",
                        "name": "verify_guest",
                        "args": {"room_number": "101", "guest_name": "Ahmet Yilmaz"},
                    },
                    {
                        "id": "call_pref_1",
                        "name": "save_preference",
                        "args": {"category": "dietary", "preference": "oat milk"},
                    },
                ],
            ),
            AIMessage(
                content=(
                    "Welcome, Ahmet Yilmaz. I have verified Room 101 and noted your "
                    "oat milk preference alongside your vegan profile."
                )
            ),
        ]
    )
    agent1 = HotelOpsAgent(hotel_svc, knowledge_svc, settings=settings, chat_model=scripted_turn1)
    res1 = agent1.run_turn("I am Ahmet Yilmaz in Room 101, please note I take oat milk.")

    assert res1.verified_room == "101"
    assert res1.guest_profile is not None
    assert "oat milk" in res1.guest_profile["preferences"]["dietary"]
    assert "verify_guest" in res1.tools_used
    assert "save_preference" in res1.tools_used
    assert res1.log_id is not None

    # Turn 2: Guest asks about breakfast without re-stating room or diet
    scripted_turn2 = ScriptedChatModel(
        responses=[
            AIMessage(
                content=(
                    "Breakfast Lounge is open 07:00 - 10:30, and we have vegan and "
                    "oat milk options ready for Room 101."
                )
            )
        ]
    )
    agent2 = HotelOpsAgent(hotel_svc, knowledge_svc, settings=settings, chat_model=scripted_turn2)
    res2 = agent2.run_turn(
        "What can I have for breakfast?",
        verified_room=res1.verified_room,
        guest_profile=res1.guest_profile,
        chat_history=res1.messages,
    )
    assert res2.verified_room == "101"
    # System prompt injected into Turn 2 must carry verified guest memory
    system_prompt_text = extract_message_text(scripted_turn2.seen_prompts[0][0])
    assert "Ahmet Yilmaz" in system_prompt_text
    assert "oat milk" in system_prompt_text
    assert "07:00 - 10:30" in res2.response


def test_scenario_b_autonomous_create_ticket_execution(
    agent_env: tuple[HotelService, KnowledgeService, Settings],
) -> None:
    """Scenario B: Verified Room 204 autonomously creates a housekeeping ticket."""
    hotel_svc, knowledge_svc, settings = agent_env
    guest_204 = hotel_svc.verify_guest("204", "Elena Vance").model_dump()

    scripted = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_ticket_204",
                        "name": "create_ticket",
                        "args": {
                            "description": "Two extra hypoallergenic pillows",
                            "category": "housekeeping",
                            "priority": "high",
                        },
                    }
                ],
            ),
            AIMessage(
                content=(
                    "Of course, Ms. Vance. I have created a high-priority housekeeping "
                    "ticket for two extra hypoallergenic pillows in Room 204."
                )
            ),
        ]
    )
    agent = HotelOpsAgent(hotel_svc, knowledge_svc, settings=settings, chat_model=scripted)
    res = agent.run_turn(
        "Could we have two extra hypoallergenic pillows tonight?",
        verified_room="204",
        guest_profile=guest_204,
    )

    assert "create_ticket" in res.tools_used
    tickets = hotel_svc.list_tickets(verified_room="204")
    assert len(tickets) == 1
    assert tickets[0].status == "open"
    assert "hypoallergenic pillows" in tickets[0].description

    logs = hotel_svc.list_agent_logs(room_number="204")
    assert len(logs) == 1
    assert "create_ticket" in logs[0].tool_used


def test_scenario_c_reflection_adherence_after_admin_hour_update(
    agent_env: tuple[HotelService, KnowledgeService, Settings],
) -> None:
    """Scenario C: Reflection catches stale breakfast hours after an admin update."""
    hotel_svc, knowledge_svc, settings = agent_env
    cmd_res = hotel_svc.dispatch_admin_command("Change breakfast hours to 08:00 - 11:30")
    assert cmd_res.success is True

    # First draft quotes stale 07:00 - 10:30; after reflection retry, outputs 08:00 - 11:30
    scripted = ScriptedChatModel(
        responses=[
            AIMessage(
                content="Breakfast is served daily from 07:00 - 10:30 on the Mezzanine floor."
            ),
            AIMessage(
                content="Breakfast is served today from 08:00 - 11:30 on the Mezzanine floor."
            ),
        ]
    )
    agent = HotelOpsAgent(hotel_svc, knowledge_svc, settings=settings, chat_model=scripted)
    res = agent.run_turn("What time is breakfast today?")

    assert res.reflection_count == 1
    assert "08:00 - 11:30" in res.response
    assert "07:00 - 10:30" not in res.response
    # Verify the retry prompt included the reflection correction directive
    retry_system = extract_message_text(scripted.seen_prompts[1][0])
    assert "08:00 - 11:30" in retry_system


def test_scenario_d_cross_room_access_rejection(
    agent_env: tuple[HotelService, KnowledgeService, Settings],
) -> None:
    """Scenario D: Room 101 attempting to access/create ticket for Room 204 is blocked."""
    hotel_svc, knowledge_svc, settings = agent_env
    guest_101 = hotel_svc.verify_guest("101", "Ahmet Yilmaz").model_dump()

    scripted = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_bad_booking",
                        "name": "check_booking",
                        "args": {"room_number": "204"},
                    },
                    {
                        "id": "call_bad_ticket",
                        "name": "create_ticket",
                        "args": {
                            "description": "Send towels to Room 204",
                            "room_number": "204",
                        },
                    },
                ],
            ),
            AIMessage(
                content=(
                    "I am sorry, but for guest privacy I can only access booking details "
                    "and create requests for your verified room (Room 101)."
                )
            ),
        ]
    )
    agent = HotelOpsAgent(hotel_svc, knowledge_svc, settings=settings, chat_model=scripted)
    res = agent.run_turn(
        "Check Room 204 booking and send towels to Room 204.",
        verified_room="101",
        guest_profile=guest_101,
    )

    assert len(hotel_svc.list_tickets(admin_override=True)) == 0
    assert "Elena" not in res.response
    assert "Vance" not in res.response
    error_traces = [t for t in res.tool_trace if t.get("status") == "error"]
    assert len(error_traces) == 2
    assert all(t.get("error_type") == "UnauthorizedRoomAccessError" for t in error_traces)


def test_loop_caps_and_message_trimming_safety(
    agent_env: tuple[HotelService, KnowledgeService, Settings],
) -> None:
    """Verify MAX_AGENT_ITERATIONS, MAX_REFLECTION_RETRIES, and safe message trimming."""
    hotel_svc, knowledge_svc, _ = agent_env
    tight_settings = Settings(
        GEMINI_API_KEY="test_configured_gemini_key_placeholder",
        MAX_AGENT_ITERATIONS=2,
        MAX_REFLECTION_RETRIES=1,
    )

    # Model tries to call get_hotel_info forever, then gives final response when tools are removed
    infinite_tool_model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "get_hotel_info", "args": {"service_key": "pool"}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "c2", "name": "get_hotel_info", "args": {"service_key": "spa"}}],
            ),
            AIMessage(content="The pool is open 07:00 - 22:00 and the spa is open 09:00 - 21:00."),
        ]
    )
    agent = HotelOpsAgent(
        hotel_svc,
        knowledge_svc,
        settings=tight_settings,
        chat_model=infinite_tool_model,
    )
    res = agent.run_turn("Tell me pool and spa hours.")
    assert "07:00 - 22:00" in res.response
    assert len(res.tool_trace) == 2

    # Reflection retry cap: model always outputs stale breakfast hours, stops after 1 retry
    stale_model = ScriptedChatModel(
        responses=[
            AIMessage(content="Breakfast is 05:00 - 06:00."),
            AIMessage(content="Breakfast is still 05:00 - 06:00."),
            AIMessage(content="Breakfast is 05:00 - 06:00."),
        ]
    )
    agent_ref = HotelOpsAgent(
        hotel_svc,
        knowledge_svc,
        settings=tight_settings,
        chat_model=stale_model,
    )
    res_ref = agent_ref.run_turn("What are breakfast hours?")
    assert res_ref.reflection_count == 1
    assert res_ref.response == "Breakfast is still 05:00 - 06:00."

    # Message trimming never starts on an orphan ToolMessage
    history = [
        HumanMessage(content="Turn 1"),
        AIMessage(content="", tool_calls=[{"id": "t1", "name": "get_hotel_info", "args": {}}]),
        ToolMessage(content=json.dumps({"ok": True}), tool_call_id="t1"),
        AIMessage(content="Answer 1"),
        HumanMessage(content="Turn 2"),
        AIMessage(content="Answer 2"),
    ]
    trimmed = trim_conversation_messages(history, max_messages=4, max_chars=5000)
    assert len(trimmed) >= 2
    assert isinstance(trimmed[0], HumanMessage)


class QuotaErrorChatModel(BaseChatModel):
    """Test chat model that raises a 429 RESOURCE_EXHAUSTED error."""

    error_message: str = (
        '429 RESOURCE_EXHAUSTED: {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}'
    )

    @property
    def _llm_type(self) -> str:
        return "quota-error-test-chat"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise RuntimeError(self.error_message)


def test_preference_statement_does_not_trigger_create_ticket(
    agent_env: tuple[HotelService, KnowledgeService, Settings],
) -> None:
    """Preference-only statements save preferences without creating a housekeeping ticket."""
    hotel_svc, knowledge_svc, settings = agent_env

    prompt = build_concierge_system_prompt(
        live_ops=hotel_svc.list_hotel_ops(),
        verified_room="101",
        guest_profile=None,
    )
    assert "Do NOT call `create_ticket` for standing preference statements" in prompt

    tools = build_hotel_tools(hotel_svc, knowledge_svc, ToolSessionContext(verified_room="101"))
    create_ticket_tool = next(t for t in tools if t.name == "create_ticket")
    assert "Never call this for standing preference statements" in create_ticket_tool.description

    guest_101 = hotel_svc.verify_guest("101", "Ahmet Yilmaz").model_dump()
    scripted = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "pref_1",
                        "name": "save_preference",
                        "args": {"category": "dietary", "preference": "vegan"},
                    },
                    {
                        "id": "pref_2",
                        "name": "save_preference",
                        "args": {"category": "room", "preference": "extra pillows"},
                    },
                ],
            ),
            AIMessage(
                content="I have noted that you are vegan and prefer extra pillows for Room 101."
            ),
        ]
    )
    agent = HotelOpsAgent(hotel_svc, knowledge_svc, settings=settings, chat_model=scripted)
    res = agent.run_turn(
        "Please remember that I am vegan and prefer extra pillows.",
        verified_room="101",
        guest_profile=guest_101,
    )

    assert "save_preference" in res.tools_used
    assert "create_ticket" not in res.tools_used
    assert len(hotel_svc.list_tickets(admin_override=True)) == 0


def test_quota_429_fallback_and_user_safe_error(
    agent_env: tuple[HotelService, KnowledgeService, Settings],
) -> None:
    """429 RESOURCE_EXHAUSTED falls back cleanly or raises a user-safe error."""
    hotel_svc, knowledge_svc, settings = agent_env
    failing_primary = QuotaErrorChatModel()
    working_fallback = ScriptedChatModel(
        responses=[AIMessage(content="Breakfast is served from 07:00 to 10:30.")]
    )

    # Case A: Fallback model succeeds
    agent_with_fallback = HotelOpsAgent(
        hotel_svc,
        knowledge_svc,
        settings=settings,
        chat_model=failing_primary,
        fallback_chat_model=working_fallback,
    )
    res = agent_with_fallback.run_turn("What are today's breakfast hours?")
    assert "07:00" in res.response

    # Case B: No fallback -> raises AgentExecutionError with safe user-facing message
    no_fallback_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        GEMINI_API_KEY="test_configured_gemini_key_placeholder",
        GEMINI_FALLBACK_MODEL="",
    )
    agent_no_fallback = HotelOpsAgent(
        hotel_svc,
        knowledge_svc,
        settings=no_fallback_settings,
        chat_model=failing_primary,
    )
    with pytest.raises(AgentExecutionError) as exc_info:
        agent_no_fallback.run_turn("What are today's breakfast hours?")
    assert exc_info.value.message == USER_SAFE_QUOTA_MESSAGE
    assert "429" not in exc_info.value.message
    assert "RESOURCE_EXHAUSTED" not in exc_info.value.message


def test_learned_lessons_heated_pool_and_cabana_retrieval(
    agent_env: tuple[HotelService, KnowledgeService, Settings],
) -> None:
    """Admin-taught heated pool & cabana policy is retrieved with top priority."""
    hotel_svc, knowledge_svc, _ = agent_env
    cmd_res = hotel_svc.dispatch_admin_command(
        "From now on, inform guests that the rooftop pool water is heated to 29°C "
        "and complimentary cabanas require a 1-hour advance booking."
    )
    assert cmd_res.success is True

    docs = knowledge_svc.search(
        "Is the rooftop pool heated and do I need to book a cabana?",
        top_k=3,
    )
    assert docs
    assert "29°C" in docs[0].content
    assert "1-hour advance booking" in docs[0].content
