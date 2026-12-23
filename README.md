<div align="center">

# 🏨 HotelOps Agent

**Autonomous 5-Star Hotel Concierge & Operations Portal**

Built with **LangGraph**, **Google Gemini**, **ChromaDB**, **SQLite**, **LangSmith**, and **Streamlit**.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Agent-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/langgraph)
[![Google Gemini](https://img.shields.io/badge/Google-Gemini_API-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Multipage_UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Hybrid_RAG-FF6F00?style=for-the-badge)](https://www.trychroma.com/)
[![Tests](https://img.shields.io/badge/Pytest-36_Passing-2EA043?style=for-the-badge&logo=pytest&logoColor=white)](#testing--code-quality)

</div>

---

## Overview

**HotelOps Agent** is an autonomous hospitality assistant and hotel operations dashboard for **The Obsidian Grand**. It combines a **4-node LangGraph reasoning loop** with **strict room-level isolation**, **real-time SQLite operational rules**, and a **ChromaDB Learning Element** that continuously improves from administrator corrections and guest feedback.

---

## Core Features

| Capability | Description |
| :--- | :--- |
| **Autonomous Guest Concierge** | Natural-language room verification, multi-turn preference memory (`vegan`, `extra pillows`, etc.), live amenity hours, and autonomous housekeeping ticket creation. |
| **Strict Room-Level Isolation** | Server-side `ToolSessionContext` + `HotelService` guards prevent cross-room data leaks, impersonation, or unauthorized work orders (`UnauthorizedRoomAccessError`). |
| **Self-Reflection Loop** | Validates draft replies against live `hotel_ops` hours/closures before responding, automatically revising violations via `RemoveMessage`. |
| **Hybrid RAG & Learning Element** | Searches `hotel_knowledge` and `learned_lessons` using semantic + lexical scoring, prioritizing verified admin corrections with room PII redaction. |
| **Multipage Admin Portal** | Auth-gated dashboard (`demo`/`demo`) with live KPIs, natural-language rule/lesson dispatcher, 2x2 quick service controls, ticket completion, and PEAS activity logs. |
| **Quota & Resilience Hardening** | Automatic fallback to `GEMINI_FALLBACK_MODEL` on `429 RESOURCE_EXHAUSTED` errors, context-window trimming, and user-safe error handling. |

---

## Architecture

HotelOps enforces a **strict 5-layer unidirectional architecture** (verified automatically via AST import-boundary tests):

```mermaid
flowchart TD
    L5["Layer 5 — Presentation (app.py, ui/)"]
    L4["Layer 4 — Autonomous Agent (agent/)"]
    L3["Layer 3 — Business Services (services/)"]
    L2["Layer 2 — Repositories (repositories/)"]
    L1["Layer 1 — Config & Domain (config/, domain/)"]

    L5 --> L4
    L5 --> L3
    L4 --> L3
    L3 --> L2
    L4 --> L1
    L3 --> L1
    L2 --> L1
```

- **UI (`ui/`)** and **Agent (`agent/`)** never import `repositories/`, `sqlite3`, or `chromadb` directly—all operations flow through **`services/`**.
- All business logic is 100% decoupled from Streamlit and unit-tested with `pytest`.

---

## Agent Workflow & Tools

```mermaid
flowchart LR
    S(["START"]) --> A["agent (Gemini + @tool)"]
    A -->|"tool_calls & iter < cap"| T["tools (6 @tool nodes)"]
    T --> A
    A -->|"draft ready"| R["reflection (Live Rules Audit)"]
    R -->|"violation & retry < cap"| A
    R -->|"compliant"| M["memory_updater (Prefs & Logs)"]
    M --> E(["END"])
```

### 6 Focused `@tool` Functions

| Tool | Purpose | Security & Policy |
| :--- | :--- | :--- |
| `verify_guest` | Verifies room number + guest name against SQLite | Rejects cross-room re-verification once a room is bound |
| `save_preference` | Persists standing dietary or room preferences | Deduplicates entries; scoped strictly to the verified room |
| `get_hotel_info` | Queries live `hotel_ops` hours, status, and notes | Reads real-time operational state (`breakfast`, `pool`, `spa`, `daily_events`) |
| `search_docs` | Hybrid search over `hotel_knowledge` & `learned_lessons` | Retrieved content is isolated inside `<untrusted_reference_data>` |
| `create_ticket` | Creates `#HK-xxxx` housekeeping/maintenance work orders | Triggered only for explicit action/delivery requests, not preferences |
| `check_booking` | Checks check-in/out dates and late check-out eligibility | Enforces verified room ownership |

---

## Project Structure

```text
App/
├── app.py                        # Multipage Streamlit entrypoint & navigation auth gate
├── pyproject.toml                # pytest, ruff, and mypy configuration
├── requirements.txt              # Project dependencies
├── .env.example                  # Environment variable template
├── .streamlit/
│   └── config.toml               # Dark luxury theme tokens (#0E1117, #161B22, #D4AF37)
├── config/
│   └── settings.py               # Pydantic BaseSettings & LangSmith env configuration
├── domain/
│   ├── exceptions.py             # HotelOpsError hierarchy
│   └── models.py                 # Strict Pydantic v2 domain models
├── repositories/
│   ├── sqlite_repo.py            # Parameterized SQLite CRUD & idempotent seeding
│   └── vector_repo.py            # Persistent ChromaDB client & Gemini embeddings
├── services/
│   ├── __init__.py               # Service composition factory
│   ├── hotel_service.py          # Room isolation, live ops, tickets, admin NL dispatcher
│   └── knowledge_service.py      # Hybrid RAG search, PII redaction & Learning Element
├── agent/
│   ├── state.py                  # AgentState, AgentTurnResult & message trimming
│   ├── prompts.py                # 5-Step Concierge Prompt, Reflection & Admin schemas
│   ├── tools.py                  # 6 @tool definitions with ToolSessionContext
│   └── graph.py                  # 4-node StateGraph, 429 fallback & loop caps
├── ui/
│   ├── runtime.py                # @st.cache_resource runtime & CSS injection
│   ├── styles.css                # Keyed luxury container accents
│   ├── guest_view.py             # Guest concierge chat, sidebar memory & feedback
│   ├── admin_login_view.py       # Demo admin sign-in view
│   ├── admin_view.py             # KPIs, NL commands, 2x2 controls, tickets & logs
│   └── pages/
│       ├── guest_concierge.py    # Guest page entrypoint
│       ├── admin_login.py        # Admin login page entrypoint
│       └── hotel_admin.py        # Auth-guarded admin page entrypoint
└── tests/
    ├── test_storage.py           # Config, domain, SQLite & ChromaDB tests
    ├── test_services.py          # Service rules, room isolation & RAG priority tests
    ├── test_scenarios.py         # LangGraph end-to-end scenarios & 429 fallback tests
    └── test_ui.py                # Multipage AppTest & admin auth gate tests
```

---

## Quick Start

### 1. Create a Python 3.12 Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` and add your `GEMINI_API_KEY` (and optionally `LANGSMITH_API_KEY` with `LANGSMITH_TRACING=true`).

### 3. Run the Application

```powershell
.\venv\Scripts\streamlit.exe run app.py
```

Open **http://localhost:8501** in your browser.

---

## Demo Credentials & Seeded Data

### Admin Portal
- **Username:** `demo`
- **Password:** `demo`
- **Security Note:** Set `SHOW_ADMIN_DEMO_HINT=false` and strong credentials in `.env` when deploying outside local demo environments.

### Seeded Test Guests
| Room | Guest Name | Late Check-out | Initial Preferences |
| :---: | :--- | :---: | :--- |
| `101` | Ahmet Yilmaz | `14:00` | `vegan`, `quiet floor` |
| `204` | Elena Vance | Not eligible | `gluten-free`, `extra pillows` |
| `305` | Marcus Chen | `15:00` | `nut allergy`, `hypoallergenic bedding`, `high floor` |

---

## Configuration Reference

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `""` | Google Gemini API key (required for live chat & embeddings) |
| `GEMINI_CHAT_MODEL` | `gemini-3.6-flash` | Primary Gemini chat model |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` | Automatic fallback model on `429 RESOURCE_EXHAUSTED` |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Gemini embedding model for ChromaDB |
| `LANGSMITH_TRACING` | `false` | Enable LangSmith observability |
| `LANGSMITH_ENDPOINT` | `https://api.smith.langchain.com` | LangSmith API endpoint |
| `LANGSMITH_AGENT_ID` | `hotelops` | LangSmith Agent Addressing ID |
| `LANGSMITH_AGENT_ENVIRONMENT` | `local` | LangSmith target environment (`local`, `development`, `staging`, `production`) |
| `MAX_AGENT_ITERATIONS` | `6` | Maximum tool-calling iterations per turn |
| `MAX_REFLECTION_RETRIES` | `2` | Maximum reflection self-correction retries per turn |
| `SHOW_ADMIN_DEMO_HINT` | `true` | Show or hide the demo credential hint on the Admin sign-in page |

---

## Testing & Code Quality

Run the full verification suite from `App/`:

```powershell
# Run all unit, integration, scenario, and Streamlit AppTest checks
.\venv\Scripts\python.exe -m pytest -v

# Lint check
.\venv\Scripts\python.exe -m ruff check .

# Static type check
.\venv\Scripts\python.exe -m mypy .
```
