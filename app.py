"""
app.py
======
Streamlit frontend for the Nutrition RAG system.
Warm editorial aesthetic — cream, forest green, copper accents.

Usage:
    streamlit run app.py
"""

import streamlit as st
import os
import sys
import json
import html
import uuid
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from agents import NutritionAssistant
import settings  # loads .env + normalized paths

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="NutriRAG",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS — warm editorial: cream paper, forest green, copper
# ---------------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;1,400&family=Crimson+Pro:ital,wght@0,300;0,400;0,500;1,300&family=JetBrains+Mono:wght@300;400&display=swap');

:root {
    --cream:    #f7f3eb;
    --paper:    #fffdf8;
    --warm:     #f0e8d6;
    --forest:   #2d5a3d;
    --forest2:  #3d7a52;
    --copper:   #b5712a;
    --copper2:  #d4904a;
    --ink:      #1e1e1a;
    --ink2:     #3d3d35;
    --muted:    #8a8578;
    --border:   #ddd5c2;
    --border2:  #c8bba4;
}

* { box-sizing: border-box; }

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stDecoration"] { display: none; }

.stApp {
    background: var(--cream);
    font-family: 'Crimson Pro', Georgia, serif;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--forest) !important;
    border-right: none;
}
[data-testid="stSidebar"] > div {
    padding: 2rem 1.4rem;
}
[data-testid="stSidebar"] * {
    color: #d4e8d8 !important;
    font-family: 'Crimson Pro', serif !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.12) !important;
    margin: 1rem 0 !important;
}

.app-name {
    font-family: 'Playfair Display', serif !important;
    font-size: 1.9rem !important;
    font-weight: 600 !important;
    color: var(--cream) !important;
    letter-spacing: -0.5px;
    line-height: 1.1;
    margin-bottom: 0.15rem;
}
.app-tagline {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.6rem !important;
    color: rgba(212,232,216,0.55) !important;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 1.6rem;
}

/* Sidebar metrics */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 8px !important;
    padding: 0.6rem 0.8rem !important;
}
[data-testid="metric-container"] label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.6rem !important;
    color: rgba(212,232,216,0.55) !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Playfair Display', serif !important;
    font-size: 1.5rem !important;
    color: var(--cream) !important;
}

/* Sidebar labels */
.sidebar-label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.6rem !important;
    color: rgba(212,232,216,0.5) !important;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 0.5rem;
    margin-top: 0.8rem;
    display: block;
}

/* Sidebar slider */
[data-testid="stSlider"] * { color: #d4e8d8 !important; }
[data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.65rem !important;
}
[data-baseweb="slider"] [role="slider"] {
    background: var(--copper2) !important;
    border-color: var(--copper2) !important;
}
[data-baseweb="slider"] div[aria-hidden] { background: var(--copper2) !important; }

/* Sidebar toggles */
[data-testid="stToggle"] * { color: #d4e8d8 !important; font-size: 0.85rem !important; }
[data-baseweb="checkbox"] [data-checked] { background: var(--copper2) !important; border-color: var(--copper2) !important; }

/* Sidebar button */
.stButton > button {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    color: rgba(212,232,216,0.7) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.5px;
    border-radius: 6px !important;
    padding: 0.4rem 0.9rem !important;
    width: 100%;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: rgba(255,255,255,0.12) !important;
    color: var(--cream) !important;
    border-color: rgba(255,255,255,0.25) !important;
}

/* ── Main area ── */
.block-container {
    padding: 2.5rem 3rem 2rem !important;
    max-width: 860px !important;
}

/* Welcome */
.welcome-wrap {
    text-align: center;
    padding: 3rem 0 2rem;
}
.welcome-title {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    font-weight: 400;
    font-style: italic;
    color: var(--forest);
    letter-spacing: -1px;
    line-height: 1.1;
    margin-bottom: 0.5rem;
}
.welcome-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    letter-spacing: 2.5px;
    text-transform: uppercase;
    margin-bottom: 2.5rem;
}
.welcome-divider {
    width: 40px;
    height: 2px;
    background: var(--copper);
    margin: 0 auto 2.5rem;
    border-radius: 1px;
}

/* ── Chat messages ── */
.msg-user {
    background: var(--warm);
    border: 1px solid var(--border);
    border-radius: 16px 16px 4px 16px;
    padding: 1rem 1.3rem;
    margin: 1rem 0 1rem 4rem;
    font-family: 'Crimson Pro', serif;
    font-size: 1.05rem;
    color: var(--ink);
    line-height: 1.65;
}

.msg-bot {
    background: var(--paper);
    border: 1px solid var(--border);
    border-left: 3px solid var(--forest2);
    border-radius: 4px 16px 16px 16px;
    padding: 1.1rem 1.4rem;
    margin: 1rem 4rem 1rem 0;
    font-family: 'Crimson Pro', serif;
    font-size: 1.05rem;
    color: var(--ink);
    line-height: 1.75;
}

.msg-chat {
    background: var(--paper);
    border: 1px solid var(--border);
    border-left: 3px solid var(--copper);
    border-radius: 4px 16px 16px 16px;
    padding: 1.1rem 1.4rem;
    margin: 1rem 4rem 1rem 0;
    font-family: 'Crimson Pro', serif;
    font-size: 1.05rem;
    color: var(--ink);
    line-height: 1.75;
}

/* Intent badge */
.intent-row {
    display: flex;
    justify-content: flex-end;
    margin: 0.3rem 4rem 0.1rem 0;
}
.intent-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    padding: 2px 10px;
    border-radius: 20px;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.pill-nutrition { background: #e8f2ea; color: var(--forest); border: 1px solid #b8d8bc; }
.pill-general   { background: #fef3e2; color: var(--copper); border: 1px solid #f0d4a0; }
.pill-out       { background: #fdecea; color: #c0392b; border: 1px solid #f5b5b0; }

/* Source pills */
.source-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin: 0.3rem 4rem 0.2rem 0;
    justify-content: flex-end;
}
.src-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    background: var(--warm);
    border: 1px solid var(--border2);
    border-radius: 20px;
    padding: 2px 9px;
    color: var(--muted);
}
.src-pill b { color: var(--forest2); font-weight: 500; }

/* Chat input */
[data-testid="stChatInput"] textarea {
    background: var(--paper) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 12px !important;
    font-family: 'Crimson Pro', serif !important;
    font-size: 1rem !important;
    color: var(--ink) !important;
    padding: 0.8rem 1rem !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: var(--forest2) !important;
    box-shadow: 0 0 0 2px rgba(61,122,82,0.12) !important;
}
[data-testid="stChatInput"] button {
    background: var(--forest) !important;
    border-radius: 8px !important;
    color: var(--cream) !important;
}
[data-testid="stChatInput"] button:hover {
    background: var(--forest2) !important;
}

/* Spinner */
.stSpinner * { color: var(--forest) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--cream); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 2px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cache assistant
# ---------------------------------------------------------------------------
# Key the cache on core module mtimes so edits to routing/RAG reload the assistant.
# Otherwise @st.cache_resource keeps the first NutritionAssistant forever (stale RouterAgent).


def _rag_code_stamp() -> tuple:
    root = Path(__file__).resolve().parent
    names = ("agents.py", "generator.py", "retriever.py", "settings.py", "app.py")
    out = []
    for name in names:
        p = root / name
        if p.is_file():
            out.append(p.stat().st_mtime_ns)
    return tuple(out)


def get_assistant() -> NutritionAssistant:
    """
    Keep one NutritionAssistant per session, but rebuild when core code files change.
    @st.cache_resource can keep a stale instance across edits; session_state + mtime does not.
    """
    stamp = _rag_code_stamp()
    key = "_nutrition_assistant"
    stamp_key = "_nutrition_assistant_stamp"
    if stamp_key not in st.session_state or st.session_state[stamp_key] != stamp:
        st.session_state[key] = NutritionAssistant(top_k=5)
        st.session_state[stamp_key] = stamp
    return st.session_state[key]

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "messages"         not in st.session_state: st.session_state.messages         = []
if "total_questions"  not in st.session_state: st.session_state.total_questions  = 0
if "nutrition_count"  not in st.session_state: st.session_state.nutrition_count  = 0

# ---------------------------------------------------------------------------
# Lightweight persistence (keeps chat on refresh)
# ---------------------------------------------------------------------------

@st.cache_resource
def _run_id() -> str:
    # Stable for the lifetime of the Streamlit server process.
    # When you re-run/restart the app, this changes => new chat.
    return uuid.uuid4().hex

def _chat_history_path() -> str:
    # If user explicitly sets a file path, honor it (persist across restarts).
    explicit = os.getenv("CHAT_HISTORY_FILE")
    if explicit and explicit.strip():
        p = Path(explicit.strip())
        if not p.is_absolute():
            p = Path(settings.PROJECT_ROOT) / p  # type: ignore[attr-defined]
        return str(p)

    # Default: persist only within the current server run.
    base = Path(settings.PROJECT_ROOT) / ".chat"  # type: ignore[attr-defined]
    base.mkdir(parents=True, exist_ok=True)
    return str(base / f"chat_{_run_id()}.json")

CHAT_HISTORY_PATH = _chat_history_path()

_RAG_HEADERS = (
    "📌 Direct Answer",
    "🧩 Reasoning Steps",
    "📊 Details",
    "📚 Sources",
    "⚠️ Notes",
)

def _format_rag_sections(text: str) -> str:
    """
    Ensure RAG sections render as:
        📌 Direct Answer:
        <content>

        🧩 Reasoning Steps:
        <content>

        📊 Details:
        <content>

    (blank line between sections, and not between the headers and the content)
    """
    if not text:
        return text

    lines = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        matched = next((h for h in _RAG_HEADERS if stripped.startswith(h)), None)
        if matched:
            # Ensure exactly one blank line *between sections* (i.e. before headers),
            # but never insert a blank line between header and its content.
            if lines:
                while lines and lines[-1].strip() == "":
                    lines.pop()
                lines.append("")
            lines.append(f"{matched}:")
        else:
            lines.append(raw_line)

    return "\n".join(lines).strip()

def _to_safe_html(text: str) -> str:
    # Escape any user/model HTML, then render newlines as <br>
    return html.escape(text).replace("\n", "<br>")

def _save_chat_state() -> None:
    data = {
        "messages": st.session_state.messages,
        "total_questions": st.session_state.total_questions,
        "nutrition_count": st.session_state.nutrition_count,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(CHAT_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def _load_chat_state() -> None:
    if not os.path.exists(CHAT_HISTORY_PATH):
        return
    try:
        with open(CHAT_HISTORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f) or {}
        msgs = data.get("messages")
        if isinstance(msgs, list):
            st.session_state.messages = msgs
        st.session_state.total_questions = int(data.get("total_questions", st.session_state.total_questions))
        st.session_state.nutrition_count = int(data.get("nutrition_count", st.session_state.nutrition_count))
    except Exception:
        # If the file is corrupted, ignore it and start fresh.
        return

# Only hydrate from disk if this is a fresh session state.
if not st.session_state.messages and os.path.exists(CHAT_HISTORY_PATH):
    _load_chat_state()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="app-name">🌿 NutriRAG</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-tagline">Nutrition Science Assistant</div>', unsafe_allow_html=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1: st.metric("Queries", st.session_state.total_questions)
    with c2: st.metric("RAG", st.session_state.nutrition_count)

    st.markdown("---")
    st.markdown('<span class="sidebar-label">Settings</span>', unsafe_allow_html=True)
    top_k        = st.slider("Sources per query", 1, 10, 10, label_visibility="collapsed")
    show_sources = st.toggle("Show sources", value=True)
    show_intent  = st.toggle("Show intent", value=True)
    save_answers = st.toggle("Save answers", value=True)

    st.markdown("---")
    if st.button("Clear conversation"):
        st.session_state.messages        = []
        st.session_state.total_questions = 0
        st.session_state.nutrition_count = 0
        try:
            if os.path.exists(CHAT_HISTORY_PATH):
                os.remove(CHAT_HISTORY_PATH)
        except Exception:
            pass
        st.rerun()

# ---------------------------------------------------------------------------
# Load assistant
# ---------------------------------------------------------------------------

try:
    assistant = get_assistant()
    assistant.top_k = top_k
except Exception as e:
    st.error(f"Failed to load: {e}")
    st.info("Run `pdf_extractor.py` then `embedder.py` first.")
    st.stop()

# ---------------------------------------------------------------------------
# Save to file
# ---------------------------------------------------------------------------

def save_to_file(question: str, answer: str, intent: str) -> None:
    path   = os.getenv("README_OUTPUT", settings.README_OUTPUT)
    is_new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if is_new:
            f.write("# NutriRAG — Questions & Answers\n\n" + "=" * 60 + "\n\n")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        f.write(f"🕐 {ts}  ·  `{intent}`\n\n## ❓ {question}\n\n{answer}\n\n{'=' * 60}\n\n")

# ---------------------------------------------------------------------------
# Welcome screen
# ---------------------------------------------------------------------------

if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-wrap">
        <div class="welcome-title">Ask about nutrition</div>
        <div class="welcome-divider"></div>
        <div class="welcome-sub">Grounded answers · Professional textbooks · Three-agent system</div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Render chat history
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="msg-user">{_to_safe_html(str(msg["content"]))}</div>', unsafe_allow_html=True)
    else:
        intent = msg.get("intent", "general")

        if show_intent:
            labels = {
                "nutrition":   '<span class="intent-pill pill-nutrition">📚 nutrition</span>',
                "out_of_scope":'<span class="intent-pill pill-out">✕ out of scope</span>',
                "general":     '<span class="intent-pill pill-general">✦ general</span>',
            }
            st.markdown(
                f'<div class="intent-row">{labels.get(intent, labels["general"])}</div>',
                unsafe_allow_html=True,
            )

        if show_sources and intent == "nutrition" and msg.get("sources"):
            pills = "".join(
                f'<span class="src-pill"><b>p.{s["page"]}</b> {s["type"]} {s["score"]:.2f}</span>'
                for s in msg["sources"]
            )
            st.markdown(f'<div class="source-row">{pills}</div>', unsafe_allow_html=True)

        css = "msg-bot" if intent == "nutrition" else "msg-chat"
        content = str(msg.get("content", ""))
        if intent == "nutrition":
            content = _format_rag_sections(content)
        st.markdown(f'<div class="{css}">{_to_safe_html(content)}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Handle input
# ---------------------------------------------------------------------------

question = None
if "pending" in st.session_state:
    question = st.session_state.pop("pending")

inp = st.chat_input("Type your nutrition question…")
if inp:
    question = inp

if question:
    history_for_memory = st.session_state.messages.copy()
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.total_questions += 1

    # Render the just-submitted question immediately (otherwise it won't show
    # until after the rerun, because chat history was rendered above).
    st.markdown(f'<div class="msg-user">{_to_safe_html(question)}</div>', unsafe_allow_html=True)

    stream_box  = st.empty()
    full_answer = ""

    for token in assistant.chat(question, history=history_for_memory):
        full_answer += token
        intent_now = assistant.last_intent
        css = "msg-bot" if intent_now == "nutrition" else "msg-chat"
        rendered = _format_rag_sections(full_answer) if intent_now == "nutrition" else full_answer
        stream_box.markdown(
            f'<div class="{css}">{_to_safe_html(rendered)}▌</div>',
            unsafe_allow_html=True,
        )

    intent_now = assistant.last_intent
    css = "msg-bot" if intent_now == "nutrition" else "msg-chat"
    rendered = _format_rag_sections(full_answer) if intent_now == "nutrition" else full_answer
    stream_box.markdown(f'<div class="{css}">{_to_safe_html(rendered)}</div>', unsafe_allow_html=True)

    intent  = assistant.last_intent
    sources = getattr(assistant, "last_sources", [])

    if intent == "nutrition":
        st.session_state.nutrition_count += 1

    st.session_state.messages.append({
        "role": "assistant", "content": full_answer,
        "intent": intent, "sources": sources,
    })

    _save_chat_state()

    if save_answers and intent == "nutrition":
        save_to_file(question, full_answer, intent)

    st.rerun()