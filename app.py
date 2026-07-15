"""
app.py
------
Streamlit entry point for the GigaCorp Customer Support RAG Agent.

Responsible for:
- Bootstrapping the knowledge base, embeddings, FAISS index, and chatbot
  graph (cached across reruns via `st.cache_resource`).
- Rendering the premium chat UI (hero, sidebar status panels, chat bubbles).
- Managing per-session conversation state (thread id, message history,
  stats) via `st.session_state`.
- Surfacing friendly error states for every documented failure mode.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.chatbot import ChatbotError, RagChatbot
from rag.loader import KnowledgeBaseError, load_knowledge_base, split_documents
from rag.memory import (
    ConversationStats,
    build_checkpointer,
    estimate_tokens,
    messages_to_transcript,
    new_thread_id,
)
from rag.vector_store import (
    EmbeddingStatus,
    VectorStoreError,
    build_vector_store,
    get_embedding_model,
    load_vector_store,
    save_vector_store,
)
from utils.styles import CUSTOM_CSS
from utils.ui import (
    citation_label,
    render_alert,
    render_assistant_bubble,
    render_divider,
    render_hero,
    render_metric_grid,
    render_status_card,
    render_typing_indicator,
    render_user_bubble,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("app")

DATA_DIR = Path(__file__).parent / "data"
PERSIST_DIR = Path(__file__).parent / "assets" / "faiss_index"

st.set_page_config(
    page_title="GigaCorp Support Agent",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

load_dotenv()


# ---------------------------------------------------------------------- #
# Cached resource bootstrap
# ---------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def bootstrap_pipeline():
    """
    Build (or load) the embedding model, FAISS index, and RagChatbot once
    per process. Returns a dict of resources plus any error encountered, so
    the UI can render a friendly message instead of crashing.
    """
    result: dict = {
        "embedding_status": EmbeddingStatus(),
        "vector_store": None,
        "chatbot": None,
        "chunk_count": 0,
        "source_files": [],
        "error": None,
        "error_stage": None,
    }

    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_api_key:
        result["error"] = (
            "GROQ_API_KEY is not set. Create a `.env` file (see `.env.example`) "
            "and add your Groq API key before starting the app."
        )
        result["error_stage"] = "api_key"
        return result

    try:
        embeddings = get_embedding_model(result["embedding_status"])
    except VectorStoreError as exc:
        result["error"] = str(exc)
        result["error_stage"] = "embeddings"
        return result

    try:
        store = load_vector_store(PERSIST_DIR, embeddings)
        if store is None:
            docs = load_knowledge_base(DATA_DIR)
            chunks = split_documents(docs)
            store = build_vector_store(chunks, embeddings)
            save_vector_store(store, PERSIST_DIR)
            result["chunk_count"] = len(chunks)
        else:
            result["chunk_count"] = store.index.ntotal
        result["source_files"] = sorted(
            {p.name for p in DATA_DIR.iterdir() if p.suffix.lower() in (".pdf", ".txt")}
        )
        result["vector_store"] = store
    except KnowledgeBaseError as exc:
        result["error"] = str(exc)
        result["error_stage"] = "knowledge_base"
        return result
    except VectorStoreError as exc:
        result["error"] = str(exc)
        result["error_stage"] = "vector_store"
        return result

    checkpointer = build_checkpointer()
    try:
        chatbot = RagChatbot(
            vector_store=result["vector_store"],
            groq_api_key=groq_api_key,
            checkpointer=checkpointer,
        )
    except ChatbotError as exc:
        result["error"] = str(exc)
        result["error_stage"] = "groq"
        return result

    result["chatbot"] = chatbot
    return result


# ---------------------------------------------------------------------- #
# Session state
# ---------------------------------------------------------------------- #
def init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = new_thread_id()
    if "display_messages" not in st.session_state:
        st.session_state.display_messages = []  # [{"role", "content", "sources"}]
    if "stats" not in st.session_state:
        st.session_state.stats = ConversationStats()
    if "groq_status" not in st.session_state:
        st.session_state.groq_status = "unknown"


def clear_conversation(chatbot: RagChatbot | None) -> None:
    st.session_state.thread_id = new_thread_id()
    st.session_state.display_messages = []
    st.session_state.stats = ConversationStats()


# ---------------------------------------------------------------------- #
# Sidebar
# ---------------------------------------------------------------------- #
def render_sidebar(pipeline: dict) -> None:
    with st.sidebar:
        st.markdown("### 🛠️ Control Panel")

        if st.button("🗑️  Clear Chat", use_container_width=True):
            clear_conversation(pipeline.get("chatbot"))
            st.rerun()

        if st.session_state.display_messages:
            transcript = messages_to_transcript_from_display(
                st.session_state.display_messages
            )
            st.download_button(
                "⬇️  Export Conversation",
                data=transcript,
                file_name=f"gigacorp_chat_{st.session_state.thread_id[:8]}.txt",
                mime="text/plain",
                use_container_width=True,
            )

        render_divider()
        st.markdown("### 📊 System Status")

        embed_status: EmbeddingStatus = pipeline["embedding_status"]
        kb_ok = pipeline.get("vector_store") is not None
        groq_ok = pipeline.get("chatbot") is not None

        render_status_card(
            "Knowledge Base",
            [
                (
                    "Status",
                    "Ready" if kb_ok else "Unavailable",
                    "ok" if kb_ok else "err",
                ),
                ("Chunks Indexed", str(pipeline.get("chunk_count", 0)), "ok" if kb_ok else "warn"),
                (
                    "Source Files",
                    ", ".join(pipeline.get("source_files", [])) or "—",
                    "ok" if kb_ok else "warn",
                ),
            ],
        )

        render_status_card(
            "Embedding Model",
            [
                (
                    "Status",
                    "Loaded" if embed_status.is_ready else "Failed",
                    "ok" if embed_status.is_ready else "err",
                ),
                ("Model", "all-MiniLM-L6-v2", "ok" if embed_status.is_ready else "warn"),
                (
                    "Load Time",
                    f"{embed_status.load_time_seconds}s"
                    if embed_status.load_time_seconds is not None
                    else "—",
                    "ok" if embed_status.is_ready else "warn",
                ),
            ],
        )

        render_status_card(
            "Groq LLM",
            [
                ("Status", "Connected" if groq_ok else "Not Connected", "ok" if groq_ok else "err"),
                ("Model", "llama-3.3-70b-versatile", "ok" if groq_ok else "warn"),
            ],
        )

        render_divider()
        st.markdown("### 💬 Conversation Statistics")
        stats: ConversationStats = st.session_state.stats
        render_metric_grid(
            [
                (str(stats.turn_count), "Turns"),
                (f"{stats.average_latency_seconds}s", "Avg Latency"),
                (str(stats.total_tokens_estimate), "Est. Tokens"),
            ]
        )

        render_divider()
        with st.expander("🧠 Memory Visualization"):
            chatbot = pipeline.get("chatbot")
            if chatbot is None:
                st.caption("Chatbot not available.")
            else:
                history = chatbot.get_history(st.session_state.thread_id)
                if not history:
                    st.caption("No messages in this thread yet.")
                else:
                    for m in history:
                        role = "🧑 User" if m.type == "human" else "🤖 Giga"
                        st.markdown(f"**{role}:** {m.content}")

        st.caption("Built with LangGraph · FAISS · Groq · Streamlit")


def messages_to_transcript_from_display(display_messages: list[dict]) -> str:
    lines = []
    for m in display_messages:
        label = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{label}: {m['content']}")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------- #
# Main chat area
# ---------------------------------------------------------------------- #
def render_chat(pipeline: dict) -> None:
    chatbot: RagChatbot | None = pipeline.get("chatbot")

    for msg in st.session_state.display_messages:
        if msg["role"] == "user":
            render_user_bubble(msg["content"])
        else:
            citations = [citation_label(s) for s in msg.get("sources", [])]
            render_assistant_bubble(msg["content"], citations)
            if msg.get("sources"):
                with st.expander(f"🔍 View {len(msg['sources'])} retrieved source(s)"):
                    for s in msg["sources"]:
                        st.markdown(
                            f"**{citation_label(s)}** · relevance score `{s['score']}`"
                        )
                        st.caption(s["preview"] + "…")
            if msg.get("latency") is not None:
                st.caption(f"⏱️ Response latency: {msg['latency']}s")

    user_input = st.chat_input("Ask about shipping, returns, hours, or membership…")

    if user_input:
        st.session_state.display_messages.append({"role": "user", "content": user_input})
        render_user_bubble(user_input)

        if chatbot is None:
            render_alert(
                "The assistant is currently unavailable due to a configuration "
                "error. See the System Status panel for details.",
                level="error",
            )
            return

        typing_placeholder = st.empty()
        with typing_placeholder:
            render_typing_indicator()

        try:
            result = chatbot.ask(st.session_state.thread_id, user_input)
        except ChatbotError as exc:
            typing_placeholder.empty()
            render_alert(str(exc), level="error")
            return

        typing_placeholder.empty()

        # Lightweight typing/streaming animation for the final answer.
        stream_placeholder = st.empty()
        partial = ""
        words = result.answer.split(" ")
        for i, word in enumerate(words):
            partial += word + " "
            if i % 3 == 0 or i == len(words) - 1:
                with stream_placeholder.container():
                    render_assistant_bubble(partial.strip())
                time.sleep(0.015)
        stream_placeholder.empty()

        citations = [citation_label(s) for s in result.sources]
        render_assistant_bubble(result.answer, citations)
        if result.sources:
            with st.expander(f"🔍 View {len(result.sources)} retrieved source(s)"):
                for s in result.sources:
                    st.markdown(f"**{citation_label(s)}** · relevance score `{s['score']}`")
                    st.caption(s["preview"] + "…")
        st.caption(f"⏱️ Response latency: {result.latency_seconds}s")

        st.session_state.display_messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources": result.sources,
                "latency": result.latency_seconds,
            }
        )

        tokens = estimate_tokens(user_input) + estimate_tokens(result.answer)
        st.session_state.stats.record_turn(result.latency_seconds, tokens)


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #
def main() -> None:
    init_session_state()
    render_hero()

    with st.spinner("Warming up embeddings and knowledge base…"):
        pipeline = bootstrap_pipeline()

    if pipeline["error"]:
        stage_titles = {
            "api_key": "Missing API Key",
            "embeddings": "Embedding Model Error",
            "knowledge_base": "Knowledge Base Error",
            "vector_store": "Vector Store Error",
            "groq": "Groq Connection Error",
        }
        title = stage_titles.get(pipeline["error_stage"], "Startup Error")
        render_alert(f"**{title}:** {pipeline['error']}", level="error")

    render_sidebar(pipeline)
    render_chat(pipeline)


if __name__ == "__main__":
    main()
