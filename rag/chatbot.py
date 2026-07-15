"""
chatbot.py
----------
Core conversational RAG orchestration built as a LangGraph `StateGraph`.

Graph flow:

    START -> condense_question -> retrieve -> generate -> END

- condense_question: rewrites follow-up questions into standalone questions
  using conversation history (so "how much does it cost?" becomes "how much
  does shipping to India cost?").
- retrieve: runs FAISS similarity search against the standalone question.
- generate: calls the Groq-hosted llama-3.3-70b-versatile model, grounded
  strictly in retrieved context, and appends the turn to message history.

Conversation memory is handled entirely by LangGraph's checkpointer
(`MemorySaver`), keyed by `thread_id` — this is the officially recommended,
non-deprecated approach (replacing `ConversationBufferMemory` /
`RunnableWithMessageHistory`).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Annotated, List, Optional, Sequence, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from rag.vector_store import VectorStoreError, similarity_search_with_scores
from utils.prompts import (
    CONDENSE_QUESTION_PROMPT,
    NO_CONTEXT_FALLBACK,
    SYSTEM_PROMPT,
    format_context_for_prompt,
)

logger = logging.getLogger(__name__)

GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
RETRIEVAL_K = 4
RELEVANCE_FLOOR = 0.15  # below this display score, we treat a chunk as noise


class ChatbotError(Exception):
    """Raised for unrecoverable errors during a chat turn (e.g. Groq failure)."""


class AgentState(TypedDict):
    """State threaded through the LangGraph graph for a single turn."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    standalone_question: str
    retrieved: List[tuple]  # List[Tuple[Document, float]]
    answer: str


@dataclass
class TurnResult:
    """Everything the UI needs to render one assistant turn."""

    answer: str
    sources: List[dict]
    latency_seconds: float
    standalone_question: str


class RagChatbot:
    """
    Wraps a compiled LangGraph graph + FAISS store into a simple
    `.ask(thread_id, question)` interface for the Streamlit UI.
    """

    def __init__(self, vector_store, groq_api_key: str, checkpointer: MemorySaver):
        if not groq_api_key:
            raise ChatbotError(
                "Missing Groq API key. Set GROQ_API_KEY in your .env file."
            )

        self.vector_store = vector_store
        self.checkpointer = checkpointer

        try:
            self.llm = ChatGroq(
                model=GROQ_MODEL_NAME,
                api_key=groq_api_key,
                temperature=0.2,
                timeout=30,
                max_retries=2,
            )
        except Exception as exc:  # noqa: BLE001
            raise ChatbotError(f"Failed to initialize Groq client: {exc}") from exc

        self.graph = self._build_graph()

    # ------------------------------------------------------------------ #
    # Graph construction
    # ------------------------------------------------------------------ #
    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("condense_question", self._condense_question_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("generate", self._generate_node)

        builder.add_edge(START, "condense_question")
        builder.add_edge("condense_question", "retrieve")
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", END)

        return builder.compile(checkpointer=self.checkpointer)

    def _condense_question_node(self, state: AgentState) -> dict:
        history = state["messages"][:-1]  # everything except the new question
        latest_question = state["messages"][-1].content

        if not history:
            return {"standalone_question": latest_question}

        history_text = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
            for m in history[-6:]  # last few turns is enough context
        )

        try:
            prompt = CONDENSE_QUESTION_PROMPT.format(
                history=history_text, question=latest_question
            )
            response = self.llm.invoke(prompt)
            standalone = response.content.strip() or latest_question
        except Exception as exc:  # noqa: BLE001
            logger.warning("Question condensing failed, using raw question: %s", exc)
            standalone = latest_question

        return {"standalone_question": standalone}

    def _retrieve_node(self, state: AgentState) -> dict:
        query = state.get("standalone_question") or state["messages"][-1].content
        try:
            scored = similarity_search_with_scores(
                self.vector_store, query, k=RETRIEVAL_K
            )
        except VectorStoreError as exc:
            logger.error("Retrieval failed: %s", exc)
            scored = []

        relevant = [(doc, score) for doc, score in scored if score >= RELEVANCE_FLOOR]
        return {"retrieved": relevant}

    def _generate_node(self, state: AgentState) -> dict:
        retrieved = state.get("retrieved", [])
        context_text = format_context_for_prompt(retrieved)

        if not retrieved:
            return {"answer": NO_CONTEXT_FALLBACK, "messages": [AIMessage(content=NO_CONTEXT_FALLBACK)]}

        system = SYSTEM_PROMPT.format(context=context_text)
        conversation = [{"role": "system", "content": system}]
        for m in state["messages"]:
            role = "user" if isinstance(m, HumanMessage) else "assistant"
            conversation.append({"role": role, "content": m.content})

        try:
            response = self.llm.invoke(conversation)
            answer = response.content.strip()
        except Exception as exc:  # noqa: BLE001
            raise ChatbotError(
                f"The AI model failed to respond. This is usually a transient "
                f"Groq API issue — please try again. Details: {exc}"
            ) from exc

        if not answer:
            answer = NO_CONTEXT_FALLBACK

        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def ask(self, thread_id: str, question: str) -> TurnResult:
        """
        Run one full conversational turn and return the answer plus the
        source chunks used, for citation display in the UI.

        Raises:
            ChatbotError: if the LLM call fails irrecoverably.
        """
        if not question or not question.strip():
            raise ChatbotError("Question cannot be empty.")

        start = time.perf_counter()
        config = {"configurable": {"thread_id": thread_id}}

        try:
            result = self.graph.invoke(
                {"messages": [HumanMessage(content=question)]}, config=config
            )
        except ChatbotError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ChatbotError(f"Unexpected error while processing your question: {exc}") from exc

        latency = round(time.perf_counter() - start, 2)

        sources = []
        for doc, score in result.get("retrieved", []):
            sources.append(
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", "?"),
                    "chunk_id": doc.metadata.get("chunk_id", "?"),
                    "score": score,
                    "preview": doc.page_content.strip()[:280],
                }
            )

        return TurnResult(
            answer=result["answer"],
            sources=sources,
            latency_seconds=latency,
            standalone_question=result.get("standalone_question", question),
        )

    def get_history(self, thread_id: str) -> List[BaseMessage]:
        """Fetch the full message history for a thread from the checkpointer."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot or not snapshot.values:
            return []
        return list(snapshot.values.get("messages", []))
