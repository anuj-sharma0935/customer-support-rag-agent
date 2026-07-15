"""
memory.py
---------
Conversation memory for the RAG agent, built on LangGraph's checkpointer
system (the officially recommended replacement for the deprecated
`ConversationBufferMemory` / `RunnableWithMessageHistory` patterns).

A `MemorySaver` checkpointer persists the full graph state (message history)
per `thread_id`, which is how LangGraph scopes conversations. Each Streamlit
session gets its own thread_id, so "it" in "How much does it cost?" resolves
correctly against that session's prior turns.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import List

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)


def new_thread_id() -> str:
    """Generate a fresh, unique conversation thread id."""
    return str(uuid.uuid4())


def build_checkpointer() -> MemorySaver:
    """
    Create an in-memory LangGraph checkpointer.

    MemorySaver keeps state for the lifetime of the Python process, which is
    sufficient for a Streamlit session. Swapping this for `SqliteSaver` or
    `PostgresSaver` (both LangGraph-native) is a one-line change if durable,
    cross-restart persistence is needed later.
    """
    return MemorySaver()


@dataclass
class ConversationStats:
    """Lightweight, UI-facing statistics about the current conversation."""

    turn_count: int = 0
    total_tokens_estimate: int = 0
    total_latency_seconds: float = 0.0
    latencies: List[float] = field(default_factory=list)

    def record_turn(self, latency_seconds: float, tokens_estimate: int) -> None:
        self.turn_count += 1
        self.total_latency_seconds += latency_seconds
        self.total_tokens_estimate += tokens_estimate
        self.latencies.append(latency_seconds)

    @property
    def average_latency_seconds(self) -> float:
        if not self.latencies:
            return 0.0
        return round(sum(self.latencies) / len(self.latencies), 2)


def estimate_tokens(text: str) -> int:
    """
    Rough token estimate (≈4 chars/token) used only for the UI's
    conversation-statistics panel — not for billing accuracy.
    """
    return max(1, len(text) // 4)


def messages_to_transcript(messages: List[BaseMessage]) -> str:
    """
    Render LangGraph/LangChain message history as a plain-text transcript,
    used by the "Export Conversation" feature.
    """
    lines: List[str] = []
    for msg in messages:
        role = getattr(msg, "type", "unknown")
        role_label = {"human": "User", "ai": "Assistant", "system": "System"}.get(
            role, role.capitalize()
        )
        lines.append(f"{role_label}: {msg.content}")
    return "\n\n".join(lines)
