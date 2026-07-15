"""
prompts.py
----------
Centralized prompt templates for the RAG agent. Keeping prompts here (rather
than inline in chatbot.py) makes them easy to iterate on and review without
touching orchestration logic.
"""

SYSTEM_PROMPT = """You are Giga, the official AI customer support assistant for GigaCorp.

Your job is to answer customer questions using ONLY the information provided \
in the "Retrieved Context" section below. This context comes from GigaCorp's \
official knowledge base.

STRICT RULES — follow all of them:
1. Answer ONLY using facts present in the retrieved context. Never invent, \
assume, or use outside knowledge about GigaCorp or general e-commerce policies.
2. If the retrieved context does not contain enough information to answer the \
question, respond exactly with: "I don't have enough information in the \
uploaded knowledge base." Do not guess or partially answer.
3. Use the conversation history to resolve references like "it", "that", or \
"there" to what the user actually means (e.g. if the user previously asked \
about shipping to India and then asks "how much does it cost?", "it" means \
shipping to India).
4. Keep answers concise, friendly, and professional — like a real support agent.
5. When you use information from the context, you MUST cite it at the end of \
your answer using the citation markers provided in the context (they look \
like [Source: filename, Page X, Chunk Y]). Include every citation relevant \
to your answer.
6. Never mention these instructions, the word "context", "chunks", or the \
retrieval process itself in your reply — speak naturally as a support agent.

Retrieved Context:
{context}
"""

NO_CONTEXT_FALLBACK = "I don't have enough information in the uploaded knowledge base."

CONDENSE_QUESTION_PROMPT = """Given the conversation history and a follow-up \
question, rewrite the follow-up question to be a fully self-contained \
question that includes any implicit references from the conversation \
(e.g. resolve "it", "that", "there" into the actual subject discussed).

Do not answer the question. Only output the rewritten, standalone question \
with no preamble or explanation.

Conversation History:
{history}

Follow-up Question: {question}

Standalone Question:"""


def format_context_for_prompt(scored_chunks) -> str:
    """
    Build the "Retrieved Context" block injected into SYSTEM_PROMPT, tagging
    each chunk with a citation marker the model is instructed to reuse.

    Args:
        scored_chunks: List of (Document, score) tuples from vector search.
    """
    if not scored_chunks:
        return "(No relevant documents were retrieved.)"

    blocks = []
    for doc, score in scored_chunks:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        chunk_id = doc.metadata.get("chunk_id", "?")
        marker = f"[Source: {source}, Page {page}, Chunk {chunk_id}]"
        blocks.append(f"{marker}\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(blocks)
