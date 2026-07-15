# 💬 GigaCorp Support Agent — Customer Support RAG with Conversational Memory

A production-style Retrieval-Augmented Generation (RAG) customer support assistant, built with **LangGraph**, **FAISS**, and **Groq (Llama 3.3 70B)**, wrapped in a custom-designed Streamlit UI. The agent answers questions strictly from a local knowledge base, cites its sources, and resolves conversational references ("it", "that") across turns using LangGraph's checkpoint-based memory.

> Built for the Customer Support RAG Agent assignment — GigaCorp is a fictional company; the knowledge base is mock data.

---

## ✨ Highlights

- **Zero hallucination policy** — the agent only answers from retrieved chunks. If nothing relevant is retrieved, it says so explicitly instead of guessing.
- **True conversational memory** — powered by LangGraph's `MemorySaver` checkpointer (the current, non-deprecated pattern), not the deprecated `ConversationBufferMemory` / `RunnableWithMessageHistory` APIs.
- **Source-cited answers** — every answer references `[Source: file, Page X, Chunk Y]`, shown as clickable citation chips plus an expandable "retrieved sources" panel with similarity scores.
- **Premium custom UI** — gradient theme, chat bubbles, typing animation, streaming-style reveal, live system-status sidebar — not the default Streamlit look.
- **Resilient error handling** — every documented failure mode (missing API key, missing/corrupted PDF, empty vector store, embedding errors, Groq errors) surfaces a clear, friendly message instead of a stack trace.

---

## 🏗️ Architecture

```
┌─────────────────┐        ┌───────────────────────┐        ┌──────────────────┐
│   Streamlit UI   │ ─────▶ │   RagChatbot (LangGraph)│ ─────▶ │   Groq API        │
│   (app.py)       │        │   StateGraph            │        │  llama-3.3-70b-   │
│                  │ ◀───── │                         │ ◀───── │  versatile        │
└─────────────────┘        └──────────┬────────────┘        └──────────────────┘
                                        │
                                        ▼
                             ┌────────────────────┐
                             │  FAISS Vector Store │
                             │  (rag/vector_store) │
                             └──────────┬───────────┘
                                        │
                                        ▼
                             ┌────────────────────┐
                             │  Embeddings          │
                             │  all-MiniLM-L6-v2    │
                             └──────────┬───────────┘
                                        │
                                        ▼
                             ┌────────────────────┐
                             │  Knowledge Base      │
                             │  data/*.txt / *.pdf  │
                             └────────────────────┘

           Conversation memory: LangGraph MemorySaver checkpointer,
           scoped per Streamlit session via a unique thread_id.
```

### Request Flow (per message)

```
User message
    │
    ▼
┌─────────────────────┐   Rewrites follow-ups into standalone questions
│ condense_question    │   using recent conversation history
│  node                │   e.g. "how much does it cost?" → "shipping cost to India?"
└──────────┬───────────┘
           ▼
┌─────────────────────┐   FAISS similarity search (top-k=4),
│  retrieve node        │   filters out low-relevance chunks
└──────────┬───────────┘
           ▼
┌─────────────────────┐   Grounded generation with Groq llama-3.3-70b-versatile.
│  generate node        │   Falls back to "I don't have enough information…"
└──────────┬───────────┘   when nothing relevant was retrieved.
           ▼
   Answer + citations + latency → Streamlit UI
```

The whole flow is a compiled `langgraph.graph.StateGraph`:
`START → condense_question → retrieve → generate → END`, checkpointed by `MemorySaver` and keyed by a per-session `thread_id`.

---

## 📁 Folder Structure

```
customer-support-rag/
│
├── app.py                    # Streamlit entry point — UI wiring & session state
├── requirements.txt
├── README.md
├── .env.example
│
├── data/
│   └── gigacorp_faq.txt      # Mock knowledge base (shipping, returns, hours, tiers)
│
├── rag/
│   ├── __init__.py
│   ├── loader.py              # PDF/TXT loading + chunking (RecursiveCharacterTextSplitter)
│   ├── vector_store.py        # Embeddings (MiniLM) + FAISS build/save/load/search
│   ├── chatbot.py             # LangGraph StateGraph: condense → retrieve → generate
│   └── memory.py               # MemorySaver checkpointer, thread ids, conversation stats
│
├── utils/
│   ├── __init__.py
│   ├── prompts.py              # System / condense-question prompt templates
│   ├── ui.py                    # Reusable Streamlit rendering helpers
│   └── styles.py                # Custom CSS (gradient theme, bubbles, cards)
│
└── assets/
    └── faiss_index/             # Persisted FAISS index (created on first run)
```

---

## 🚀 Installation

**Requirements:** Python 3.13 (3.10+ also works), a free [Groq API key](https://console.groq.com/keys).

```bash
git clone <your-repo-url>
cd customer-support-rag

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## 🔑 Environment Variables

Copy the example file and add your key:

```bash
cp .env.example .env
```

```env
# .env
GROQ_API_KEY=your_groq_api_key_here
```

No other variables are required. The app never commits `.env` to git (see `.gitignore`).

## ▶️ Running Locally

```bash
streamlit run app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`). On first run the app will:
1. Load `data/gigacorp_faq.txt`, split it into chunks, embed them with `all-MiniLM-L6-v2`, and build a FAISS index.
2. Persist that index to `assets/faiss_index/` so subsequent restarts are instant.
3. Connect to Groq using `GROQ_API_KEY`.

To use your **own** knowledge base, drop additional `.pdf` or `.txt` files into `data/` and delete `assets/faiss_index/` so it rebuilds.

---

## 🧠 How Conversational Memory Works

Each browser session gets a unique `thread_id` (`rag/memory.py::new_thread_id`). Every call to `graph.invoke(...)` passes `config={"configurable": {"thread_id": ...}}`, and LangGraph's `MemorySaver` checkpointer automatically persists and reloads the full message list for that thread — no manual history bookkeeping required.

Before retrieval, a dedicated **condense_question** node rewrites the latest user message into a standalone question using the last few turns, so:

```
User: Do you ship to India?
Giga: Yes — GigaCorp ships to India in 10-14 business days. [Source: gigacorp_faq.txt, Page 1, Chunk 2]

User: How much does it cost?
        └── condensed internally to: "How much does shipping to India cost?"
Giga: Shipping to India starts at $18.99 for packages under 1kg. [Source: gigacorp_faq.txt, Page 1, Chunk 2]
```

---

## 📚 Source Citations

Every retrieved chunk carries `source`, `page`, and `chunk_id` metadata (set in `rag/loader.py`). The system prompt instructs the model to cite these using `[Source: file, Page X, Chunk Y]` markers, which the UI renders as citation chips under each answer, alongside an expandable panel showing the raw retrieved text and similarity score for transparency.

---

## 🛡️ Error Handling

| Scenario | Behavior |
|---|---|
| Missing `GROQ_API_KEY` | Friendly startup alert; chat input still renders but explains the assistant is unavailable. |
| Missing knowledge base files | `KnowledgeBaseError` with a clear message; app doesn't crash. |
| Corrupted / unreadable PDF | Caught in `loader.py`, surfaced as a startup error. |
| Empty vector store | `VectorStoreError` raised before any search is attempted. |
| Embedding model fails to load | Caught in `vector_store.py`, reported in the sidebar's Embedding Model status card. |
| Groq API errors / timeouts | Caught per-turn in `chatbot.py`; shown as an inline chat alert, conversation state is preserved so the user can retry. |

---

## 🎨 UI/UX

- Gradient hero header with capability badges
- Sidebar: Knowledge Base / Embedding Model / Groq LLM status cards with live health dots
- Conversation statistics (turns, average latency, estimated tokens)
- Memory visualization panel (raw thread history)
- Custom chat bubbles (user vs. assistant), typing indicator, word-by-word streaming reveal
- Retrieved-source preview with similarity scores
- Clear Chat and Export Conversation (plain-text transcript download)
- Dark, glassmorphism-inspired theme designed to avoid the default Streamlit look

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push this repo to GitHub (`.env` is gitignored — never commit real keys).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select the repo/branch → main file `app.py`.
3. In **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
4. Deploy. First boot will download the embedding model and build the FAISS index (~30-60s), then the app is live.

*(Hugging Face Spaces / Render work the same way — set `GROQ_API_KEY` as a secret/environment variable and use `streamlit run app.py` as the start command.)*

---

## 🧪 Code Quality

- Type hints throughout (`rag/`, `utils/`)
- Docstrings on every public function/class
- Domain-specific exceptions (`KnowledgeBaseError`, `VectorStoreError`, `ChatbotError`) instead of bare `Exception`
- Structured `logging` (not `print`) for all pipeline stages
- Clear module boundaries: loading vs. embedding/indexing vs. orchestration vs. presentation
- `st.cache_resource` used correctly to avoid re-loading the embedding model / rebuilding the index on every rerun

---

## 🔮 Future Improvements

- Swap `MemorySaver` for LangGraph's `SqliteSaver`/`PostgresSaver` for durable, cross-restart memory (one-line change — the graph API is identical).
- Add hybrid search (BM25 + dense) for better recall on exact policy numbers.
- Multi-document knowledge bases with per-source filtering in the UI.
- True token-level streaming from Groq via `.stream()` piped into the graph, rather than the current word-reveal animation.
- Automated evaluation harness (retrieval precision@k, answer faithfulness) using a held-out QA set.

---

## 🖼️ Screenshots

*(Add screenshots of the running app here, e.g. `assets/screenshot-hero.png`, `assets/screenshot-chat.png`, `assets/screenshot-sidebar.png`.)*

## 🎬 Demo GIF

*(Add a short screen recording GIF here, e.g. `assets/demo.gif`, showing a multi-turn conversation with memory resolution and citations.)*

---

## 🧾 License

Built for assignment/demo purposes. GigaCorp is a fictional company; all knowledge-base content is mock data.
