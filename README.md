# Personal Professional Agent (RAG-powered)

An intelligent conversational agent that allows users to explore my professional and personal background through natural language interaction.  
The agent is built using Retrieval-Augmented Generation (RAG) and deployed as a Gradio app on Google Cloud Run.

This project is designed as a **personal professional interface**: instead of reading a static CV or LinkedIn profile, users can directly ask questions and receive contextual, grounded answers.

---

## 🚀 Features

- Natural language interaction (chat-based)
- Retrieval-Augmented Generation (RAG) using vector search
- Memory-enabled conversations via LangGraph
- Deployed as a scalable Gradio app on GCP Cloud Run
- Bilingual support (English / Spanish)
- Always-on availability

---

## 🧠 Architecture Overview

**Core components:**

- **LLM**: OpenAI (`gpt-4o-mini`)
- **Embeddings**: `text-embedding-3-large`
- **Vector Store**: Chroma (persistent local storage)
- **Agent Framework**: LangGraph + LangChain tools
- **UI**: Gradio ChatInterface
- **API Layer**: FastAPI
- **Deployment**: Google Cloud Run

**Flow:**

1. User submits a question via Gradio UI
2. Agent retrieves relevant documents from Chroma
3. Retrieved context is injected into the LLM
4. The agent generates a grounded response
5. Conversation state is preserved via in-memory checkpointing

---

## 📁 Project Structure

```text
.
├── app.py                # Main application (agent + API + UI)
├── indexing.ipynb        # Document ingestion & vector indexing
├── vector_db/            # Persisted Chroma embeddings
├── requirements.txt
└── README.md
