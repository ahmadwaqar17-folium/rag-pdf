# PDF RAG Assistant

A fully interactive **Retrieval-Augmented Generation (RAG)** Assistant built for chatting with your PDF documents! This project seamlessly combines Google's Gemini embeddings, a Qdrant Vector database, and a fast open-source Groq `qwen3` Chat Model to read your books and intelligently answer your questions.

## 🛠 Tech Stack 
- **LLM Engine:** Groq API (`qwen3-32b`) using `langchain.chat_models`.
- **Embeddings:** Google Generative AI (`gemini-embedding-2`).
- **Vector Database:** Qdrant Cloud.
- **Frameworks:** LangChain & LangGraph (for tool-binding and conversation streaming/memory extraction).
- **Document Extractors:** `PyPDFLoader` & `RecursiveCharacterTextSplitter`.

---

## 📂 Project Architecture

This application strictly separates logic domains into a micro-architecture:

| File | Purpose |
| ---- | ------- |
| `load_data.py` | Imports your specified PDF files using LangChain's Loader to extract raw text structure. |
| `chunking.py` | Splits the raw text into manageable pieces (`chunk_size=1000`) for precise semantic embedding. |
| `embeddings.py` | Generates semantic vectors using `gemini-embedding-2` to upload directly into Qdrant dynamically alongside source-file metadata annotations. |
| `llm_config.py` | Instantiates and globally exports the `llm` (Groq Chat Model) connected to your API keys. |
| `agents.py` | Houses native `@tool` logic such as `search_book_knowledge(...)` that queries Qdrant with `query_points` algorithms. |
| `rag.py` | The main execution engine! Connects the `llm` with the `tools` while initializing a `MemorySaver` layer for multi-turn short-term conversational context. |

---

## 🚀 Setup & Execution

### 1. Setup Virtual Environment & Dependencies
It is highly recommended to use a Python virtual environment to manage dependencies locally.

```bash
# Create the virtual environment
python3 -m venv venv

# Activate it (Linux/macOS)
source venv/bin/activate
# Or on Windows:
# venv\Scripts\activate

# Install all required packages
pip install -r requirements.txt
```

### 2. Configure the Environment Files
Make sure you set up your `.env` file first:

```env
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
QDRANT_API_KEY=your_qdrant_key
QDRANT_CLUSTER_URL=your_qdrant_url
```

### 2. Embed your PDFs
First, populate your Vector Database. Ensure your path in `load_data.py` matches your PDF upload string, then run:
```bash
python embeddings.py
```

### 3. Talk to your document
Once your data is loaded into Qdrant, wake up the Agent Execution stream:
```bash
python rag.py
```

### 🧠 How Memory Works
The system implements Langgraph's `MemorySaver` and passes a customizable `thread_id` directly to the `agent.invoke()` configuration. This tracks interaction sequences dynamically. If you say *"What is Chapter 3?"* and then follow it with *"Can you summarize it?"*, the agent fundamentally understands referential context!
