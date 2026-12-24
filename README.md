# Resume Q&A Chatbot (RAG)

A Retrieval-Augmented Generation chatbot that answers questions about my resume using LangChain, FAISS, and Groq's Llama 3.3 70B, with a Streamlit chat interface.

**Live Demo:** [rag-user-chatbot.streamlit.app](https://rag-user-chatbot.streamlit.app/)

I built this to actually understand how RAG works end to end, not just call an API and read output. Instead of letting the LLM answer from its general training, the app retrieves the most relevant chunks of the actual PDF first, then answers using only that context. The trickiest part was getting it to reliably say "I don't know" instead of guessing on questions the document doesn't cover.

## Architecture

`PDF -> Chunking (LangChain) -> Embeddings (HuggingFace, local) -> FAISS Vector Store (in-memory) -> Retriever (top-k = 5) -> Prompt + Context -> Groq LLM (Llama 3.3 70B) -> Answer + Sources`

## Features

- Grounded strictly in the source PDF (explicitly tested for hallucination resistance on out-of-context questions)
- Displays retrieved source chunks for every answer (traceable grounding)
- Local HuggingFace embeddings (`all-MiniLM-L6-v2`, zero API cost) + Groq inference
- Builds the FAISS index directly in memory on startup (cached via `@st.cache_resource` in Streamlit)

## Setup

1. Clone the repo and create a virtual environment:
```bash
python -m venv venv
venv\Scripts\Activate   # Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Add your Groq API key (free at [console.groq.com](https://console.groq.com)) to a `.env` file:
```env
GROQ_API_KEY=your_key_here
```

4. Drop your PDF into the project root (currently pointing to `Aatman_CV (3).pdf` inside `rag_chain.py` — update `pdf_path` there if you use a different filename).

5. Run the app (the FAISS index is built automatically in memory):
```bash
streamlit run app.py
```

## Testing & Validation

Tested specifically for hallucination resistance—for example, asking *"What is this person's favorite food?"* (not present in the resume) returns that the context doesn't mention it instead of guessing.

## Limitations & What I'd Add Next

- Currently handles one document at a time—next step is multi-document upload via the Streamlit sidebar.
- No re-ranking of retrieved chunks yet; adding a cross-encoder re-ranker would sharpen top-k relevance.
- For larger document sets, Chroma or pgvector with metadata filtering would scale better than in-memory FAISS.
 with metadata filtering might work better than FAISS.
