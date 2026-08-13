# 🤖 Resume Q&A Chatbot (RAG)

A Retrieval-Augmented Generation chatbot that answers questions about a resume/document using LangChain, FAISS, and Groq's Llama 3.3 70B — with a Streamlit chat interface.

## Architecture

PDF → Chunking (LangChain) → Embeddings (HuggingFace, local) → FAISS Vector Store → Retriever (top-k) → Prompt + Context → Groq LLM → Answer + Sources

## Features
- Answers grounded strictly in the source document (no hallucination on out-of-context questions — tested explicitly)
- Shows retrieved source chunks for every answer (traceable grounding)
- Local embeddings (free, no API cost) + free-tier Groq inference
- Simple chat UI built with Streamlit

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

3. Add your Groq API key (free at console.groq.com) to a `.env` file:
GROQ_API_KEY= your_key_here

4. Add your PDF as `resume.pdf` in the project root.

5. Build the vector index:
```bash
   python ingest.py
```

6. Run the app:
```bash
   streamlit run app.py
```

## Testing & Validation

Explicitly tested for hallucination resistance — e.g. asking "What is this person's favorite game/programming language?" (not present in the document) correctly returns "not mentioned in the context" rather than a fabricated answer.

## Limitations & Future Work
- Single-document only (could extend to multi-doc ingestion)
- No re-ranking of retrieved chunks
- Could swap FAISS for Chroma with metadata filtering for larger document sets