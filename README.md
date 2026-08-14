#  Resume Q&A Chatbot (RAG)
    
A Retrieval Augmented Generation chatbot that answers questions about a resume/document using LangChain, FAISS, and Groq's Llama 3.3 70B, with a Streamlit chat interface.

I built this to actually understand how RAG works end to end, not just call an API and see output. Instead of letting the LLM answer from its general training, the app retrieves the most relevant chunks of the actual PDF first, then answers using only that context. The trickiest part was getting it to reliably say "I don't know" instead of guessing on questions the document doesn't cover.

## Architecture

PDF -> Chunking (LangChain) -> Embeddings (HuggingFace, local) -> FAISS Vector Store -> Retriever (top k) -> Prompt + Context -> Groq LLM -> Answer + Sources

## Features

- Answers grounded strictly in the source document (no hallucination on out of context questions, tested explicitly)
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
   ```GROQ_API_KEY=your_key_here
   ```
4. Add your PDF as `resume.pdf` in the project root.

5. Build the vector index:
```bash
   python ingest.py
```

6. Run the app:
```bash
   streamlit run app.py
```

## Testing & validation

Tested this specifically for hallucination resistance- for example, asking "What is the person's favorite food?" (something not in the document) correctly returns that the context doesn't mention it, instead of making something up.

## Limitations and what I'd add next

Right now it only handles one document at a time- I'd want to add multi document support next. There's also no re-ranking of retrieved chunks yet, and for larger document sets, Chroma with metadata filtering might work better than FAISS.
