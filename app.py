import streamlit as st
from rag_chain import get_rag_chain

st.set_page_config(page_title="Resume Q&A Chatbot", page_icon="🤖")
st.title("🤖 Resume Q&A Chatbot")
st.caption("Ask questions about my resume — powered by RAG (LangChain + FAISS + Groq)")

@st.cache_resource
def load_chain():
    return get_rag_chain()

chain, retriever = load_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

query = st.chat_input("Ask a question about the resume...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = chain.invoke(query)
            st.write(answer)

            with st.expander("📄 Sources"):
                for doc in retriever.invoke(query):
                    st.text(doc.page_content[:200] + "...")

    st.session_state.messages.append({"role": "assistant", "content": answer})