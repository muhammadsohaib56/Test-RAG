import streamlit as st
from src.rag_pipeline import rag_answer

st.set_page_config(page_title="RAG QA - Attention Is All You Need", layout="wide")

st.title("📘 RAG Question Answering on 'Attention Is All You Need'")
st.markdown("Ask questions about the **Transformer paper (NIPS 2017)** and get AI-powered answers!")

query = st.text_input("🔍 Enter your question:")
if st.button("Get Answer"):
    if query.strip():
        with st.spinner("Thinking..."):
            answer = rag_answer(query)
        st.success("Answer:")
        st.write(answer)
    else:
        st.warning("Please enter a valid question.")
