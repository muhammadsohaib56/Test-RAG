from src.vectorstore import search
from src.llm import ask_gemini

def rag_answer(query: str) -> str:
    # Retrieve context
    docs = search(query, k=3)
    context = "\n\n".join(docs)

    # Build prompt
    prompt = f"""
You are a helpful assistant. Use the following context from the research paper to answer the question.

Context:
{context}

Question:
{query}

Answer clearly and concisely:
    """

    return ask_gemini(prompt)
