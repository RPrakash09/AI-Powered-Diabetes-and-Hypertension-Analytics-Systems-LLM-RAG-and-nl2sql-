from functools import lru_cache

from rag.ingest import ingest_data
from rag.vector_store import search
from utils.llm import generate_text


@lru_cache(maxsize=1)
def _get_index():
    return ingest_data()


def rag_pipeline(query):
    index = _get_index()
    context = search(query, index)

    prompt = f"""
You are a healthcare AI assistant. Use the retrieved medical context to answer the question.

Rules:
- Give a clear, direct answer.
- Mention when the answer is based on the provided knowledge base.
- Do not invent patient-specific diagnosis.
- Add practical prevention or care points when useful.

Retrieved context:
{context}

Question:
{query}
"""

    return generate_text(prompt)
