from functools import lru_cache

from rag.ingest import ingest_data
from rag.vector_store import search, search_results
from utils.llm import generate_text


@lru_cache(maxsize=1)
def _get_index():
    return ingest_data()


def rag_pipeline(query, return_metadata=False, k=4):
    index = _get_index()
    if return_metadata:
        results = search_results(query, index, k=k)
        context = "\n\n".join(item["text"] for item in results)
    else:
        results = []
        context = search(query, index, k=k)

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

    answer = generate_text(prompt)
    if return_metadata:
        return {
            "answer": answer,
            "retrieved_count": len(results),
            "requested_k": k,
            "context": context,
            "retrieved_texts": [item["text"] for item in results],
        }

    return answer
