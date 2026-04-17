from rag.ingest import ingest_data
from rag.vector_store import search
from utils.llm import generate_text

index = ingest_data()

def rag_pipeline(query):

    context = search(query, index)

    prompt = f"""
    Use medical knowledge:

    Context:
    {context}

    Question:
    {query}

    Answer clearly.
    """

    return generate_text(prompt)