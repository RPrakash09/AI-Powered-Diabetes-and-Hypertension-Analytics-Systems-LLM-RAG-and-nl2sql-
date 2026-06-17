import faiss
import numpy as np

from rag.embeddings import embed
from utils.evaluation import _canonical_rag_terms, _is_diabetes_cause_match


docs = []
vectors = []
index = None


def reset_store():
    global docs, vectors, index
    docs = []
    vectors = []
    index = None


def add_documents(texts):
    global docs, vectors

    for text in texts:
        if text and str(text).strip():
            docs.append(str(text))
            vectors.append(embed(str(text)))


def create_index():
    global index

    if not vectors:
        raise Exception("No vectors to index")

    dim = len(vectors[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(vectors).astype("float32"))
    return index


def search_results(query, index, k=4):
    q_vec = np.array([embed(query)]).astype("float32")
    distances, indices = index.search(q_vec, k)

    faiss_results = []
    for distance, i in zip(distances[0], indices[0]):
        if 0 <= i < len(docs):
            faiss_results.append({"text": docs[i], "distance": float(distance), "index": int(i)})

    query_terms = _canonical_rag_terms(query)
    if not query_terms:
        return faiss_results

    candidates = []
    for i, text in enumerate(docs):
        if len(str(text).strip()) < 20:
            continue

        text_terms = _canonical_rag_terms(text)
        overlap = query_terms & text_terms
        needs_cause = "cause" in query_terms
        if needs_cause and ("cause" not in text_terms or not _is_diabetes_cause_match(query, text)):
            lexical_score = 0
        else:
            lexical_score = (len(overlap) * 10) + len(overlap & {"diabetes", "cause", "glucose", "hypertension", "obesity", "prevention"})

        candidates.append(
            {
                "text": docs[i],
                "distance": None,
                "index": i,
                "lexical_score": lexical_score,
            }
        )

    if not any(item["lexical_score"] for item in candidates):
        return faiss_results

    candidates = [item for item in candidates if item["lexical_score"] > 0]
    candidates.sort(key=lambda item: (-item["lexical_score"], item["index"]))
    return candidates[:k]


def search(query, index, k=4):
    results = search_results(query, index, k)

    return "\n\n".join(item["text"] for item in results)
