import faiss
import numpy as np

from rag.embeddings import embed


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


def search(query, index, k=4):
    q_vec = np.array([embed(query)]).astype("float32")
    distances, indices = index.search(q_vec, k)

    results = []
    for i in indices[0]:
        if 0 <= i < len(docs):
            results.append(docs[i])

    return "\n\n".join(results)
