import faiss
import numpy as np
from rag.embeddings import embed

docs = []
vectors = []
index = None   # 🔥 global index

def add_documents(texts):
    global docs, vectors

    for t in texts:
        docs.append(t)
        vectors.append(embed(t))

def create_index():
    global index

    if len(vectors) == 0:
        raise Exception("❌ No vectors to index")

    dim = len(vectors[0])

    index = faiss.IndexFlatL2(dim)
    index.add(np.array(vectors).astype("float32"))

    print("✅ FAISS index created")

    return index


def search(query, index, k=2):   # 🔥 reduced k for memory

    q_vec = np.array([embed(query)]).astype("float32")

    distances, indices = index.search(q_vec, k)

    results = []
    for i in indices[0]:
        if i < len(docs):
            results.append(docs[i])

    return results