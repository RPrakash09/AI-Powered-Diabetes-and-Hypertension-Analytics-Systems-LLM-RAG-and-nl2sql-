import os
import pandas as pd
from rag.chunking import chunk_text
from rag.vector_store import add_documents, create_index

def ingest_data():

    path = "data/unstructured/train-00000-of-00001.parquet"

    # ✅ Fallback if file not found
    if not os.path.exists(path):
        print("⚠️ Parquet file not found. Using fallback data.")

        texts = [
            "Diabetes is a chronic disease caused by high blood sugar.",
            "Hypertension increases risk of heart disease and stroke.",
            "Obesity is a major risk factor for diabetes.",
            "High glucose levels can damage blood vessels.",
            "Healthy lifestyle reduces diabetes risk."
        ]

    else:
        print("✅ Loading real dataset...")
        df = pd.read_parquet(path)

        # Take first column as text
        texts = df.iloc[:, 0].astype(str).tolist()

        # 🔥 LIMIT DATA (VERY IMPORTANT FOR MEMORY)
        texts = texts[:200]

    # 🔥 Chunking (smaller chunks = less memory)
    chunks = []
    for t in texts:
        chunks.extend(chunk_text(t, size=200))

    print(f"✅ Total chunks: {len(chunks)}")

    # Add to vector store
    add_documents(chunks)

    return create_index()