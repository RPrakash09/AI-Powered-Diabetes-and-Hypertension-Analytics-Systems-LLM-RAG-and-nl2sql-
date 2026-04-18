import os

import pandas as pd

from rag.chunking import chunk_text
from rag.vector_store import add_documents, create_index, reset_store


def _load_unstructured_texts(path):
    if not os.path.exists(path):
        return [
            "Diabetes is a chronic disease associated with high blood sugar.",
            "Common risk factors for type 2 diabetes include excess body weight, family history, inactivity, age, and high blood pressure.",
            "High blood glucose over time can damage blood vessels, nerves, kidneys, eyes, and the heart.",
            "Healthy food choices, physical activity, medication adherence, and regular monitoring can reduce diabetes complications.",
        ]

    df = pd.read_parquet(path)

    if {"question", "answer"}.issubset(df.columns):
        texts = (
            "Question: "
            + df["question"].astype(str)
            + "\nAnswer: "
            + df["answer"].astype(str)
        ).tolist()
    else:
        texts = df.astype(str).agg("\n".join, axis=1).tolist()

    return texts[:300]


def ingest_data():
    path = "data/unstructured/train-00000-of-00001.parquet"
    texts = _load_unstructured_texts(path)

    chunks = []
    for text in texts:
        chunks.extend(chunk_text(text, size=350))

    reset_store()
    add_documents(chunks)
    return create_index()
