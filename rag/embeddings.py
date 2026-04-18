import hashlib
import os
import re

import numpy as np


_model = None
_model_failed = False
_fallback_dim = 384


def _load_model():
    global _model, _model_failed

    if os.getenv("USE_SENTENCE_TRANSFORMERS", "0") != "1":
        _model_failed = True
        return None

    if _model is not None or _model_failed:
        return _model

    try:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _model_failed = True
        _model = None

    return _model


def _hash_embedding(text):
    vector = np.zeros(_fallback_dim, dtype="float32")
    tokens = re.findall(r"[a-zA-Z0-9]+", str(text).lower())

    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        index = int(digest[:8], 16) % _fallback_dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vector[index] += sign

    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm

    return vector


def embed(text):
    model = _load_model()
    if model is not None:
        return model.encode(str(text))

    return _hash_embedding(text)
