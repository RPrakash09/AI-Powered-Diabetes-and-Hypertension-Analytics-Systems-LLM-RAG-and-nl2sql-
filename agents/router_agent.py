def route_query(query):

    q = query.lower()

    # Structured queries → SQL
    if any(word in q for word in ["list", "show", "count", "find"]):
        return "sql"

    # Prediction
    elif any(word in q for word in ["predict", "risk"]):
        return "prediction"

    # Knowledge queries → RAG
    elif any(word in q for word in ["explain", "what", "why", "how"]):
        return "rag"

    else:
        return "rag"