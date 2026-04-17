from utils.llm import generate_text

def generate_final(query, sql=None, rag=None, pred=None):

    prompt = f"""
    You are a healthcare AI assistant.

    User Query:
    {query}

    SQL Result:
    {sql}

    RAG Knowledge:
    {rag}

    Prediction:
    {pred}

    IMPORTANT RULES:
    - If SQL result exists → prioritize it
    - Do NOT ignore SQL results
    - Do NOT hallucinate
    - Keep response structured and clear

    Format:

    ### 🩺 Summary
    ### 📊 Findings
    ### ⚠️ Risk Analysis
    ### 💡 Recommendations
    """

    return generate_text(prompt)