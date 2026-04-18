from utils.llm import generate_text


def generate_final(query, sql=None, rag=None, pred=None):
    prompt = f"""
You are a healthcare analytics assistant creating a combined structured and unstructured report.

User query:
{query}

SQL result:
{sql}

Medical knowledge:
{rag}

Prediction:
{pred}

Instructions:
- Prioritize the SQL result when it contains data.
- Use the medical knowledge only to explain context and possible reasons.
- Do not make a diagnosis for a specific person.
- Keep the response concise and structured.

Use this format:
Summary
Key data findings
Medical context
Recommendations
"""

    return generate_text(prompt)
