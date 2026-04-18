import requests

from memory.memory import memory


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "phi3"


def _fallback_response(prompt, error):
    short_prompt = " ".join(prompt.split())[:500]
    return (
        "The local LLM service is not available right now. "
        "Start Ollama and run `ollama run phi3`, then try again.\n\n"
        f"Technical detail: {error}\n\n"
        f"Query context: {short_prompt}"
    )


def generate_text(prompt):
    context = memory.get_context()

    full_prompt = f"""
{context}

User: {prompt}
Assistant:
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": full_prompt,
                "stream": False,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except Exception as exc:
        return _fallback_response(prompt, exc)
