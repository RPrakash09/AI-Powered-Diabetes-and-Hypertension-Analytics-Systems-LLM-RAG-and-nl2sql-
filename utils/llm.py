import requests
from memory.memory import memory

def generate_text(prompt):

    context = memory.get_context()

    full_prompt = f"""
    {context}

    User: {prompt}
    Assistant:
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3",
            "prompt": full_prompt,
            "stream": False
        }
    )

    return response.json()["response"]