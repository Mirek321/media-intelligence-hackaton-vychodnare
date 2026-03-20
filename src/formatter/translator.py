import os
import requests
import sys
from dotenv import load_dotenv

# Load API key
load_dotenv()
API_KEY = os.getenv("E_INFRA_API_TOKEN", "").strip()
if not API_KEY:
    raise ValueError("Chybí API klíč. Nastavte proměnnou E_INFRA_API_TOKEN.")

API_BASE_URL = "https://llm.ai.e-infra.cz/v1"  # No trailing spaces!
MODEL_NAME = "deepseek-v3.2"

def simple_query(prompt: str, system_prompt: str) -> str:
    """Odešle dotaz k LLM a vrátí čistý text odpovědi."""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1,
        "max_tokens": 3000,
    }

    try:
        response = requests.post(
            f"{API_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        print(f"API Error: {e}", file=sys.stderr)
        return ""

def translate_to_english(text: str, source_language: str = "Czech") -> str:
    """
    Translates news content with professional guidelines.
    Just pass the text – that's it.
    """
    if not text or not text.strip():
        return ""
    
    system_prompt = """You are a professional news translator specializing in media content.

    Task: Translate the following {source_language} news text to English.

    Guidelines:
    - Preserve the original meaning, tone, and factual accuracy
    - Keep proper nouns (names, companies, locations) unchanged
    - Maintain journalistic style and neutrality
    - Do not add interpretations or summaries – translate only
    - If uncertain about a term, keep the original in parentheses"""

    # Inject source language into system prompt
    system_prompt = system_prompt.format(source_language=source_language)
    
    user_prompt = f"News text to translate:\n\n{text}"
    
    return simple_query(user_prompt, system_prompt)