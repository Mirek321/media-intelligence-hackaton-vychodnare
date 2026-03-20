import os
import requests
import sys
from dotenv import load_dotenv

# Load API key from .env or environment
load_dotenv()
API_KEY = os.getenv("E_INFRA_API_TOKEN", "").strip()
if not API_KEY:
    raise ValueError("Chybí API klíč. Nastavte proměnnou E_INFRA_API_TOKEN.")

# Clean URL - no trailing spaces!
API_BASE_URL = "https://llm.ai.e-infra.cz/v1"
MODEL_NAME = "deepseek-v3.2"

def simple_query(prompt: str, system_prompt: str = "Jsi užitečný asistent.") -> str:
    """Odešle dotaz a vrátí odpověď modelu."""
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
        "max_tokens": 2000,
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
        print(f"Chyba API: {e}", file=sys.stderr)
        return ""

def translate_to_english(text: str, source_lang: str = "Czech") -> str:
    """
    Jednoduchý překlad do angličtiny - stačí poslat text.
    """
    if not text.strip():
        return ""
    
    system_prompt = "You are a professional translator. Output ONLY the English translation, no explanations, no quotes, no extra text."
    user_prompt = f"Translate this {source_lang} text to English:\n\n{text}"
    
    return simple_query(user_prompt, system_prompt=system_prompt)

# ===== CLI usage =====
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Použití: python translate.py \"Váš text zde\" [zdrojový_jazyk]")
        print("Příklad: python translate.py \"Dobrý den, jak se máš?\" Czech")
        sys.exit(1)
    
    input_text = sys.argv[1]
    source_language = sys.argv[2] if len(sys.argv) > 2 else "Czech"
    
    result = translate_to_english(input_text, source_language)
    print(result)