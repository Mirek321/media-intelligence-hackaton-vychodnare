import os
import sys
import time
import requests
from dotenv import load_dotenv

# Load API key
load_dotenv()
API_KEY = os.getenv("E_INFRA_API_TOKEN", "").strip()
if not API_KEY:
    raise ValueError("Chybí API klíč. Nastavte proměnnou E_INFRA_API_TOKEN.")

API_BASE_URL = "https://llm.ai.e-infra.cz/v1"
MODEL_NAME = "deepseek-v3.2"

MAX_RETRIES = 5
INITIAL_BACKOFF = 5.0   # seconds before first retry
BACKOFF_MULTIPLIER = 2.0


def simple_query(prompt: str, system_prompt: str) -> str:
    """Send a prompt to the LLM and return the response text, with retries."""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 3000,
    }

    backoff = INITIAL_BACKOFF
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(
                f"{API_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()

        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            if attempt == MAX_RETRIES:
                print(f"API Error after {MAX_RETRIES} retries: {e}", file=sys.stderr)
                return ""
            print(f"[translator] Attempt {attempt} timed out, retrying in {backoff:.0f}s...", file=sys.stderr)
            time.sleep(backoff)
            backoff *= BACKOFF_MULTIPLIER

        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status == 429:
                # Rate limited — back off and retry
                if attempt == MAX_RETRIES:
                    print(f"API Error after {MAX_RETRIES} retries (rate limited): {e}", file=sys.stderr)
                    return ""
                print(f"[translator] Rate limited (429), retrying in {backoff:.0f}s...", file=sys.stderr)
                time.sleep(backoff)
                backoff *= BACKOFF_MULTIPLIER
            else:
                print(f"API Error: {e}", file=sys.stderr)
                return ""

        except requests.exceptions.RequestException as e:
            print(f"API Error: {e}", file=sys.stderr)
            return ""

    return ""


def translate_to_english(text: str, source_language: str = "Czech") -> str:
    """Translate news content to English with professional guidelines."""
    if not text or not text.strip():
        return ""

    system_prompt = """You are a professional news translator specializing in media content.

    Task: Translate the following {source_language} news text to English.

    Guidelines:
    - Preserve the original meaning, tone, and factual accuracy
    - Keep proper nouns (names, companies, locations) unchanged
    - Maintain journalistic style and neutrality
    - Do not add interpretations or summaries – translate only
    - If uncertain about a term, keep the original in parentheses""".format(
        source_language=source_language
    )

    return simple_query(f"News text to translate:\n\n{text}", system_prompt)