import os
import json
import hashlib
import random
import sqlite3
import sys
import threading
import time
import requests
from email.utils import parsedate_to_datetime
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
MAX_CONCURRENT_REQUESTS = max(1, int(os.getenv("TRANSLATOR_MAX_CONCURRENCY", "1")))
MIN_REQUEST_INTERVAL_SECONDS = max(0.0, float(os.getenv("TRANSLATOR_MIN_INTERVAL_SECONDS", "1.2")))
REQUEST_JITTER_SECONDS = max(0.0, float(os.getenv("TRANSLATOR_JITTER_SECONDS", "0.3")))
TRANSLATION_CACHE_PATH = os.getenv("TRANSLATION_CACHE_PATH", "data/translation_cache.sqlite")
REQUEST_TIMEOUT_SECONDS = max(10.0, float(os.getenv("TRANSLATOR_REQUEST_TIMEOUT_SECONDS", "35")))
MAX_TOKENS = max(256, int(os.getenv("TRANSLATOR_MAX_TOKENS", "6000")))

_REQUEST_SEMAPHORE = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
_RATE_LIMIT_LOCK = threading.Lock()
_NEXT_ALLOWED_TS = 0.0
_GLOBAL_COOLDOWN_UNTIL = 0.0
_CACHE_LOCK = threading.Lock()
_CACHE_CONN: sqlite3.Connection | None = None


def _is_unchanged_translation(source_text: str, translated_text: str, source_language: str) -> bool:
    """Treat unchanged non-English output as a stale or failed translation."""
    if source_language.strip().lower() == "english":
        return False
    return source_text.strip() == translated_text.strip()


def _get_cache_connection() -> sqlite3.Connection:
    """Return a shared SQLite connection and create cache schema if missing."""
    global _CACHE_CONN
    if _CACHE_CONN is not None:
        return _CACHE_CONN

    cache_dir = os.path.dirname(TRANSLATION_CACHE_PATH)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    conn = sqlite3.connect(TRANSLATION_CACHE_PATH, check_same_thread=False, timeout=30)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS translation_cache (
            cache_key TEXT PRIMARY KEY,
            translated_text TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    _CACHE_CONN = conn
    return conn


def _cache_key(text: str, source_language: str) -> str:
    """Build a deterministic cache key for a source text and language."""
    content = f"{source_language}\0{text}".encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _cache_get_many(texts: list[str], source_language: str) -> dict[int, str]:
    """Return cached translations indexed by local position in texts."""
    if not texts:
        return {}

    keys_to_index = {
        _cache_key(text, source_language): idx
        for idx, text in enumerate(texts)
    }

    placeholders = ",".join("?" for _ in keys_to_index)
    query = f"SELECT cache_key, translated_text FROM translation_cache WHERE cache_key IN ({placeholders})"

    with _CACHE_LOCK:
        conn = _get_cache_connection()
        rows = conn.execute(query, list(keys_to_index.keys())).fetchall()

    found: dict[int, str] = {}
    for cache_key_value, translated_text in rows:
        idx = keys_to_index.get(cache_key_value)
        if idx is not None:
            source_text = texts[idx]
            if _is_unchanged_translation(source_text, translated_text, source_language):
                continue
            found[idx] = translated_text
    return found


def _cache_set_many(pairs: list[tuple[str, str]], source_language: str) -> None:
    """Persist successful translations to the local cache."""
    if not pairs:
        return

    rows = [
        (_cache_key(text, source_language), translated, time.time())
        for text, translated in pairs
        if not _is_unchanged_translation(text, translated, source_language)
    ]
    if not rows:
        return

    with _CACHE_LOCK:
        conn = _get_cache_connection()
        conn.executemany(
            "INSERT OR REPLACE INTO translation_cache (cache_key, translated_text, created_at) VALUES (?, ?, ?)",
            rows,
        )
        conn.commit()


def _throttle_before_request() -> None:
    """Throttle outgoing requests to fit free-tier rate limits."""
    global _NEXT_ALLOWED_TS
    global _GLOBAL_COOLDOWN_UNTIL

    with _RATE_LIMIT_LOCK:
        now = time.monotonic()
        wait_seconds = max(0.0, max(_NEXT_ALLOWED_TS, _GLOBAL_COOLDOWN_UNTIL) - now)
        jitter = random.uniform(0.0, REQUEST_JITTER_SECONDS)
        _NEXT_ALLOWED_TS = max(_NEXT_ALLOWED_TS, now) + MIN_REQUEST_INTERVAL_SECONDS + jitter

    if wait_seconds > 0:
        time.sleep(wait_seconds)


def _retry_delay_from_response(response: requests.Response | None, default_backoff: float) -> float:
    """Compute retry delay using Retry-After header when available."""
    if response is None:
        return default_backoff

    retry_after = response.headers.get("Retry-After", "").strip()
    if not retry_after:
        return default_backoff

    if retry_after.isdigit():
        return max(default_backoff, float(retry_after))

    try:
        dt = parsedate_to_datetime(retry_after)
        delay = dt.timestamp() - time.time()
        return max(default_backoff, delay)
    except Exception:
        return default_backoff


def _set_global_cooldown(delay_seconds: float) -> None:
    """Pause all outgoing requests for a shared cooldown interval."""
    global _GLOBAL_COOLDOWN_UNTIL
    with _RATE_LIMIT_LOCK:
        _GLOBAL_COOLDOWN_UNTIL = max(_GLOBAL_COOLDOWN_UNTIL, time.monotonic() + max(0.0, delay_seconds))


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
        "max_tokens": MAX_TOKENS,
    }

    backoff = INITIAL_BACKOFF
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with _REQUEST_SEMAPHORE:
                _throttle_before_request()
                response = requests.post(
                    f"{API_BASE_URL}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=REQUEST_TIMEOUT_SECONDS,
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
                delay = _retry_delay_from_response(e.response, backoff)
                _set_global_cooldown(delay)
                print(f"[translator] Rate limited (429), retrying in {delay:.1f}s...", file=sys.stderr)
                time.sleep(delay)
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
    return translate_batch([text], source_language)[0]


def translate_batch(texts: list[str], source_language: str = "Czech") -> list[str]:
    """Batch translate multiple texts in one API call for efficiency.
    
    Args:
        texts: List of text strings to translate
        source_language: Source language name
        
    Returns:
        List of translated texts (empty strings for empty inputs)
    """
    if not texts:
        return []

    indexed_texts = [(i, text) for i, text in enumerate(texts) if text and text.strip()]

    if not indexed_texts:
        return [""] * len(texts)

    result = [""] * len(texts)
    indexed_payload = [text for _, text in indexed_texts]

    cached = _cache_get_many(indexed_payload, source_language)
    pending_positions: list[int] = []
    pending_texts: list[str] = []

    for local_idx, (original_idx, text) in enumerate(indexed_texts):
        cached_translation = cached.get(local_idx)
        if cached_translation is not None:
            result[original_idx] = cached_translation
            continue
        pending_positions.append(original_idx)
        pending_texts.append(text)

    if not pending_texts:
        return result

    text_block = "\n\n---\n\n".join(pending_texts)

    system_prompt = """You are a professional news translator specializing in media content.

    Task: Translate the following {source_language} news texts to English.

    Guidelines:
    - Preserve the original meaning, tone, and factual accuracy
    - Keep proper nouns (names, companies, locations) unchanged
    - Maintain journalistic style and neutrality
    - Do not add interpretations or summaries – translate only
    - If uncertain about a term, keep the original in parentheses

    IMPORTANT: Return only a strict JSON array of strings.
    The array length must equal the number of input texts and preserve input order.
    Do not return markdown or commentary.""".format(
        source_language=source_language
    )

    batch_response = simple_query(f"Texts to translate:\n\n{text_block}", system_prompt)

    if not batch_response:
        for idx, original_text in zip(pending_positions, pending_texts):
            result[idx] = original_text
        return result

    translations: list[str] = []
    try:
        parsed = json.loads(batch_response)
        if isinstance(parsed, list):
            translations = [str(item).strip() for item in parsed]
    except json.JSONDecodeError:
        translations = [part.strip() for part in batch_response.split("\n\n---\n\n")]

    if len(translations) != len(pending_texts):
        for idx, original_text in zip(pending_positions, pending_texts):
            result[idx] = original_text
        return result

    cache_writes: list[tuple[str, str]] = []
    for idx, original_text, translated in zip(pending_positions, pending_texts, translations):
        if translated and not _is_unchanged_translation(original_text, translated, source_language):
            final_text = translated
        else:
            final_text = original_text
        result[idx] = final_text
        cache_writes.append((original_text, final_text))

    _cache_set_many(cache_writes, source_language)
    return result