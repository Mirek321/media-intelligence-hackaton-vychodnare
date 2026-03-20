import re
from concurrent.futures import ThreadPoolExecutor

NEWLINES_RE = re.compile(r'[\n\r\t]+')
SPACES_RE = re.compile(r'\s+')


def clean_article_text(text: str) -> str:
    if not text:
        return ""

    text = NEWLINES_RE.sub(' ', text)
    text = SPACES_RE.sub(' ', text)
    return text.strip()


def process_article(article: dict) -> dict:
    text = article.get("text")
    if text:
        article["text"] = clean_article_text(text)
    return article


def format_articles(raw_articles: list[dict]) -> list[dict]:
    for articles in raw_articles:
        with ThreadPoolExecutor() as executor:
            articles["articles"] = list(
                executor.map(process_article, articles["articles"])
            )
    return raw_articles