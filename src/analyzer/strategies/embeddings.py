import numpy as np
from itertools import islice
from pymongo import UpdateOne
from sentence_transformers import SentenceTransformer

from src.config import get_embedding_settings, get_mongo_settings
from src.db.db import get_db

_embedding_settings = get_embedding_settings()
_mongo_settings = get_mongo_settings()


def _build_text(doc: dict) -> str:
    title = doc.get("title", "")
    text = doc.get("text", "")
    feed_title = doc.get("feed_title", "")

    parts = []
    if feed_title:
        parts.append(f"Source: {feed_title}")
    if title:
        parts.append(title)
    if text and text != title:
        parts.append(text)

    return ". ".join(parts)


def _generate_embeddings(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (embeddings / norms).astype(np.float32)


def _batched(iterable, n: int):
    it = iter(iterable)
    while chunk := list(islice(it, n)):
        yield chunk


def _process_batch(batch: list[dict], model: SentenceTransformer, collection) -> int:
    texts = [_build_text(doc) for doc in batch]
    embeddings = _generate_embeddings(texts, model)

    operations = [
        UpdateOne(
            {"_id": doc["_id"]},
            {"$set": {"vector": embedding.tolist()}}
        )
        for doc, embedding in zip(batch, embeddings)
    ]

    return collection.bulk_write(operations).modified_count


def build_article_embeddings(model: SentenceTransformer | None = None) -> None:
    """Embed all articles missing a vector field and persist to MongoDB."""
    if model is None:
        print(f"Loading model: {_embedding_settings.model_name}")
        model = SentenceTransformer(_embedding_settings.model_name)

    collection = get_db()[_mongo_settings.articles_collection]

    total = collection.count_documents({"vector": {"$exists": False}})
    if total == 0:
        print("No articles to embed.")
        return

    print(f"{total:,} articles to embed...")

    cursor = collection.find(
        {"vector": {"$exists": False}},
        {"_id": 1, "title": 1, "text": 1, "feed_title": 1}
    )

    total_updated = 0
    for batch in _batched(cursor, _embedding_settings.batch_size):
        total_updated += _process_batch(batch, model, collection)
        print(f"  [{total_updated:,}/{total:,}] embedded & saved")

    print(f"Done. {total_updated:,} articles updated.")