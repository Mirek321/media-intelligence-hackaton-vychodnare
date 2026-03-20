from pymongo.errors import ConnectionFailure
from pymongo import MongoClient
from .scheme.scheme import article_validator
from src.config import get_mongo_settings

_client = None


def get_db():
    """Return a cached MongoDB database handle after connectivity check."""
    global _client
    if _client is None:
        s = get_mongo_settings()
        _client = MongoClient(
            s.uri,
            serverSelectionTimeoutMS=s.server_selection_timeout_ms,
            connectTimeoutMS=s.connect_timeout_ms,
            maxPoolSize=50,
        )
        try:
            _client.admin.command("ping")
            print("Connected to MongoDB Atlas")
        except ConnectionFailure as e:
            raise RuntimeError(f"Could not connect to MongoDB: {e}")
    return _client[get_mongo_settings().db]


def create_article_collection(db):
    """Create or update the article collection validator."""
    s = get_mongo_settings()
    try:
        db.create_collection(s.articles_collection)
    except Exception as e:
        print(e)

    db.command("collMod", s.articles_collection, validator=article_validator)


if __name__ == "__main__":
    create_article_collection(get_db())