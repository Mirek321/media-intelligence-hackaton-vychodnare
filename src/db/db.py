from pymongo.errors import ConnectionFailure
import os
from dotenv import load_dotenv
from .scheme.scheme import article_validator
from pymongo import MongoClient, ASCENDING, DESCENDING, TEXT
from dotenv import load_dotenv
import os

load_dotenv()

_client = None

def get_db():
    global _client
    if _client is None:
        _client = MongoClient(
            os.environ["MONGO_URI"],
            serverSelectionTimeoutMS=os.environ["MONGO_SERVER_SELECTION_TIMEOUT_MS"],
            maxPoolSize=50,          # tune for your pipeline concurrency
        )
        try:
            _client.admin.command("ping")
            print("Connected to MongoDB Atlas")
        except ConnectionFailure as e:
            raise RuntimeError(f"Could not connect to MongoDB: {e}")
    return _client[os.environ["MONGO_DB"]]


def create_article_collection(db):
    try:
        db.create_collection("article")
    except Exception as e:
        print(e)
    
    db.command("collMod", "article", validator=article_validator)


if __name__ == "__main__":
    create_article_collection(get_db())
