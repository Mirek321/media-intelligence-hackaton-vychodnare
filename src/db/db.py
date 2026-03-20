from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
import os
from dotenv import load_dotenv

load_dotenv()

_client = None

def get_db():
    global _client
    if _client is None:
        _client = MongoClient(
            os.environ["MONGO_URI"],
            serverSelectionTimeoutMS=5000,
            maxPoolSize=50,          # tune for your pipeline concurrency
        )
        try:
            _client.admin.command("ping")
            print("Connected to MongoDB Atlas")
        except ConnectionFailure as e:
            raise RuntimeError(f"Could not connect to MongoDB: {e}")
    return _client[os.environ["MONGO_DB"]]

if __name__ == "__main__":
    get_db()