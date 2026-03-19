from pymongo import MongoClient, ASCENDING, DESCENDING, TEXT
from dotenv import load_dotenv
import os

load_dotenv()

client = MongoClient(os.environ["MONGO_URI"])
db = client[os.environ["MONGO_DB"]]

def create_collection():
    existing = db.list_collection_names()
    if "articles" in existing:
        print("⚠️  articles collection already exists, skipping")
        return

    db.create_collection("articles", validator={
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["url_hash", "url", "title", "ingested_at", "source"],
            "properties": {
                "url":         {"bsonType": "string"},
                "title":       {"bsonType": "string"},
                "body":        {"bsonType": "string"},

                "source_lang": {"bsonType": "string"},
                "country":     {"bsonType": "string"},
                "published_at":{"bsonType": "date"},


                "enrichment": {
                    "bsonType": "object",
                    "properties": {
                        "status":    {"bsonType": "string", "enum": ["done", "pending"]},
                        "topics":     {"bsonType": "array"},
                        "sentiment": {"bsonType": "double", "minimum": 0, "maximum": 1},
                        "summary_en":{"bsonType": "string"},
                    }
                },
                "embedding": {
                    "bsonType": "object",
                    "properties": {
                        "status": {"bsonType": "string", "enum": ["pending", "done"]},
                        "vector": {"bsonType": "array"}
                    }
                }
            }
        }
    })


def create_indexes():
    articles = db["articles"]

    # Dedup — most important index
    articles.create_index("url_hash", unique=True)

    # Primary filters your teammates will query on
    articles.create_index("enrichment.topic")
    articles.create_index("enrichment.status")

    # Time-based sorting
    articles.create_index([("published_at", DESCENDING)])

    # Compound — country + topic together (your two primary filters)
    articles.create_index([
        ("source.country", ASCENDING),
        ("enrichment.topic", ASCENDING),
        ("published_at", DESCENDING)
    ])


    # Full text search on title + body
    articles.create_index([("title", TEXT), ("body", TEXT)])

    print("✅ Indexes created")


def reset_db():
    db.drop_collection("articles")
    print("🗑️  Dropped articles collection")
    create_collection()
    print("✅ Recreated articles collection")
    create_indexes()

if __name__ == "__main__":
    reset_db()