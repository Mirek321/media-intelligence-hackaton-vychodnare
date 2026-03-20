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
            "required": ["url", "title", "text", "author", "published_date", "feed_title"],
            "properties": {
                "url":         {"bsonType": "string"},
                "title":       {"bsonType": "string"},
                "text":        {"bsonType": "string"},
                "source_lang": {"bsonType": "string"},
                "country":     {"bsonType": "string"},

                "feed_title":  {"bsonType": "string"},
                "vector":      {"bsonType": "array"},
                "published_date":{"bsonType": "date"},


                "enrichment": {
                    "bsonType": "object",
                    "properties": {
                        "status":    {"bsonType": "string", "enum": ["done", "pending"]},
                        "topics":     {"bsonType": "array"},
                        "sentiment": {"bsonType": "double", "minimum": 0, "maximum": 1},
                        "summary_en":{"bsonType": "string"},
                    }
                }
            }
        }
    })


def create_indexes():
    pass


def reset_db():
    db.drop_collection("articles")
    print("🗑️  Dropped articles collection")
    create_collection()
    print("✅ Recreated articles collection")
    create_indexes()

if __name__ == "__main__":
    reset_db()