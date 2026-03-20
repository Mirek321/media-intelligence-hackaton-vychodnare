from datetime import datetime, timezone
from pymongo.errors import DuplicateKeyError
from db import get_db

def ingest_rss_feeds(db, feeds: list) -> dict:
    results = {"inserted": 0, "skipped": 0, "failed": 0, "errors": []}

    for feed_data in feeds:  # loop over each feed
        if not feed_data.get("scrape_success"):
            results["errors"].append(f"Feed failed: {feed_data.get('feed_url')}")
            continue

        for article in feed_data.get("articles", []):
            if not article.get("scrape_success"):
                results["skipped"] += 1
                continue

            published_date = None
            if article.get("published_date"):
                try:
                    published_date = datetime.strptime(
                        article["published_date"], "%Y-%m-%d"
                    ).replace(tzinfo=timezone.utc)
                except ValueError:
                    published_date = None

            doc = {
                "url":            article["url"],
                "title":          article["title"],
                "text":           article["text"],
                "author":         article.get("author"),
                "published_date": published_date,
                "feed_title":     feed_data["feed_title"],
            }

            try:
                db["articles"].insert_one(doc)
                results["inserted"] += 1
            except Exception as e:
                results["failed"] += 1
                results["errors"].append(f"{article.get('url')}: {e}")

    return results

import json
if __name__ == "__main__":
    
    # Otevření souboru pro čtení ('r')
    with open('pl.json', 'r', encoding='utf-8') as file:
        # Načtení obsahu do proměnné (obvykle se převede na slovník nebo seznam)
        data = json.load(file)
        result = ingest_rss_feeds(get_db(), data)
        print(result)