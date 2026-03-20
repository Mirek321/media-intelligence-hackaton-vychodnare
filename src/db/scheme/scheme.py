article_validator={
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["url", "title", "text", "author", "published_date", "feed_title", "language", "country"],
        "properties": {
            "url":          {"bsonType": "string"},
            "title":        {"bsonType": "string"},
            "text":         {"bsonType": "string"},
            "author":       {"bsonType": "string"},
            "published_date":{"bsonType": "string"},
            "feed_title":   {"bsonType": "string"},

            "language":  {"bsonType": "string"},
            "country":      {"bsonType": "string"},
            
            
            "vector":      {"bsonType": "array", "items":{"bsonType": "double"}},
            "enrichment":  {
                "bsonType": "object",
                "properties":   {
                    "status":   {"bsonType": "string", "enum": ["done", "pending"]},
                    "topics":   {"bsonType": "array", "items": {"bsonType": "string"}},
                    "sentiment":{"bsonType": "double", "minimum": -1, "maximum": 1},
                    "summary":  {"bsonType": "string"},
                }
            }
        }
    }
}


