# python/db.py
import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "play_reviews_db")
MONGO_COLL = os.getenv("MONGO_COLL", "reviews")

_client = None

def get_client():
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI)
    return _client

def get_collection():
    client = get_client()
    db = client[MONGO_DB]
    coll = db[MONGO_COLL]
    # ensure unique index on reviewId
    try:
        coll.create_index("reviewId", unique=True)
    except Exception:
        pass
    return coll
