import os
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(env_path)

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME")

if not MONGO_URI or not MONGO_DB_NAME:
    raise ValueError("MongoDB configuration missing!")

client = MongoClient(MONGO_URI)

try:
    client.admin.command("ping")
    print("MongoDB connected successfully!")

    db = client[MONGO_DB_NAME]
    print("Database:", db.name)

except Exception as e:
    print("Connection failed:", e)

finally:
    client.close()