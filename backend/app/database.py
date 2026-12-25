"""Async MongoDB connection manager using Motor."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection, AsyncIOMotorDatabase
from pymongo import DESCENDING
from pymongo.errors import PyMongoError

from . import config

logger = logging.getLogger(__name__)


class DatabaseManager:
    def __init__(self) -> None:
        self.client: AsyncIOMotorClient | None = None
        self.db: AsyncIOMotorDatabase | None = None
        self.collection: AsyncIOMotorCollection | None = None
        self.connected: bool = False
        self.last_error: str | None = None

    async def connect(self) -> None:
        try:
            self.client = AsyncIOMotorClient(
                config.MONGO_URI,
                serverSelectionTimeoutMS=config.MONGO_TIMEOUT_MS,
            )
            await self.client.admin.command("ping")
            self.db = self.client[config.MONGO_DB_NAME]
            self.collection = self.db[config.MONGO_COLLECTION]
            await self.collection.create_index(
                [("created_at", DESCENDING)],
                name="idx_created_at_desc",
            )
            self.connected = True
            self.last_error = None
            logger.info(
                "Connected to MongoDB (%s.%s)",
                config.MONGO_DB_NAME,
                config.MONGO_COLLECTION,
            )
        except Exception as exc:  # pragma: no cover - depends on external MongoDB
            self.connected = False
            self.last_error = str(exc)
            logger.warning("MongoDB connection unavailable at startup: %s", exc)

    async def close(self) -> None:
        if self.client is not None:
            self.client.close()
        self.client = None
        self.db = None
        self.collection = None
        self.connected = False

    async def ensure_connected(self) -> bool:
        if self.client is None:
            await self.connect()
            return self.connected
        try:
            await self.client.admin.command("ping")
            if self.collection is None:
                self.db = self.client[config.MONGO_DB_NAME]
                self.collection = self.db[config.MONGO_COLLECTION]
            self.connected = True
            self.last_error = None
            return True
        except Exception as exc:  # pragma: no cover - depends on external MongoDB
            self.connected = False
            self.last_error = str(exc)
            return False

    async def count_translations(self) -> int | None:
        if not await self.ensure_connected() or self.collection is None:
            return None
        try:
            return await self.collection.count_documents({})
        except PyMongoError as exc:
            self.last_error = str(exc)
            return None

    async def save_translation(
        self,
        *,
        verse: str,
        tamil: str,
        english: str,
        raw: str,
        model_name: str,
        adapter_path: str | None,
        latency_ms: float | None,
    ) -> dict[str, Any]:
        if not await self.ensure_connected() or self.collection is None:
            raise RuntimeError(self.last_error or "MongoDB is not connected.")

        now = datetime.now(timezone.utc)
        document: dict[str, Any] = {
            "verse": verse,
            "tamil": tamil,
            "english": english,
            "raw": raw,
            "model_name": model_name,
            "adapter_path": adapter_path,
            "latency_ms": latency_ms,
            "created_at": now,
        }
        result = await self.collection.insert_one(document)
        document["_id"] = result.inserted_id
        return document


db_manager = DatabaseManager()
