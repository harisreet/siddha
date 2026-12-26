"""Translation and MongoDB history API routes."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from fastapi import APIRouter, HTTPException, Query
from starlette.concurrency import run_in_threadpool

from .. import config, model_service
from ..database import db_manager
from ..schemas import (
    DeleteTranslationResponse,
    ExampleVerse,
    StatusResponse,
    TranslateRequest,
    TranslationListResponse,
    TranslationRecord,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["translations"])


def _serialize_doc(doc: dict[str, Any], *, saved_to_db: bool = True, db_error: str | None = None) -> TranslationRecord:
    created_at = doc.get("created_at")
    if isinstance(created_at, datetime) and created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return TranslationRecord(
        id=str(doc["_id"]) if doc.get("_id") is not None else None,
        verse=doc["verse"],
        tamil=doc["tamil"],
        english=doc["english"],
        raw=doc["raw"],
        model_name=doc.get("model_name", config.MODEL_NAME),
        adapter_path=doc.get("adapter_path"),
        latency_ms=doc.get("latency_ms"),
        created_at=created_at or datetime.now(timezone.utc),
        saved_to_db=saved_to_db,
        db_error=db_error,
    )


@router.get("/status", response_model=StatusResponse)
async def get_status() -> StatusResponse:
    db_connected = await db_manager.ensure_connected()
    total = await db_manager.count_translations() if db_connected else None

    return StatusResponse(
        adapter_ready=bool(config.HF_SPACE_ID and config.HF_TOKEN),
        model_loaded=model_service.is_model_loaded(),
        cuda_available=False,
        model_name=config.MODEL_NAME,
        adapter_dir=config.HF_SPACE_ID,
        error=model_service.get_model_error(),
        db_connected=db_connected,
        db_name=config.MONGO_DB_NAME,
        db_collection=config.MONGO_COLLECTION,
        db_error=None if db_connected else db_manager.last_error,
        total_translations=total,
    )


@router.get("/examples", response_model=list[ExampleVerse])
async def get_examples(limit: int = Query(default=6, ge=1, le=20)) -> list[ExampleVerse]:
    return [ExampleVerse(**item) for item in model_service.get_examples(limit=limit)]


@router.post("/translate", response_model=TranslationRecord)
async def translate(payload: TranslateRequest) -> TranslationRecord:
    try:
        output = await run_in_threadpool(model_service.translate_verse, payload.verse)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Translation failed")
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}") from exc

    saved_to_db = False
    db_error: str | None = None
    doc: dict[str, Any] = {
        "_id": None,
        "verse": payload.verse,
        "tamil": output["tamil"],
        "english": output["english"],
        "raw": output["raw"],
        "model_name": config.MODEL_NAME,
        "adapter_path": config.HF_SPACE_ID,
        "latency_ms": output["latency_ms"],
        "created_at": datetime.now(timezone.utc),
    }

    try:
        doc = await db_manager.save_translation(
            verse=payload.verse,
            tamil=output["tamil"],
            english=output["english"],
            raw=output["raw"],
            model_name=config.MODEL_NAME,
            adapter_path=config.HF_SPACE_ID,
            latency_ms=output["latency_ms"],
        )
        saved_to_db = True
    except Exception as exc:
        logger.exception("Translation failed")
        raise HTTPException(
            status_code=502,
            detail=f"Hugging Face inference failed: {exc}",
        ) from exc

    return _serialize_doc(doc, saved_to_db=saved_to_db, db_error=db_error)


@router.get("/translations", response_model=TranslationListResponse)
async def list_translations(
    limit: int = Query(default=20, ge=1, le=100),
    skip: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, max_length=200),
) -> TranslationListResponse:
    if not await db_manager.ensure_connected() or db_manager.collection is None:
        raise HTTPException(
            status_code=503,
            detail=f"MongoDB is unavailable: {db_manager.last_error or 'connection failed'}",
        )

    query: dict[str, Any] = {}
    if search and search.strip():
        pattern = re.escape(search.strip())
        regex = {"$regex": pattern, "$options": "i"}
        query = {"$or": [{"verse": regex}, {"tamil": regex}, {"english": regex}]}

    total = await db_manager.collection.count_documents(query)
    cursor = (
        db_manager.collection.find(query)
        .sort("created_at", -1)
        .skip(skip)
        .limit(limit)
    )
    docs = await cursor.to_list(length=limit)
    return TranslationListResponse(
        items=[_serialize_doc(doc) for doc in docs],
        total=total,
        limit=limit,
        skip=skip,
    )


@router.get("/translations/{translation_id}", response_model=TranslationRecord)
async def get_translation(translation_id: str) -> TranslationRecord:
    if not await db_manager.ensure_connected() or db_manager.collection is None:
        raise HTTPException(
            status_code=503,
            detail=f"MongoDB is unavailable: {db_manager.last_error or 'connection failed'}",
        )
    if not ObjectId.is_valid(translation_id):
        raise HTTPException(status_code=400, detail="Invalid translation ID.")

    doc = await db_manager.collection.find_one({"_id": ObjectId(translation_id)})
    if doc is None:
        raise HTTPException(status_code=404, detail="Translation not found.")
    return _serialize_doc(doc)


@router.delete("/translations/{translation_id}", response_model=DeleteTranslationResponse)
async def delete_translation(translation_id: str) -> DeleteTranslationResponse:
    if not await db_manager.ensure_connected() or db_manager.collection is None:
        raise HTTPException(
            status_code=503,
            detail=f"MongoDB is unavailable: {db_manager.last_error or 'connection failed'}",
        )
    if not ObjectId.is_valid(translation_id):
        raise HTTPException(status_code=400, detail="Invalid translation ID.")

    result = await db_manager.collection.delete_one({"_id": ObjectId(translation_id)})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Translation not found.")
    return DeleteTranslationResponse(deleted=True, id=translation_id)
