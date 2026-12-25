"""Pydantic schemas for SiddhaVerse AI API."""

from datetime import datetime
from pydantic import BaseModel, Field, field_validator


class TranslateRequest(BaseModel):
    verse: str = Field(..., min_length=1, max_length=5000, description="Classical Tamil Siddha verse")

    @field_validator("verse")
    @classmethod
    def strip_and_validate(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Please enter a Siddha verse.")
        return cleaned


class TranslationRecord(BaseModel):
    id: str | None = None
    verse: str
    tamil: str
    english: str
    raw: str
    model_name: str
    adapter_path: str | None = None
    latency_ms: float | None = None
    created_at: datetime
    saved_to_db: bool = True
    db_error: str | None = None


class TranslationListResponse(BaseModel):
    items: list[TranslationRecord]
    total: int
    limit: int
    skip: int


class DeleteTranslationResponse(BaseModel):
    deleted: bool
    id: str


class ExampleVerse(BaseModel):
    id: str
    verse: str


class StatusResponse(BaseModel):
    adapter_ready: bool
    model_loaded: bool
    cuda_available: bool
    model_name: str
    adapter_dir: str
    error: str | None = None
    db_connected: bool
    db_name: str
    db_collection: str
    db_error: str | None = None
    total_translations: int | None = None
