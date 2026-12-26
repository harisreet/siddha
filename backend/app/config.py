"""Configuration settings loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_ROOT.parent

load_dotenv(BACKEND_ROOT / ".env")

DEFAULT_ADAPTER_DIR = REPO_ROOT / "siddha_finetune" / "outputs" / "siddha-tamil-lm-2b"
DEFAULT_TEST_FILE = REPO_ROOT / "siddha_finetune" / "data" / "test.jsonl"

MODEL_NAME: str = os.getenv("MODEL_NAME", "Timegravity/tamil-lm-2b-instruct")
# Hugging Face Space configuration
HF_SPACE_ID: str = os.getenv(
    "HF_SPACE_ID",
    "harisreet/siddha-deploy"
)
HF_TOKEN: str | None = os.getenv("HF_TOKEN")
HF_API_NAME: str = "/generate_meaning"
ADAPTER_DIR: Path = Path(os.getenv("ADAPTER_DIR", str(DEFAULT_ADAPTER_DIR)))
TEST_FILE: Path = Path(os.getenv("TEST_FILE", str(DEFAULT_TEST_FILE)))
MAX_NEW_TOKENS: int = int(os.getenv("MAX_NEW_TOKENS", "256"))

MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME: str = os.getenv("MONGO_DB_NAME", "siddha_db")
MONGO_COLLECTION: str = os.getenv("MONGO_COLLECTION", "translations")
MONGO_TIMEOUT_MS: int = int(os.getenv("MONGO_TIMEOUT_MS", "3000"))

_raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
)
CORS_ORIGINS: list[str] = [
    origin.strip() for origin in _raw_origins.split(",") if origin.strip()
]

SYSTEM_PROMPT: str = (
    "You are an expert assistant for explaining classical Tamil Siddha poems. "
    "Use only the supplied verse and learned linguistic context. Preserve traditional "
    "Siddha terms where needed. Do not invent missing interpretations or present "
    "traditional medicinal claims as verified medical advice. Return both requested meanings."
)
