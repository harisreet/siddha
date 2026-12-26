
"""Hugging Face inference, response parsing, and example verse utilities."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from gradio_client import Client

from . import config

logger = logging.getLogger(__name__)

_client: Client | None = None
_client_lock = threading.Lock()
_client_error: str | None = None


def split_answer(text: str) -> tuple[str, str]:
    """Extract Tamil and English meanings from raw model output."""

    text = text.strip()
    tamil, english = "", ""

    if "English meaning:" in text:
        left, right = text.split("English meaning:", 1)
        tamil = left.replace("தமிழ் பொருள்:", "", 1).strip()
        english = right.strip()

    elif "ஆங்கிலப் பொருள்:" in text:
        left, right = text.split("ஆங்கிலப் பொருள்:", 1)
        tamil = left.replace("தமிழ் பொருள்:", "", 1).strip()
        english = right.strip()

    else:
        tamil = text.replace("தமிழ் பொருள்:", "", 1).strip()

    return tamil, english


def is_adapter_ready() -> bool:
    """Check whether the configured Hugging Face Space is available."""
    return is_model_loaded()


def is_model_loaded() -> bool:
    """Return whether the remote Space client is initialized."""
    return _client is not None


def get_model_error() -> str | None:
    return _client_error


def cuda_available() -> bool:
    """The model GPU is hosted remotely, not on the FastAPI server."""
    return False


def load_model() -> None:
    """Initialize the Gradio client for the private Hugging Face Space."""

    global _client, _client_error

    if _client is not None:
        return

    with _client_lock:
        if _client is not None:
            return

        try:
            if not config.HF_TOKEN:
                raise RuntimeError(
                    "HF_TOKEN is missing. Configure it in the backend environment."
                )

            _client = Client(
                config.HF_SPACE_ID,
                hf_token=config.HF_TOKEN,
            )

            _client_error = None
            logger.info(
                "Connected to Hugging Face Space: %s",
                config.HF_SPACE_ID,
            )

        except Exception as exc:
            _client = None
            _client_error = str(exc)
            logger.exception("Hugging Face connection failed")
            raise RuntimeError(
                f"Could not connect to Hugging Face Space: {exc}"
            ) from exc


def translate_verse(verse: str) -> dict[str, Any]:
    """Send a verse to the remote Siddha model and return its meanings."""

    global _client_error

    started = time.perf_counter()

    try:
        load_model()

        result = _client.predict(
            verse,
            api_name=config.HF_API_NAME,
        )

        if not isinstance(result, (list, tuple)) or len(result) < 3:
            raise RuntimeError(
                f"Unexpected response from Hugging Face Space: {result!r}"
            )

        tamil = str(result[0] or "").strip()
        english = str(result[1] or "").strip()
        raw = str(result[2] or "").strip()

        if not raw:
            raw = (
                f"தமிழ் பொருள்:\n{tamil}\n\n"
                f"English meaning:\n{english}"
            )

        if not tamil and not english:
            raise RuntimeError(
                "The Hugging Face model returned empty meanings."
            )

        _client_error = None

        latency_ms = round(
            (time.perf_counter() - started) * 1000.0,
            2,
        )

        return {
            "tamil": tamil,
            "english": english,
            "raw": raw,
            "latency_ms": latency_ms,
        }

    except Exception as exc:
        _client_error = str(exc)
        logger.exception("Remote translation failed")
        raise RuntimeError(
            f"Hugging Face translation failed: {exc}"
        ) from exc


def get_examples(limit: int = 6) -> list[dict[str, str]]:
    """Read example verses from the local test dataset, if available."""

    if not config.TEST_FILE.is_file():
        return []

    examples: list[dict[str, str]] = []

    with config.TEST_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)

            examples.append({
                "id": str(row.get("id", "")),
                "verse": str(row["verse"]),
            })

            if len(examples) >= limit:
                break

    return examples
