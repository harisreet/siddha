"""Model loading, inference, parsing, and example verse utilities."""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

from . import config

_model: Any = None
_tokenizer: Any = None
_model_lock = threading.Lock()
_model_error: str | None = None


def split_answer(text: str) -> tuple[str, str]:
    text = text.strip()
    tamil_match = re.search(
        r"(?:தமிழ்\s*பொருள்\s*:|Tamil meaning\s*:)(.*?)(?=(?:English meaning\s*:|ஆங்கில\s*பொருள்\s*:)|$)",
        text,
        flags=re.I | re.S,
    )
    english_match = re.search(
        r"(?:English meaning\s*:|ஆங்கில\s*பொருள்\s*:)(.*)$",
        text,
        flags=re.I | re.S,
    )

    tamil = tamil_match.group(1).strip() if tamil_match else ""
    english = english_match.group(1).strip() if english_match else ""

    if "English meaning:" in text:
        left, right = text.split("English meaning:", 1)
        tamil = tamil or left.replace("தமிழ் பொருள்:", "", 1).strip()
        english = english or right.strip()
    elif "ஆங்கிலப் பொருள்:" in text:
        left, right = text.split("ஆங்கிலப் பொருள்:", 1)
        tamil = tamil or left.replace("தமிழ் பொருள்:", "", 1).strip()
        english = english or right.strip()
    elif not tamil and not english:
        tamil = text

    return tamil, english


def is_adapter_ready() -> bool:
    return (config.ADAPTER_DIR / "adapter_config.json").is_file()


def is_model_loaded() -> bool:
    return _model is not None


def get_model_error() -> str | None:
    return _model_error


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def load_model() -> None:
    global _model, _tokenizer, _model_error

    if _model is not None:
        return
    if not is_adapter_ready():
        _model_error = f"Trained adapter not found at {config.ADAPTER_DIR}"
        raise FileNotFoundError(_model_error)

    with _model_lock:
        if _model is not None:
            return
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            tokenizer = AutoTokenizer.from_pretrained(
                str(config.ADAPTER_DIR),
                trust_remote_code=True,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            if torch.cuda.is_available():
                compute_dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                base = AutoModelForCausalLM.from_pretrained(
                    config.MODEL_NAME,
                    quantization_config=quantization_config,
                    torch_dtype=compute_dtype,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                base = AutoModelForCausalLM.from_pretrained(
                    config.MODEL_NAME,
                    torch_dtype=torch.float32,
                    device_map="cpu",
                    trust_remote_code=True,
                )

            loaded_model = PeftModel.from_pretrained(base, str(config.ADAPTER_DIR))
            loaded_model.eval()
            _tokenizer = tokenizer
            _model = loaded_model
            _model_error = None
        except Exception as exc:
            _model_error = str(exc)
            raise


def translate_verse(verse: str) -> dict[str, Any]:
    """Run synchronous inference on the fine-tuned Tamil Siddha model."""
    load_model()

    import torch

    started = time.perf_counter()
    user_text = (
        "பின்வரும் சித்தர் பாடலுக்கு எளிய நவீன தமிழ் பொருளும் "
        "ஆங்கிலப் பொருளும் தருக.\n\n"
        f"சித்தர் பாடல்:\n{verse}"
    )
    messages = [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    inputs = _tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(_model.device)

    with torch.inference_mode():
        generated = _model.generate(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.05,
            eos_token_id=_tokenizer.eos_token_id,
            pad_token_id=_tokenizer.pad_token_id,
        )

    new_tokens = generated[0][inputs["input_ids"].shape[1] :]
    raw = _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    tamil, english = split_answer(raw)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return {
        "tamil": tamil,
        "english": english,
        "raw": raw,
        "latency_ms": latency_ms,
    }


def get_examples(limit: int = 6) -> list[dict[str, str]]:
    if not config.TEST_FILE.is_file():
        return []
    examples: list[dict[str, str]] = []
    with config.TEST_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            examples.append(
                {
                    "id": str(row.get("id", "")),
                    "verse": str(row["verse"]),
                }
            )
            if len(examples) >= limit:
                break
    return examples
