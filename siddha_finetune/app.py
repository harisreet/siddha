"""Web interface for the Siddha Tamil translation model."""

import json
import os
import re
import threading
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


ROOT = Path(__file__).resolve().parent
BASE_MODEL = os.getenv("MODEL_NAME", "Timegravity/tamil-lm-2b-instruct")
ADAPTER_DIR = Path(os.getenv("ADAPTER_DIR", str(ROOT / "outputs" / "siddha-tamil-lm-2b")))
TEST_FILE = Path(os.getenv("TEST_FILE", str(ROOT / "data" / "test.jsonl")))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))

SYSTEM_PROMPT = (
    "You are an expert assistant for explaining classical Tamil Siddha poems. "
    "Use only the supplied verse and learned linguistic context. Preserve traditional "
    "Siddha terms where needed. Do not invent missing interpretations or present "
    "traditional medicinal claims as verified medical advice. Return both requested meanings."
)

app = Flask(__name__)
model = None
tokenizer = None
model_lock = threading.Lock()
model_error = None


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


def load_model():
    global model, tokenizer, model_error

    if model is not None:
        return
    if not (ADAPTER_DIR / "adapter_config.json").is_file():
        model_error = f"Trained adapter not found at {ADAPTER_DIR}"
        raise FileNotFoundError(model_error)

    with model_lock:
        if model is not None:
            return
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR), trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            if torch.cuda.is_available():
                compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                base = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL,
                    quantization_config=quantization_config,
                    torch_dtype=compute_dtype,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                base = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL,
                    torch_dtype=torch.float32,
                    device_map="cpu",
                    trust_remote_code=True,
                )

            model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
            model.eval()
            model_error = None
        except Exception as exc:
            model_error = str(exc)
            raise


def get_examples(limit: int = 6) -> list[dict]:
    if not TEST_FILE.is_file():
        return []
    examples = []
    with TEST_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            examples.append({
                "id": row.get("id", ""),
                "verse": row["verse"],
            })
            if len(examples) >= limit:
                break
    return examples


@app.get("/")
def index():
    return render_template("index.html", examples=get_examples())


@app.get("/api/status")
def status():
    adapter_ready = (ADAPTER_DIR / "adapter_config.json").is_file()
    return jsonify({
        "adapter_ready": adapter_ready,
        "model_loaded": model is not None,
        "cuda_available": torch.cuda.is_available(),
        "error": model_error,
    })


@app.post("/api/translate")
def translate():
    payload = request.get_json(silent=True) or {}
    verse = str(payload.get("verse", "")).strip()
    if not verse:
        return jsonify({"error": "Please enter a Siddha verse."}), 400
    if len(verse) > 5000:
        return jsonify({"error": "The verse is too long. Please use 5,000 characters or fewer."}), 400

    try:
        load_model()
        user_text = (
            "பின்வரும் சித்தர் பாடலுக்கு எளிய நவீன தமிழ் பொருளும் "
            "ஆங்கிலப் பொருளும் தருக.\n\n"
            f"சித்தர் பாடல்:\n{verse}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.05,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        new_tokens = generated[0][inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        tamil, english = split_answer(raw)
        return jsonify({
            "tamil": tamil,
            "english": english,
            "raw": raw,
        })
    except Exception as exc:
        app.logger.exception("Translation failed")
        return jsonify({"error": f"Translation failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
