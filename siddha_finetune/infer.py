"""Interactively generate Tamil and English meanings for Siddha verses."""
import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent
BASE_MODEL = os.getenv("MODEL_NAME", "Timegravity/tamil-lm-2b-instruct")
ADAPTER_DIR = Path(os.getenv("ADAPTER_DIR", str(ROOT / "outputs" / "siddha-tamil-lm-2b")))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))

SYSTEM_PROMPT = (
    "You are an expert assistant for explaining classical Tamil Siddha poems. "
    "Use only the supplied verse and learned linguistic context. Preserve traditional "
    "Siddha terms where needed. Do not invent missing interpretations or present "
    "traditional medicinal claims as verified medical advice. Return both requested meanings."
)


def load_model():
    if not (ADAPTER_DIR / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Trained adapter not found: {ADAPTER_DIR}")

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
        print("CUDA GPU not detected; loading the model on CPU (this may be slow).")
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )

    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    model.eval()
    return tokenizer, model


def generate_meaning(verse: str, tokenizer, model) -> str:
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
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print(f"Loading model adapter: {ADAPTER_DIR}")
    tokenizer, model = load_model()
    print("Paste a verse; finish it with a blank line. Enter 'quit' to exit.\n")

    while True:
        try:
            first_line = input("Verse> ")
        except EOFError:
            break
        if first_line.strip().lower() in {"quit", "exit", "q"}:
            break

        lines = [first_line]
        while True:
            try:
                line = input()
            except EOFError:
                line = ""
            if not line:
                break
            lines.append(line)

        verse = "\n".join(lines).strip()
        if not verse:
            continue

        print("\n" + generate_meaning(verse, tokenizer, model) + "\n")


if __name__ == "__main__":
    main()
