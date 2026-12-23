"""QLoRA fine-tuning for Siddha verse -> modern Tamil + English meaning using TRL SFTTrainer."""
import os, json, random, time
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    TrainerCallback, set_seed,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME  = os.getenv("MODEL_NAME",      "Timegravity/tamil-lm-2b-instruct")
DATA_DIR    = Path(os.getenv("DATA_DIR",   "./data"))
OUTPUT_DIR  = os.getenv("OUTPUT_DIR",      "./outputs/siddha-tamil-lm-2b")
RESULTS_DIR = Path(os.getenv("RESULTS_DIR","./results"))
MAX_LENGTH  = int(os.getenv("MAX_LENGTH",  "512"))
USE_4BIT    = os.getenv("USE_4BIT",        "1").lower() in {"1", "true", "yes"}
EPOCHS      = int(os.getenv("EPOCHS",      "3"))
LR          = float(os.getenv("LEARNING_RATE", "1e-4"))
SEED        = int(os.getenv("SEED",        "42"))

SYSTEM_PROMPT = (
    "You are an expert assistant for explaining classical Tamil Siddha poems. "
    "Use only the supplied verse and learned linguistic context. Preserve traditional "
    "Siddha terms where needed. Do not invent missing interpretations or present "
    "traditional medicinal claims as verified medical advice. Return both requested meanings."
)

# ── Helpers ───────────────────────────────────────────────────────────────────
def save_training_config(out_dir: str) -> None:
    cfg = {
        "model_name":    MODEL_NAME,
        "data_dir":      str(DATA_DIR),
        "output_dir":    out_dir,
        "max_length":    MAX_LENGTH,
        "use_4bit":      USE_4BIT,
        "epochs":        EPOCHS,
        "learning_rate": LR,
        "seed":          SEED,
        "lora_r":        8,
        "lora_alpha":    16,
        "lora_dropout":  0.05,
        "batch_size_per_device": 1,
        "gradient_accumulation": 4,
        "warmup_steps":  50,
        "weight_decay":  0.01,
        "lr_scheduler":  "cosine",
        "max_grad_norm": 0.3,
        "timestamp":     time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"Training config saved to {out_dir}/training_config.json")


class TrainingLogCallback(TrainerCallback):
    def __init__(self, results_dir: Path):
        results_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = results_dir
        self.step_log: list = []
        self.epoch_log: list = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.step_log.append({"step": state.global_step, "epoch": state.epoch, **logs})

    def on_epoch_end(self, args, state, control, **kwargs):
        if state.log_history:
            self.epoch_log.append({"epoch": state.epoch, **state.log_history[-1]})

    def save(self):
        ts = time.strftime("%Y%m%d_%H%M%S")
        for name, data in [("train_step_log", self.step_log), ("train_epoch_log", self.epoch_log)]:
            p = self.results_dir / f"{name}_{ts}.json"
            with open(p, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print(f"{name} -> {p}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    set_seed(SEED)
    random.seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected.")
    if not (DATA_DIR / "train.jsonl").exists() or not (DATA_DIR / "val.jsonl").exists():
        raise FileNotFoundError(f"Expected {DATA_DIR}/train.jsonl and val.jsonl")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Loading tokenizer/model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant_config = None
    if USE_4BIT:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if USE_4BIT:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Dataset ───────────────────────────────────────────────────────────────
    raw = load_dataset(
        "json",
        data_files={
            "train":      str(DATA_DIR / "train.jsonl"),
            "validation": str(DATA_DIR / "val.jsonl"),
        },
    )

    def format_example(row):
        verse   = str(row.get("verse",          "")).strip()
        tamil   = str(row.get("tamil_meaning",  "")).strip()
        english = str(row.get("english_meaning","")).strip()
        if not verse or not tamil or not english:
            return {"text": ""}
        user_text = (
            "பின்வரும் சித்தர் பாடலுக்கு எளிய நவீன தமிழ் பொருளும் "
            "ஆங்கிலப் பொருளும் தருக.\n\n"
            f"சித்தர் பாடல்:\n{verse}"
        )
        answer = f"தமிழ் பொருள்:\n{tamil}\n\nEnglish meaning:\n{english}"
        messages = [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_text},
            {"role": "assistant", "content": answer},
        ]
        try:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except Exception:
            text = f"{SYSTEM_PROMPT}\n\n{user_text}\n\n{answer}"
        return {"text": text}

    dataset = raw.map(format_example, remove_columns=raw["train"].column_names)
    dataset = dataset.filter(lambda x: len(x["text"]) > 10)
    print(f"Train: {len(dataset['train'])}  Val: {len(dataset['validation'])}")

    # ── Training ──────────────────────────────────────────────────────────────
    save_training_config(OUTPUT_DIR)

    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=LR,
        weight_decay=0.01,
        warmup_steps=50,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit" if USE_4BIT else "adamw_torch",
        bf16=(compute_dtype == torch.bfloat16),
        fp16=(compute_dtype == torch.float16),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=5,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        remove_unused_columns=True,
        dataloader_num_workers=0,
        max_grad_norm=0.3,
        seed=SEED,
        max_length=MAX_LENGTH,
        dataset_text_field="text",
        packing=False,
    )

    log_cb = TrainingLogCallback(RESULTS_DIR)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        callbacks=[log_cb],
    )

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    log_cb.save()

    summary = {
        "best_checkpoint":   trainer.state.best_model_checkpoint,
        "best_eval_loss":    trainer.state.best_metric,
        "total_steps":       trainer.state.global_step,
        "training_time_sec": round(elapsed, 1),
        "timestamp":         time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest adapter saved to : {OUTPUT_DIR}")
    print(f"Training time         : {elapsed/60:.1f} min")


if __name__ == "__main__":
    main()
