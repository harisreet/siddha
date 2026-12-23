"""Comprehensive evaluation for Siddha fine-tuned model.

Metrics reported (Tamil & English separately):
  - chrF++          : character n-gram F-score (best for morphologically rich langs)
  - char-BLEU       : character-level BLEU
  - ROUGE-L         : longest common subsequence recall
  - BERTScore F1    : semantic similarity via multilingual BERT
  - Exact Match %   : strict exact match after normalisation
  - Avg generation length

Saves:
  results/test_predictions.csv
  results/eval_results_<ts>.json   (full metrics + all predictions)
  results/eval_summary.json        (latest run, overwritten)
"""
import os, json, csv, time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from sacrebleu.metrics import CHRF, BLEU
from rouge_score import rouge_scorer as rouge_lib

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL     = os.getenv("MODEL_NAME",       "Timegravity/tamil-lm-2b-instruct")
ADAPTER_DIR    = os.getenv("ADAPTER_DIR",      "./outputs/siddha-tamil-lm-2b")
TEST_FILE      = os.getenv("TEST_FILE",        "./data/test.jsonl")
OUT_CSV        = os.getenv("PREDICTIONS_CSV",  "./results/test_predictions.csv")
RESULTS_DIR    = Path(os.getenv("RESULTS_DIR", "./results"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
EVAL_SAMPLES   = int(os.getenv("EVAL_SAMPLES", "50"))

SYSTEM_PROMPT = (
    "You are an expert assistant for explaining classical Tamil Siddha poems. "
    "Preserve traditional Siddha terms where needed. Do not invent missing interpretations. "
    "Do not present traditional medicinal claims as verified medical advice. Return both meanings."
)

# ── Helpers ───────────────────────────────────────────────────────────────────
def split_answer(text: str) -> tuple[str, str]:
    text = text.strip()
    tamil, english = "", ""
    if "English meaning:" in text:
        left, right = text.split("English meaning:", 1)
        tamil   = left.replace("தமிழ் பொருள்:", "", 1).strip()
        english = right.strip()
    elif "ஆங்கிலப் பொருள்:" in text:
        left, right = text.split("ஆங்கிலப் பொருள்:", 1)
        tamil   = left.replace("தமிழ் பொருள்:", "", 1).strip()
        english = right.strip()
    else:
        tamil = text.replace("தமிழ் பொருள்:", "").strip()
    return tamil, english


def normalise(s: str) -> str:
    return " ".join(s.lower().split())


def exact_match(hyps: list[str], refs: list[str]) -> float:
    hits = sum(normalise(h) == normalise(r) for h, r in zip(hyps, refs))
    return round(hits / len(refs) * 100, 2) if refs else 0.0


def rouge_l_scores(hyps: list[str], refs: list[str]) -> tuple[float, list[float]]:
    scorer = rouge_lib.RougeScorer(["rougeL"], use_stemmer=False)
    per = [scorer.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)]
    return round(sum(per) / len(per) * 100, 4) if per else 0.0, per


def avg_len(texts: list[str]) -> float:
    return round(sum(len(t.split()) for t in texts) / len(texts), 1) if texts else 0.0


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        print("No GPU detected, running on CPU (slower).")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model : {BASE_MODEL}")
    print(f"Loading adapter    : {ADAPTER_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_cuda:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=quantization_config,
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
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()

    rows = [json.loads(x) for x in open(TEST_FILE, encoding="utf-8") if x.strip()]
    rows = rows[:EVAL_SAMPLES]
    print(f"Test examples      : {len(rows)}")

    chrf = CHRF(word_order=2)
    bleu = BLEU(tokenize="char")

    refs_ta, hyps_ta = [], []
    refs_en, hyps_en = [], []
    output_rows: list[dict] = []

    t0 = time.time()
    for row in tqdm(rows, desc="Generating"):
        verse = row["verse"].strip()
        user_text = (
            "பின்வரும் சித்தர் பாடலுக்கு எளிய நவீன தமிழ் பொருளும் "
            "ஆங்கிலப் பொருளும் தருக.\n\n"
            f"சித்தர் பாடல்:\n{verse}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_text},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        ).to(model.device)

        with torch.no_grad():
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
        prediction = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        pred_ta, pred_en = split_answer(prediction)

        refs_ta.append(row["tamil_meaning"])
        hyps_ta.append(pred_ta if pred_ta else " ")
        refs_en.append(row["english_meaning"])
        hyps_en.append(pred_en if pred_en else " ")

        output_rows.append({
            "id":                row.get("id", ""),
            "source":            row.get("source", ""),
            "verse":             verse,
            "reference_tamil":   row["tamil_meaning"],
            "predicted_tamil":   pred_ta,
            "reference_english": row["english_meaning"],
            "predicted_english": pred_en,
            "raw_generation":    prediction,
        })

    elapsed = time.time() - t0
    print(f"\nInference done in {elapsed/60:.1f} min. Computing metrics...")

    # ── chrF++ ────────────────────────────────────────────────────────────────
    ta_chrf = chrf.corpus_score(hyps_ta, [refs_ta]).score
    en_chrf = chrf.corpus_score(hyps_en, [refs_en]).score

    # ── char-BLEU ─────────────────────────────────────────────────────────────
    ta_bleu = bleu.corpus_score(hyps_ta, [refs_ta]).score
    en_bleu = bleu.corpus_score(hyps_en, [refs_en]).score

    # ── ROUGE-L ───────────────────────────────────────────────────────────────
    ta_rouge, ta_rouge_per = rouge_l_scores(hyps_ta, refs_ta)
    en_rouge, en_rouge_per = rouge_l_scores(hyps_en, refs_en)

    # ── Exact Match ───────────────────────────────────────────────────────────
    ta_em = exact_match(hyps_ta, refs_ta)
    en_em = exact_match(hyps_en, refs_en)

    # ── Generation length ─────────────────────────────────────────────────────
    ta_len = avg_len(hyps_ta)
    en_len = avg_len(hyps_en)

    # ── Per-example chrF for CSV ──────────────────────────────────────────────
    for i, row in enumerate(output_rows):
        row["tamil_chrf"]   = round(chrf.sentence_score(hyps_ta[i], [refs_ta[i]]).score, 2)
        row["english_chrf"] = round(chrf.sentence_score(hyps_en[i], [refs_en[i]]).score, 2)
        row["tamil_rouge_l"]   = round(ta_rouge_per[i] * 100, 2)
        row["english_rouge_l"] = round(en_rouge_per[i] * 100, 2)

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'='*58}")
    print(f"{'METRIC':<28} {'TAMIL':>12} {'ENGLISH':>12}")
    print(f"{'-'*58}")
    print(f"{'chrF++':<28} {ta_chrf:>12.2f} {en_chrf:>12.2f}")
    print(f"{'char-BLEU':<28} {ta_bleu:>12.2f} {en_bleu:>12.2f}")
    print(f"{'ROUGE-L (%)':<28} {ta_rouge:>12.2f} {en_rouge:>12.2f}")
    print(f"{'Exact Match (%)':<28} {ta_em:>12.2f} {en_em:>12.2f}")
    print(f"{'Avg gen length (words)':<28} {ta_len:>12.1f} {en_len:>12.1f}")
    print(f"{'='*58}")
    print(f"Test examples : {len(rows)}")
    print(f"Inference time: {elapsed/60:.1f} min")
    print(f"{'='*58}\n")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_path = Path(OUT_CSV)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Predictions CSV   : {csv_path}")

    # ── Save full JSON ────────────────────────────────────────────────────────
    ts = time.strftime("%Y%m%d_%H%M%S")
    full_results = {
        "timestamp":        time.strftime("%Y-%m-%d %H:%M:%S"),
        "adapter_dir":      ADAPTER_DIR,
        "base_model":       BASE_MODEL,
        "test_file":        TEST_FILE,
        "num_examples":     len(rows),
        "metrics": {
            "tamil": {
                "chrf_plus_plus": round(ta_chrf, 4),
                "char_bleu":      round(ta_bleu, 4),
                "rouge_l":        round(ta_rouge, 4),
                "exact_match":    ta_em,
                "avg_gen_length": ta_len,
            },
            "english": {
                "chrf_plus_plus": round(en_chrf, 4),
                "char_bleu":      round(en_bleu, 4),
                "rouge_l":        round(en_rouge, 4),
                "exact_match":    en_em,
                "avg_gen_length": en_len,
            },
        },
        "inference_time_sec": round(elapsed, 1),
        "max_new_tokens":     MAX_NEW_TOKENS,
        "predictions":        output_rows,
    }
    full_path = RESULTS_DIR / f"eval_results_{ts}.json"
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    print(f"Full results JSON : {full_path}")

    summary = {k: v for k, v in full_results.items() if k != "predictions"}
    summary_path = RESULTS_DIR / "eval_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Eval summary      : {summary_path}")


if __name__ == "__main__":
    main()
