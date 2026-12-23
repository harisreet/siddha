# Siddha Tamil Translation – Tamil-LM-2B QLoRA Fine-tuning

Translates classical Tamil Siddha verses into modern Tamil meaning and English meaning
using `Timegravity/tamil-lm-2b-instruct` fine-tuned with QLoRA (4-bit NF4).

---

## 1. Folder layout

```
siddha_finetune/
  train.py
  evaluate.py
  infer.py
  requirements.txt
  run_training.bat       ← Windows one-click trainer
  run_evaluate.bat       ← Windows one-click evaluator
  data/
    train.jsonl          (2418 examples)
    val.jsonl            (302 examples)
    test.jsonl           (301 examples – never seen during training)
  outputs/
    siddha-tamil-lm-2b/  ← adapter + tokenizer saved here after training
      adapter_config.json
      adapter_model.safetensors
      tokenizer files...
      training_config.json
  results/               ← all logs and metrics saved here
    training_summary.json
    train_step_log_<ts>.json
    train_epoch_log_<ts>.json
    eval_results_<ts>.json
    eval_summary.json
    test_predictions.csv
```

---

## 2. Environment

Python 3.10 / 3.11 recommended. Install a CUDA-compatible PyTorch build first:
https://pytorch.org/get-started/locally/

```
pip install -r requirements.txt
```

Check GPU:
```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Train

### Windows (one-click)
```
run_training.bat
```

### Manual
```
python train.py
```

**Defaults:**
| Parameter | Value |
|---|---|
| Model | `Timegravity/tamil-lm-2b-instruct` |
| Quantization | 4-bit NF4 QLoRA |
| LoRA rank | 16, alpha 32, dropout 0.05 |
| Learning rate | 1e-4 |
| Epochs | 3 (early stopping patience=2) |
| Effective batch size | 8 (1 × 8 grad accum) |
| Scheduler | cosine with 5% warmup |
| Max sequence length | 2048 |

**Saved artefacts after training:**
- `outputs/siddha-tamil-lm-2b/` – best adapter checkpoint + tokenizer
- `outputs/siddha-tamil-lm-2b/training_config.json` – full hyper-parameter snapshot
- `results/training_summary.json` – best eval loss, total steps, training time
- `results/train_step_log_<ts>.json` – per-step loss/lr
- `results/train_epoch_log_<ts>.json` – per-epoch metrics

**Override via environment variables (PowerShell):**
```powershell
$env:EPOCHS="5"; $env:LEARNING_RATE="5e-5"; python train.py
```

---

## 4. Evaluate (run once after training)

### Windows (one-click)
```
run_evaluate.bat
```

### Manual
```
python evaluate.py
```

**Saved artefacts after evaluation:**
- `results/test_predictions.csv` – per-example verse / reference / prediction
- `results/eval_results_<ts>.json` – full metrics + all predictions (JSON)
- `results/eval_summary.json` – latest run summary (overwritten each run)

**Metrics reported:**
- Tamil meaning **chrF++** (word_order=2)
- English meaning **chrF++**
- Tamil meaning **char-BLEU**
- English meaning **char-BLEU**

---

## 5. Try the trained model interactively

From the `siddha_finetune` folder, run:

```
python infer.py
```

Paste a verse (multiple lines are supported), then press Enter on a blank line.
The model will generate Tamil and English meanings. Enter `quit` to exit.
The script loads the adapter in `outputs/siddha-tamil-lm-2b` by default; set
`ADAPTER_DIR` to use a different adapter.

---

## 6. Web application

The local web interface translates a pasted Siddha verse into modern Tamil and
English meanings. It uses the same fine-tuned adapter as `infer.py`.

Install the requirements and start the application from this folder:

```
pip install -r requirements.txt
python app.py
```

On Windows, `run_app.bat` starts the same application. Open
`http://127.0.0.1:5000` in a browser. The first translation loads the model and
may take longer than subsequent requests. A CUDA GPU is recommended; CPU
inference is supported but can be slow.

---

## 7. Important notes

- The test split is **never** loaded by `train.py`.
- With ~2400 training examples, monitor validation loss carefully and inspect
  generations for memorisation or hallucinations.
- This is a translation/explanation model, **not** a clinical decision system.
  Historical Siddha medicinal statements must not be presented as verified treatment advice.
- Check dataset provenance and permissions before publishing the fine-tuned model.
