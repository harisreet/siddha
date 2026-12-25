# SiddhaVerse AI – Backend (FastAPI + MongoDB)

REST API serving the fine-tuned Tamil Siddha verse translation model and persisting every translation output in MongoDB.

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

> For GPU inference, install a CUDA-compatible PyTorch build first from https://pytorch.org/get-started/locally/.

2. Copy `.env.example` to `.env` and update `MONGO_URI` (or leave default for local MongoDB):

```bash
copy .env.example .env
```

3. Start the server (from `backend/`):

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Or run `run_backend.bat` on Windows. Interactive API docs are available at `http://127.0.0.1:8000/docs`.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/status` | Model adapter readiness, CUDA status, MongoDB connectivity, total saved count |
| `GET` | `/api/examples` | Sample verses loaded from `TEST_FILE` |
| `POST` | `/api/translate` | Translates a verse and stores the output in MongoDB |
| `GET` | `/api/translations` | Lists saved translations (`?limit=20&skip=0&search=...`) |
| `GET` | `/api/translations/{id}` | Fetches a single saved translation by ID |
| `DELETE` | `/api/translations/{id}` | Deletes a saved translation by ID |

## Defaults

By default, `ADAPTER_DIR` points to `../siddha_finetune/outputs/siddha-tamil-lm-2b` and `TEST_FILE` points to `../siddha_finetune/data/test.jsonl`. Override them in `.env` if stored elsewhere.
