# SiddhaVerse AI

Full-stack web application for translating classical Tamil Siddha verses into modern Tamil and English meanings, with translation outputs archived in MongoDB.

## Folder Structure
https://siddha-self.vercel.app/
```text
siddha/
├── frontend/          # React + Vite web interface (port 5173)
├── backend/           # FastAPI REST API + model inference + MongoDB persistence (port 8000)
├── database/          # MongoDB Docker Compose setup, schema validator, and indexes
└── siddha_finetune/   # Fine-tuning, evaluation, and CLI inference scripts
```

## Quick Start

1. **Database (MongoDB)** — see [database/README.md](database/README.md):
   ```bash
   cd database
   docker compose up -d
   ```

2. **Backend (FastAPI)** — see [backend/README.md](backend/README.md):
   ```bash
   cd backend
   pip install -r requirements.txt
   copy .env.example .env
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```

3. **Frontend (React + Vite)** — see [frontend/README.md](frontend/README.md):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

Open `http://localhost:5173` in your browser.
