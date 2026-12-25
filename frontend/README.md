# SiddhaVerse AI – Frontend (React + Vite)

React web interface for translating classical Tamil Siddha verses and managing saved translation history stored in MongoDB.

## Setup

1. Install dependencies:

```bash
npm install
```

2. Start the development server (make sure the FastAPI backend is running on port `8000`):

```bash
npm run dev
```

Or run `run_frontend.bat` on Windows. Open `http://localhost:5173` in your browser.

> In development, Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000`. To point at a different backend URL (e.g., in production), copy `.env.example` to `.env` and set `VITE_API_BASE_URL`.

## Production Build

```bash
npm run build
npm run preview
```
