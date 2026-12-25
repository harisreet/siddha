@echo off
echo Starting SiddhaVerse AI FastAPI backend on http://127.0.0.1:8000 ...
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
if errorlevel 1 (
  echo [ERROR] The FastAPI backend could not start.
  pause
)
