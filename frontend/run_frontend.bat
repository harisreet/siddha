@echo off
echo Starting SiddhaVerse AI React frontend...
npm run dev
if errorlevel 1 (
  echo [ERROR] The frontend could not start.
  pause
)
