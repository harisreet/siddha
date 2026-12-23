@echo off
echo Starting SiddhaVerse AI...
python app.py
if errorlevel 1 (
  echo [ERROR] The web app could not start.
  pause
)
