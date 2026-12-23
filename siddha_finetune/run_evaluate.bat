@echo off
REM ============================================================
REM  Siddha Tamil LM - Evaluation launcher (Windows)
REM  Run ONLY after training is complete.
REM ============================================================

echo ============================================================
echo  Siddha Tamil LM - Test Set Evaluation
echo ============================================================

nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [ERROR] nvidia-smi not found.
    pause & exit /b 1
)

if not exist "outputs\siddha-tamil-lm-2b\adapter_config.json" (
    echo [ERROR] Adapter not found at outputs\siddha-tamil-lm-2b\
    echo         Run run_training.bat first.
    pause & exit /b 1
)

echo [OK] Adapter found. Starting evaluation...
echo Results will be saved to: results\
echo.
python evaluate.py
if errorlevel 1 (
    echo [ERROR] Evaluation failed.
    pause & exit /b 1
)

echo.
echo ============================================================
echo  Evaluation complete! Check results\ folder.
echo ============================================================
pause
