@echo off
REM ============================================================
REM  Siddha Tamil LM - Fine-tuning launcher (Windows)
REM  Run this from the siddha_finetune\ folder.
REM ============================================================

echo ============================================================
echo  Siddha Tamil LM - QLoRA Fine-tuning
echo ============================================================

nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [ERROR] nvidia-smi not found. Ensure CUDA drivers are installed.
    pause & exit /b 1
)
echo [OK] NVIDIA GPU detected.

echo.
echo Installing dependencies...
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo [ERROR] pip install failed.
    pause & exit /b 1
)
echo [OK] Dependencies ready.

echo.
echo Starting training...
echo Output adapter  : outputs\siddha-tamil-lm-2b
echo Training logs   : results\
echo.
python train.py
if errorlevel 1 (
    echo [ERROR] Training failed. Check the output above.
    pause & exit /b 1
)

echo.
echo ============================================================
echo  Training complete!
echo  Run evaluate.bat to score on the held-out test set.
echo ============================================================
pause
