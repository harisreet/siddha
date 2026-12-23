@echo off
set PATH=C:\Users\AR-VR-02\AppData\Local\Programs\Python\Python313;C:\Users\AR-VR-02\AppData\Local\Programs\Python\Python313\Scripts;%PATH%

echo [1/4] Installing PyTorch with CUDA 12.8...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 >> setup_log.txt 2>&1
echo PyTorch install done. >> setup_log.txt

echo [2/4] Installing requirements...
pip install transformers>=4.40.0 peft>=0.10.0 trl>=0.8.0 datasets>=2.18.0 accelerate>=0.29.0 bitsandbytes>=0.43.0 safetensors>=0.4.0 sentencepiece>=0.2.0 sacrebleu>=2.4.0 pandas>=2.0.0 tqdm>=4.66.0 numpy>>setup_log.txt 2>&1
echo Requirements install done. >> setup_log.txt

echo [3/4] Verifying GPU...
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')" >> setup_log.txt 2>&1

echo [4/4] Starting training...
python train.py >> train_log.txt 2>&1
echo Training done. >> train_log.txt
