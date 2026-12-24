@echo off
setlocal enabledelayedexpansion

echo ============================================================
echo  Qwen-Image Local GPU Generator - Setup
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.10+ first.
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYVER=%%i
echo Python version: %PYVER%

:: Detect Python tag for wheel (cp310, cp311, etc.)
for /f "delims=" %%i in ('python -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')"') do set PYTAG=%%i
echo Python tag: %PYTAG%

echo.
echo [1/5] Installing Python dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install requirements.
    exit /b 1
)

echo.
echo [2/5] Verifying PyTorch CUDA...
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('PyTorch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 (
    echo.
    echo CUDA not available. Installing PyTorch with CUDA 12.4...
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo ERROR: Failed to install PyTorch with CUDA.
        exit /b 1
    )
)

:: Detect torch version for nunchaku wheel
for /f "delims=" %%i in ('python -c "import torch; v=torch.__version__.split('+')[0]; parts=v.split('.'); print(parts[0]+'.'+parts[1])"') do set TORCHVER=%%i
echo PyTorch tag: torch%TORCHVER%

echo.
echo [3/5] Installing Nunchaku INT4 (official Qwen-Image quantization)...
set NUNCHAKU_URL=https://github.com/nunchaku-ai/nunchaku/releases/download/v1.0.1/nunchaku-1.0.1+torch%TORCHVER%-%PYTAG%-%PYTAG%-win_amd64.whl

echo Attempting: %NUNCHAKU_URL%
pip install "%NUNCHAKU_URL%"
if errorlevel 1 (
    echo.
    echo WARNING: Nunchaku wheel install failed for torch%TORCHVER% / %PYTAG%.
    echo The app will fall back to Quanto INT8 model (higher VRAM usage).
    echo Check https://github.com/nunchaku-ai/nunchaku/releases for compatible wheels.
)

echo.
echo [4/5] Running GPU verification test...
python test_gpu.py
if errorlevel 1 (
    echo ERROR: GPU verification failed.
    exit /b 1
)

echo.
echo [5/5] Setup complete!
echo.
echo Next steps:
echo   1. (Optional) Login to Hugging Face for model download:
echo      huggingface-cli login
echo   2. Start the application:
echo      python -m app.main
echo   3. Open http://127.0.0.1:8000 in your browser
echo.
echo First run downloads model weights (~several GB) to models/hf_cache
echo.

endlocal
