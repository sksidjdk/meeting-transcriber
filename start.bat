@echo off
chcp 65001 >nul
echo ========================================
echo   会议记录工具 - GPU 加速版
echo ========================================
echo.

cd /d "%~dp0"

set "HF_HOME=D:\aiproject\hf_cache"
set "HF_ENDPOINT=https://hf-mirror.com"
set "NLTK_DATA=D:\aiproject\nltk_data"
set "TMP=D:\aiproject\tmp"
set "PIP_CACHE_DIR=D:\aiproject\pip_cache"

echo 激活 D 盘虚拟环境...
call D:\aiproject\venv_meeting\Scripts\activate.bat

echo.
echo Python 环境:
python --version
echo.

echo 检测 FFmpeg 路径...
for /f "delims=" %%i in ('python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"') do set "FFMPEG_PATH=%%i"
if defined FFMPEG_PATH (
    for %%j in ("%FFMPEG_PATH%") do set "FFMPEG_DIR=%%~dpj"
    set "PATH=%FFMPEG_DIR%;%PATH%"
    echo FFmpeg 目录: %FFMPEG_DIR%
) else (
    echo [警告] 未检测到 imageio_ffmpeg 提供的 FFmpeg
)

echo.
echo ========================================
echo   启动成功！访问：http://localhost:9090
echo ========================================
echo.
echo GPU 检测:
python -c "import torch; print(f'  torch: {torch.__version__}'); print(f'  CUDA: {torch.cuda.is_available()}'); print(f'  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
echo.
echo 可选配置（不需要可不设置）：
echo   set HF_TOKEN=your_hf_token  （说话人分离功能）
echo   set LLM_API_KEY=xxx        （自动生成会议纪要）
echo   set LLM_API_URL=xxx        （LLM API 地址）
echo.

python backend\server.py

pause
