会议记录工具 - 智能说话人分离
================================

基于 WhisperX + pyannote 的本地会议录音转写工具，
支持按音色自动区分发言人（Speaker Diarization）。

功能：
- 实时录音：浏览器直接录制麦克风音频，带音量可视化
- 上传录音：支持 mp3 / wav / m4a / webm / ogg 格式
- 通过声纹识别区分不同发言人（Speaker Diarization）
- 生成带发言人标签的逐字稿
- 可选的 AI 会议纪要生成
- 支持下载逐字稿和会议纪要
- 纯本地运行，数据安全

使用方法
--------

1. 安装依赖

   双击 start.bat 自动安装，
   或手动执行：
   pip install -r requirements.txt

2. 安装 FFmpeg（必须）

   下载：https://ffmpeg.org/download.html
   或：winget install FFmpeg
   确保 ffmpeg 命令在终端可用

3. 启动

   双击 start.bat
   或：python backend\server.py

4. 打开浏览器

   访问 http://localhost:9090

可选配置（环境变量）
--------------------

   HF_TOKEN=your_hf_token
       提高说话人分离准确率
       从 https://huggingface.co/settings/tokens 获取

   LLM_API_KEY=xxx
   LLM_API_URL=https://api.openai.com/v1/chat/completions
   LLM_MODEL=gpt-3.5-turbo
       配置后自动生成会议纪要
       （也支持兼容 OpenAI 格式的其他 API）

技术栈
------

   - WhisperX：语音识别 + 字级对齐
   - pyannote-audio：声纹识别 + 说话人分离
   - FastAPI：后端服务
   - vanilla HTML/CSS/JS：前端界面

注意
----

   - 首次运行会自动下载模型（约 3GB），需要联网
   - GPU 用户建议安装 CUDA 版 torch：pip install torch --index-url https://download.pytorch.org/whl/cu121
   - CPU 也可以运行，但速度较慢