import os
import json
import uuid
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\aiproject\hf_cache")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PIP_CACHE_DIR", r"D:\aiproject\pip_cache")
os.environ.setdefault("NLTK_DATA", r"D:\aiproject\nltk_data")
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

try:
    import imageio_ffmpeg
    import shutil
    _ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _ffmpeg_path:
        _ffmpeg_dir = str(Path(_ffmpeg_path).parent)
        os.environ["PATH"] = os.pathsep.join([_ffmpeg_dir, _project_root, os.environ.get("PATH", "")])
        _target = os.path.join(_ffmpeg_dir, "ffmpeg.exe")
        if not os.path.exists(_target) and _ffmpeg_path != _target:
            try:
                shutil.copy2(_ffmpeg_path, _target)
            except Exception:
                pass
    else:
        os.environ["PATH"] = os.pathsep.join([_project_root, os.environ.get("PATH", "")])
except ImportError:
    _project_root = str(Path(__file__).resolve().parent.parent)
    os.environ["PATH"] = os.pathsep.join([_project_root, os.environ.get("PATH", "")])

from transcriber import process_audio, check_ffmpeg, get_ffmpeg_exe

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

app = FastAPI(title="会议记录工具 - Speaker Diarization")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def index():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Frontend not found</h1>")


@app.get("/api/status")
async def status():
    ffmpeg_ok = check_ffmpeg()
    import torch
    return JSONResponse({
        "status": "ok",
        "ffmpeg": ffmpeg_ok,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_available": torch.cuda.is_available()
    })


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...)):
    task_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix if file.filename else ".wav"
    audio_path = UPLOAD_DIR / f"{task_id}{ext}"

    with open(audio_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        result = process_audio(str(audio_path), task_id)
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
        return JSONResponse(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if audio_path.exists():
            audio_path.unlink()


@app.get("/api/result/{task_id}")
async def get_result(task_id: str):
    result_path = OUTPUT_DIR / f"{task_id}.json"
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Result not found")
    return JSONResponse(json.loads(result_path.read_text(encoding="utf-8")))


@app.get("/{filename:path}")
async def static_files(filename: str):
    file_path = FRONTEND_DIR / filename
    if file_path.exists() and file_path.is_file():
        return FileResponse(str(file_path))
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9090)