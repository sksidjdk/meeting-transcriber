import os
import json
import time
import torch
import warnings
import subprocess
import numpy as np
from pathlib import Path
from faster_whisper import WhisperModel

os.environ.setdefault("HF_HOME", r"D:\aiproject\hf_cache")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PIP_CACHE_DIR", r"D:\aiproject\pip_cache")
os.environ.setdefault("NLTK_DATA", r"D:\aiproject\nltk_data")

warnings.filterwarnings("ignore")

try:
    import imageio_ffmpeg
    import shutil
    _ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _ffmpeg_path:
        _ffmpeg_dir = str(Path(_ffmpeg_path).parent)
        os.environ["PATH"] = os.pathsep.join([_ffmpeg_dir, _project_root, os.environ.get("PATH", "")])
        _target = os.path.join(_project_root, "ffmpeg.exe")
        if not os.path.exists(_target):
            try:
                shutil.copy2(_ffmpeg_path, _target)
            except Exception:
                pass
except ImportError:
    _project_root = str(Path(__file__).resolve().parent.parent)
    os.environ["PATH"] = os.pathsep.join([_project_root, os.environ.get("PATH", "")])

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"

TRANSCRIBE_MODEL = None

def get_transcribe_model():
    global TRANSCRIBE_MODEL
    if TRANSCRIBE_MODEL is None:
        model_path = os.environ.get("WHISPER_MODEL_PATH", r"D:\aiproject\hf_cache\models\faster-whisper-small")
        print(f"[transcriber] 加载模型: {model_path} (device={DEVICE}, compute={COMPUTE_TYPE})")
        TRANSCRIBE_MODEL = WhisperModel(
            model_path,
            device=DEVICE,
            compute_type=COMPUTE_TYPE
        )
    return TRANSCRIBE_MODEL

def get_ffmpeg_exe():
    try:
        import imageio_ffmpeg as _i
        return _i.get_ffmpeg_exe()
    except ImportError:
        return None

def check_ffmpeg():
    ffmpeg_path = get_ffmpeg_exe()
    if ffmpeg_path:
        return True
    
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False

def extract_audio_features(audio_path, start_time, end_time):
    """提取音频片段的多维特征向量用于说话人区分"""
    try:
        import librosa

        y, sr = librosa.load(audio_path, sr=16000, offset=start_time, duration=end_time - start_time)

        if len(y) < 400:
            return None

        feature_vec = []

        # 1. MFCC (13维) + Delta MFCC (13维) — 声道形状特征
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        feature_vec.extend(mfcc_mean.tolist())
        feature_vec.extend(mfcc_std.tolist())

        delta_mfcc = librosa.feature.delta(mfcc)
        delta_mean = np.mean(delta_mfcc, axis=1)
        delta_std = np.std(delta_mfcc, axis=1)
        feature_vec.extend(delta_mean.tolist())
        feature_vec.extend(delta_std.tolist())

        # 2. 基频 F0 — 音高特征
        f0, voiced_flag, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        if np.any(voiced_flag):
            f0_voiced = f0[voiced_flag]
            feature_vec.append(np.nanmean(f0_voiced))
            feature_vec.append(np.nanstd(f0_voiced))
            feature_vec.append(np.sum(voiced_flag) / len(voiced_flag))
        else:
            feature_vec.extend([0.0, 0.0, 0.0])

        # 3. 能量 RMS
        rms = librosa.feature.rms(y=y)[0]
        feature_vec.append(np.mean(rms))
        feature_vec.append(np.std(rms))

        # 4. 频谱质心 — 声音亮度
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        feature_vec.append(np.mean(centroid))
        feature_vec.append(np.std(centroid))

        # 5. 频谱带宽 — 频谱分散度
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        feature_vec.append(np.mean(bandwidth))
        feature_vec.append(np.std(bandwidth))

        # 6. 频谱对比度 (7维) — 谐波结构
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = np.mean(contrast, axis=1)
        feature_vec.extend(contrast_mean.tolist())

        # 7. 过零率 — 噪音程度
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        feature_vec.append(np.mean(zcr))

        # 确保没有 NaN/Inf
        feature_vec = np.nan_to_num(np.array(feature_vec, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        return feature_vec

    except Exception as e:
        print(f"[feature] 特征提取失败: {e}")
        return None


def cluster_speakers_by_features(segments, audio_path):
    """基于多维音频特征的 K-Means 聚类区分说话人"""
    if not segments or len(segments) < 2:
        if segments:
            return _build_single_speaker_result(segments)
        return {}, []

    print(f"[cluster] 提取 {len(segments)} 个片段的音频特征...")

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans

    MIN_SEGMENT_DURATION = 0.4
    feature_vectors = []
    valid_segments = []
    all_segments = []

    for seg in segments:
        if not seg.text.strip():
            continue
        dur = seg.end - seg.start
        feats = extract_audio_features(audio_path, seg.start, seg.end)
        all_segments.append(seg)
        if feats is not None and dur >= MIN_SEGMENT_DURATION:
            feature_vectors.append(feats)
            valid_segments.append(len(all_segments) - 1)

    if len(valid_segments) < 2:
        print("[cluster] 有效特征片段不足，使用停顿法")
        return simple_diarize_by_silence(segments)

    feature_matrix = np.array(feature_vectors)

    scaler = StandardScaler()
    feature_scaled = scaler.fit_transform(feature_matrix)

    n_speakers = 2
    kmeans = KMeans(n_clusters=n_speakers, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(feature_scaled)

    cluster_0_count = np.sum(cluster_labels == 0)
    cluster_1_count = np.sum(cluster_labels == 1)
    print(f"[cluster] KMeans 结果: 类0={cluster_0_count}段, 类1={cluster_1_count}段")

    if cluster_0_count == 0 or cluster_1_count == 0:
        print("[cluster] 聚类失败（单一类别），使用停顿法")
        return simple_diarize_by_silence(segments)

    raw_labels = np.full(len(all_segments), -1, dtype=int)
    for idx, lbl in zip(valid_segments, cluster_labels):
        raw_labels[idx] = lbl

    for i in range(len(raw_labels)):
        if raw_labels[i] == -1:
            prev = i - 1
            while prev >= 0 and raw_labels[prev] == -1:
                prev -= 1
            if prev >= 0:
                raw_labels[i] = raw_labels[prev]
            else:
                nxt = i + 1
                while nxt < len(raw_labels) and raw_labels[nxt] == -1:
                    nxt += 1
                if nxt < len(raw_labels):
                    raw_labels[i] = raw_labels[nxt]
                else:
                    raw_labels[i] = 0

    smoothed_labels = _median_filter_labels(raw_labels.tolist(), window=3)

    processed = []
    for i, seg in enumerate(all_segments):
        speaker_name = f"发言人{smoothed_labels[i] + 1}"
        processed.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "speaker": speaker_name,
            "speaker_label": speaker_name,
            "text": seg.text.strip()
        })

    speakers = {}
    for seg in processed:
        spk = seg["speaker"]
        if spk not in speakers:
            speakers[spk] = {"speaker_id": spk, "total_duration": 0, "total_text": ""}
        speakers[spk]["total_duration"] += seg["end"] - seg["start"]
        speakers[spk]["total_text"] += seg["text"] + " "

    for spk in speakers:
        speakers[spk]["total_duration"] = round(speakers[spk]["total_duration"], 2)
        speakers[spk]["total_text"] = speakers[spk]["total_text"].strip()

    print(f"[cluster] 识别到 {len(speakers)} 个说话人")
    return speakers, processed


def _median_filter_labels(labels, window=3):
    """中值滤波平滑说话人标签"""
    if len(labels) <= window:
        return labels
    from scipy.ndimage import median_filter
    arr = np.array(labels, dtype=np.float64)
    smoothed = median_filter(arr, size=window)
    return [int(round(x)) for x in smoothed]


def _build_single_speaker_result(segments):
    processed = []
    for seg in segments:
        if not seg.text.strip():
            continue
        processed.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "speaker": "发言人1",
            "speaker_label": "发言人1",
            "text": seg.text.strip()
        })
    speakers = {"发言人1": {"speaker_id": "发言人1", "total_duration": 0, "total_text": ""}}
    for s in processed:
        speakers["发言人1"]["total_duration"] += s["end"] - s["start"]
        speakers["发言人1"]["total_text"] += s["text"] + " "
    speakers["发言人1"]["total_duration"] = round(speakers["发言人1"]["total_duration"], 2)
    speakers["发言人1"]["total_text"] = speakers["发言人1"]["total_text"].strip()
    return speakers, processed

def simple_diarize_by_silence(segments):
    """基于停顿的简单区分（备用方案）"""
    if not segments:
        return {}, []
    
    SILENCE_THRESHOLD = 0.8
    
    processed = []
    current_speaker = 0
    
    for i, seg in enumerate(segments):
        if i == 0:
            processed.append({
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "speaker": "发言人1",
                "speaker_label": "发言人1",
                "text": seg.text.strip()
            })
            continue
        
        prev_seg = segments[i-1]
        gap = seg.start - prev_seg.end
        
        if gap > SILENCE_THRESHOLD:
            current_speaker = 1 - current_speaker
        
        speaker_name = f"发言人{current_speaker + 1}"
        processed.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "speaker": speaker_name,
            "speaker_label": speaker_name,
            "text": seg.text.strip()
        })
    
    speakers = {}
    for seg in processed:
        spk = seg["speaker"]
        if spk not in speakers:
            speakers[spk] = {
                "speaker_id": spk,
                "total_duration": 0,
                "total_text": ""
            }
        speakers[spk]["total_duration"] += seg["end"] - seg["start"]
        speakers[spk]["total_text"] += seg["text"] + " "
    
    for spk in speakers:
        speakers[spk]["total_duration"] = round(speakers[spk]["total_duration"], 2)
        speakers[spk]["total_text"] = speakers[spk]["total_text"].strip()
    
    return speakers, processed

def process_audio(audio_path, task_id):
    if not check_ffmpeg():
        return {"error": "FFmpeg not found, please install FFmpeg first"}

    start_time = time.time()

    model = get_transcribe_model()
    print(f"[transcriber] 开始转录: {audio_path}")

    segments, info = model.transcribe(
        audio_path,
        language="zh",
        beam_size=5,
        best_of=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300),
        word_timestamps=True
    )

    segment_list = list(segments)
    print(f"[transcriber] 转录完成，检测到 {len(segment_list)} 个片段，语言: {info.language}")

    # 尝试使用音频特征聚类
    try:
        print("[transcriber] 使用音频特征聚类区分说话人...")
        speakers, processed_segments = cluster_speakers_by_features(segment_list, audio_path)
    except Exception as e:
        print(f"[transcriber] 特征聚类失败，使用停顿方法: {e}")
        speakers, processed_segments = simple_diarize_by_silence(segment_list)
    
    if not speakers:
        speakers = {
            "发言人1": {
                "speaker_id": "SPEAKER_00",
                "total_duration": 0,
                "total_text": ""
            }
        }

    full_text = "\n".join(s["text"] for s in processed_segments)

    summary_text = None
    hf_token = os.environ.get("HF_TOKEN", "")
    if hf_token:
        summary_text = generate_summary(full_text)
    else:
        print("[transcriber] 未配置 HF_TOKEN，跳过摘要生成")

    output = {
        "task_id": task_id,
        "duration": round(time.time() - start_time, 1),
        "total_segments": len(processed_segments),
        "speakers": speakers,
        "segments": processed_segments,
        "full_text": full_text,
        "summary": summary_text,
        "language": info.language,
        "device": DEVICE
    }

    output_path = OUTPUT_DIR / f"{task_id}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"[transcriber] 处理完成，耗时: {output['duration']:.1f}秒")
    return output

def generate_summary(text):
    try:
        from transformers import pipeline
        hf_token = os.environ.get("HF_TOKEN", "")
        if hf_token:
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            summarizer = pipeline("summarization", model="microsoft/phi-2", token=hf_token)
            
            if len(text) > 100:
                summary = summarizer(text[:1000], max_length=100, min_length=30, do_sample=False)
                return summary[0]['summary_text']
    except Exception as e:
        print(f"[transcriber] 摘要生成失败: {e}")
    return None

def convert_audio(input_path, output_path):
    try:
        ffmpeg_exe = get_ffmpeg_exe()
        if ffmpeg_exe:
            subprocess.run(
                [str(ffmpeg_exe), "-i", input_path, "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", output_path],
                capture_output=True,
                check=True
            )
            return output_path
    except Exception as e:
        print(f"[transcriber] 音频转换失败: {e}")
    
    try:
        subprocess.run(
            ["ffmpeg", "-i", input_path, "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", output_path],
            capture_output=True,
            check=True
        )
        return output_path
    except Exception as e:
        print(f"[transcriber] FFmpeg 转换失败: {e}")
        return None
