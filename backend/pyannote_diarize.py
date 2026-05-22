import os
import sys
import json
import warnings

os.environ["HF_HOME"] = r"D:\aiproject\hf_cache"

warnings.filterwarnings("ignore")

def diarize_with_pyannote(audio_path, num_speakers=None):
    import torch
    from pyannote.audio import Pipeline
    
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        return None, "HF_TOKEN not configured"
    
    print(f"[pyannote] Loading pipeline...")
    print(f"[pyannote] Token: {hf_token[:10]}...")
    
    try:
        if "HF_ENDPOINT" in os.environ:
            del os.environ["HF_ENDPOINT"]
        
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=hf_token
        )
        print(f"[pyannote] Pipeline loaded successfully")
    except Exception as e:
        return None, f"Failed to load pipeline: {e}"
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[pyannote] Using device: {device}")
        pipeline = pipeline.to(device)
    except Exception as e:
        print(f"[pyannote] Failed to move to device, using CPU: {e}")
    
    print(f"[pyannote] Running diarization on: {audio_path}")
    try:
        diarization = pipeline(
            audio_path,
            num_speakers=num_speakers if num_speakers else None,
            min_speakers=2,
            max_speakers=4
        )
        
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "start": round(turn.start, 2),
                "end": round(turn.end, 2),
                "speaker": speaker
            })
        
        print(f"[pyannote] Diarization complete, found {len(segments)} speaker segments")
        return segments, None
        
    except Exception as e:
        return None, f"Diarization failed: {e}"


def assign_speakers_to_transcript(segments, transcript_segments):
    if not segments or not transcript_segments:
        return transcript_segments
    
    result = []
    for seg in transcript_segments:
        seg_start = seg["start"]
        seg_end = seg["end"]
        
        best_speaker = None
        best_overlap = 0
        
        for diar_seg in segments:
            if diar_seg["end"] <= seg_start or diar_seg["start"] >= seg_end:
                continue
            
            overlap_start = max(seg_start, diar_seg["start"])
            overlap_end = min(seg_end, diar_seg["end"])
            overlap = overlap_end - overlap_start
            
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = diar_seg["speaker"]
        
        if best_speaker is None:
            best_speaker = segments[0]["speaker"]
        
        result.append({
            "start": seg["start"],
            "end": seg["end"],
            "speaker": best_speaker,
            "speaker_label": best_speaker,
            "text": seg["text"]
        })
    
    return result


def build_speakers_dict(processed_segments):
    speakers = {}
    for seg in processed_segments:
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
    
    return speakers


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(json.dumps({"error": "Usage: pyannote_diarize.py <audio_path> <transcript_json>"}))
        sys.exit(1)
    
    audio_path = sys.argv[1]
    transcript_json = sys.argv[2]
    
    try:
        transcript_data = json.loads(transcript_json)
        transcript_segments = transcript_data.get("segments", [])
    except json.JSONDecodeError:
        transcript_segments = []
    
    segments, error = diarize_with_pyannote(audio_path)
    
    if error:
        print(json.dumps({"error": error}))
        sys.exit(1)
    
    processed_segments = assign_speakers_to_transcript(segments, transcript_segments)
    speakers = build_speakers_dict(processed_segments)
    
    result = {
        "diarization_segments": segments,
        "processed_segments": processed_segments,
        "speakers": speakers
    }
    
    print(json.dumps(result, ensure_ascii=False, indent=2))
