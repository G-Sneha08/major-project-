from pathlib import Path
from typing import Dict, Any
import cv2
from fastapi import APIRouter, HTTPException, Response
from app.config import settings
from app.core.face_engine import face_engine
from app.core.minifasnet_adapter import check_minifasnet_ready
from app.core.rose_liveness_runner import check_liveness_model_ready
from app.core.voice_engine import voice_engine
from app.core.voice_antispoof_runner import check_voice_antispoof_ready
from app.database import engine

router = APIRouter(prefix="/system", tags=["System & Dataset"])

@router.get("/status")
def get_system_status() -> Dict[str, Any]:
    """Check health of the backend, MySQL connection, and biometric models."""
    db_ok = False
    db_type = "unknown"
    try:
        with engine.connect():
            db_ok = True
            db_type = "MySQL" if "mysql" in str(engine.url) else "SQLite"
    except Exception as e:
        db_type = f"Error: {e}"

    face_model_ok = face_engine.app is not None
    voice_model_ok = voice_engine.is_ready()
    face_liveness_ok = check_liveness_model_ready()
    minifasnet_ok = check_minifasnet_ready()
    voice_antispoof_ok = check_voice_antispoof_ready()
    all_models_ready = face_model_ok and voice_model_ok and face_liveness_ok and minifasnet_ok and voice_antispoof_ok

    return {
        "status": "ONLINE" if (db_ok and all_models_ready) else "DEGRADED",
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "database": db_type,
        "database_connected": db_ok,
        "face_model": "InsightFace ArcFace (buffalo_l)",
        "face_model_ready": face_model_ok,
        "voice_model": "SpeechBrain ECAPA-TDNN (spkrec-ecapa-voxceleb)",
        "whisper_model": f"OpenAI Whisper ({settings.WHISPER_MODEL_SIZE})",
        "voice_model_ready": voice_model_ok,
        "face_liveness_model": "ROSE-Youtu SVM + MiniFASNetV2 (2.7_80x80)",
        "face_liveness_model_ready": face_liveness_ok and minifasnet_ok,
        "rose_liveness_ready": face_liveness_ok,
        "minifasnet_liveness_ready": minifasnet_ok,
        "voice_antispoof_model": "Voice anti-spoof tuned SVM",
        "voice_antispoof_model_ready": voice_antispoof_ok,
        "models_ready": all_models_ready,
        "face_similarity_threshold": settings.FACE_SIMILARITY_THRESHOLD,
        "voice_similarity_threshold": settings.VOICE_SIMILARITY_THRESHOLD,
        "challenge_threshold": settings.CHALLENGE_MATCH_THRESHOLD,
        "encryption": "AES-256-GCM Authenticated Encryption"
    }

@router.get("/samples")
def list_available_samples() -> Dict[str, Any]:
    """List available real dataset samples from MSU_AVIS for interactive testing."""
    dataset_path = Path(settings.DATASET_PATH)
    gallery_face_path = dataset_path / "Gallery" / "face"
    probes_path = dataset_path / "Probe_clips"

    gallery_files = []
    if gallery_face_path.exists():
        for f in sorted(gallery_face_path.glob("*.mp4"))[:12]:
            gallery_files.append({
                "filename": f.name,
                "path": str(f),
                "subject_hint": f.stem.replace("G_F", "Subject ")
            })

    probe_samples = []
    if probes_path.exists():
        # Pick clips from S01_V1 (genuine for Subj 1), S02_V1 (impostor for Subj 1, genuine for Subj 2), etc.
        for session_dir in sorted(probes_path.glob("S*_V1"))[:6]:
            clips = list(sorted(session_dir.glob("*.mp4")))
            for clip in clips[:3]:
                probe_samples.append({
                    "session": session_dir.name,
                    "filename": clip.name,
                    "rel_path": f"{session_dir.name}/{clip.name}",
                    "subject": session_dir.name.split("_")[0]
                })

    return {
        "dataset_found": dataset_path.exists(),
        "gallery_faces": gallery_files,
        "probe_samples": probe_samples
    }

@router.get("/sample-frame/{category}/{subpath:path}")
def get_sample_frame(category: str, subpath: str):
    """
    Extract a middle frame from an MSU_AVIS video and return it as image/jpeg.
    category: 'gallery' or 'probe'
    """
    dataset_path = Path(settings.DATASET_PATH)
    if category == "gallery":
        sample_root = dataset_path / "Gallery" / "face"
    elif category == "probe":
        sample_root = dataset_path / "Probe_clips"
    else:
        raise HTTPException(status_code=400, detail="Invalid category. Use 'gallery' or 'probe'.")

    try:
        resolved_root = sample_root.resolve(strict=True)
        video_path = (resolved_root / subpath).resolve(strict=True)
        video_path.relative_to(resolved_root)
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="Sample video not found.")
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Sample video not found.")

    frame = face_engine.extract_frame_from_video(str(video_path))
    if frame is None:
        raise HTTPException(status_code=500, detail="Could not extract frame from sample video.")

    ret, buffer = cv2.imencode(".jpg", frame)
    if not ret:
        raise HTTPException(status_code=500, detail="Failed to encode JPEG frame.")

    return Response(content=buffer.tobytes(), media_type="image/jpeg")
