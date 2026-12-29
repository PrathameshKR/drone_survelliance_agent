import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, Depends, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from sqlalchemy import desc

from app.db import init_db, get_db
from app.models import MonitoringConfigRecord, EventRecord, AlertRecord, DetectionRecord, FrameRecord
from app.schemas import ConfigureRequest, SearchRequest, AskRequest, MonitoringConfig
from app.services.gemini_service import parse_instruction
from app.services.video_pipeline import analyze_video
from app.services.query_service import semantic_search, ask_agent
from app.services.inference_client import inference, InferenceServiceError
from app.config import settings

app = FastAPI(title="Natural Language Driven Open-Vocabulary Surveillance Agent", version="1.1.0")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
ACTIVE_CONFIG: MonitoringConfig | None = None


@app.on_event("startup")
def startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok", "service": "surveillance-agent"}


@app.get("/api/health/inference")
def inference_health():
    result = inference.health()
    status = result.get("status")
    return {"status": status, "inference": result}


@app.get("/", response_class=HTMLResponse)
def dashboard():
    with open("app/static/index.html", encoding="utf-8") as f:
        return f.read()


@app.post("/api/monitoring/config")
def configure(req: ConfigureRequest, db: Session = Depends(get_db)):
    global ACTIVE_CONFIG
    try:
        cfg = parse_instruction(req.instruction)
        if not cfg.detector_labels:
            cfg.detector_labels = [cfg.target_object]
        if not cfg.clip_descriptions:
            cfg.clip_descriptions = [req.instruction, f"a {cfg.target_object}"]
        ACTIVE_CONFIG = cfg
        row = MonitoringConfigRecord(
            instruction=req.instruction, config_json=cfg.model_dump(), active=True
        )
        db.add(row)
        db.commit()
        return {"message": "Monitoring configuration saved", "configuration": cfg.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse instruction: {exc}") from exc


@app.get("/api/monitoring/config")
def get_config():
    return {"configuration": None if ACTIVE_CONFIG is None else ACTIVE_CONFIG.model_dump()}


@app.post("/api/videos/analyze")
async def upload_video(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if ACTIVE_CONFIG is None:
        raise HTTPException(
            status_code=400,
            detail="Configure a natural-language monitoring instruction first.",
        )
    ext = Path(file.filename or "").suffix.lower()
    if ext not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise HTTPException(status_code=400, detail="Upload MP4, MOV, AVI, or MKV.")

    tmp_path = None
    size = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.max_video_mb * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Video exceeds configured upload limit.")
                tmp.write(chunk)

        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded video is empty.")
        result = analyze_video(
            tmp_path, file.filename or "uploaded_video", ACTIVE_CONFIG, db
        )
        tmp_path = None  # analyze_video owns and removes the temporary file.
        return result
    except InferenceServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video analysis failed: {exc}") from exc
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/api/events")
def get_events(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.query(EventRecord).order_by(desc(EventRecord.id)).limit(min(limit, 200)).all()
    return [{
        "id": r.id, "video_id": r.video_id, "track_id": r.track_id,
        "description": r.description, "timestamp_seconds": r.timestamp_seconds,
        "location": r.location,
    } for r in rows]


@app.get("/api/alerts")
def get_alerts(db: Session = Depends(get_db)):
    rows = db.query(AlertRecord).order_by(desc(AlertRecord.id)).limit(100).all()
    return [{
        "id": r.id, "severity": r.severity, "message": r.message,
        "rule": r.rule, "timestamp_seconds": r.timestamp_seconds,
        "acknowledged": r.acknowledged,
    } for r in rows]


@app.post("/api/search")
def search(req: SearchRequest, db: Session = Depends(get_db)):
    try:
        return {"results": semantic_search(db, req.query, req.limit)}
    except InferenceServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}") from exc


@app.post("/api/ask")
def ask(req: AskRequest, db: Session = Depends(get_db)):
    try:
        return ask_agent(db, req.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question failed: {exc}") from exc


@app.get("/api/stats")
def stats(db: Session = Depends(get_db)):
    return {
        "frames": db.query(FrameRecord).count(),
        "detections": db.query(DetectionRecord).count(),
        "events": db.query(EventRecord).count(),
        "alerts": db.query(AlertRecord).count(),
    }
