from sqlalchemy.orm import Session
from sqlalchemy import desc
from app.models import FrameRecord, EventRecord, AlertRecord, DetectionRecord
from app.services.vision_service import vision
from app.config import settings
from google import genai

def semantic_search(db: Session, query: str, limit: int = 10):
    vector = vision.embed_text(query)
    rows = db.query(FrameRecord).order_by(FrameRecord.embedding.cosine_distance(vector)).limit(limit).all()
    return [{
        "frame_id": r.id, "video_id": r.video_id, "frame_number": r.frame_number,
        "timestamp_seconds": r.timestamp_seconds, "description": r.description
    } for r in rows if r.embedding is not None]

def ask_agent(db: Session, question: str):
    events = db.query(EventRecord).order_by(desc(EventRecord.timestamp_seconds)).limit(100).all()
    alerts = db.query(AlertRecord).order_by(desc(AlertRecord.timestamp_seconds)).limit(50).all()
    context = {
        "events": [{
            "video_id": e.video_id, "track_id": e.track_id,
            "type": e.event_type, "description": e.description,
            "timestamp_seconds": e.timestamp_seconds, "location": e.location
        } for e in events],
        "alerts": [{
            "message": a.message, "rule": a.rule,
            "timestamp_seconds": a.timestamp_seconds
        } for a in alerts]
    }
    if not settings.gemini_api_key:
        return {"answer": "Gemini is not configured. Retrieved surveillance context is available in the API response.", "context": context}
    client = genai.Client(api_key=settings.gemini_api_key)
    prompt = (
        "Answer the user's question using only the surveillance records below. "
        "If the records do not contain the answer, say so. Do not infer identity or intent.\n"
        f"Records: {context}\nQuestion: {question}"
    )
    response = client.models.generate_content(model=settings.gemini_model, contents=prompt)
    return {"answer": response.text, "context": context}
