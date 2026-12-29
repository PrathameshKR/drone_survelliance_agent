"""AIC GPU inference API: YOLO-World + ByteTrack + CLIP.

Copy this file to ~/surveillance-inference/app.py on the AIC GPU machine.
Run from that directory using the already verified GPU virtual environment.
"""

import hmac
import json
import os
import threading
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Optional

import torch
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from pydantic import BaseModel, Field
from PIL import Image
from ultralytics import YOLOWorld
from transformers import CLIPModel, CLIPProcessor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
YOLO_WEIGHTS = os.getenv("YOLO_WORLD_WEIGHTS", "yolov8s-worldv2.pt")
CLIP_NAME = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
API_KEY = os.getenv("INFERENCE_API_KEY", "")
MAX_IMAGE_BYTES = 20 * 1024 * 1024

# One serialized inference stream protects YOLO's mutable tracker state.
INFERENCE_LOCK = threading.RLock()
yolo = None
clip_model = None
clip_processor = None
active_stream_id: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global yolo, clip_model, clip_processor
    if not API_KEY:
        raise RuntimeError("INFERENCE_API_KEY must be configured before starting the GPU API")
    print(f"Loading YOLO-World on {DEVICE}...")
    yolo = YOLOWorld(YOLO_WEIGHTS).to(DEVICE)
    print(f"Loading CLIP ({CLIP_NAME})...")
    clip_processor = CLIPProcessor.from_pretrained(CLIP_NAME)
    clip_model = CLIPModel.from_pretrained(CLIP_NAME).to(DEVICE).eval()
    print("YOLO-World and CLIP loaded successfully.")
    yield
    print("GPU inference service shutting down.")


app = FastAPI(title="Surveillance GPU Inference API", version="1.1.0", lifespan=lifespan)


class TextEmbeddingRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def authenticate(key: Optional[str]) -> None:
    if not API_KEY or not key or not hmac.compare_digest(key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")


def load_image(contents: bytes) -> Image.Image:
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image upload")
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit")
    try:
        return Image.open(BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc


def reset_tracker_for_new_stream(stream_id: str) -> None:
    global active_stream_id
    if active_stream_id == stream_id:
        return
    predictor = getattr(yolo, "predictor", None)
    for tracker in getattr(predictor, "trackers", []) or []:
        try:
            tracker.reset()
        except Exception:
            pass
    active_stream_id = stream_id


def clip_match_crop(image: Image.Image, bbox: list[float], descriptions: list[str]) -> dict:
    width, height = image.size
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width, int(x1)))
    x2 = max(0, min(width, int(x2)))
    y1 = max(0, min(height, int(y1)))
    y2 = max(0, min(height, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return {"clip_best_match": "", "clip_score": 0.0, "clip_scores": []}

    texts = descriptions or ["an object"]
    crop = image.crop((x1, y1, x2, y2))
    inputs = clip_processor(text=texts, images=crop, return_tensors="pt", padding=True).to(DEVICE)
    with torch.inference_mode():
        outputs = clip_model(**inputs)
        image_emb = F.normalize(outputs.image_embeds, p=2, dim=-1)
        text_emb = F.normalize(outputs.text_embeds, p=2, dim=-1)
        scores = (image_emb @ text_emb.T).squeeze(0).float().cpu().tolist()
    best_index = max(range(len(scores)), key=scores.__getitem__)
    return {
        "clip_best_match": texts[best_index],
        "clip_score": float(scores[best_index]),
        "clip_scores": [
            {"description": text, "score": float(score)}
            for text, score in zip(texts, scores)
        ],
    }


def image_embedding(image: Image.Image) -> list[float]:
    inputs = clip_processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        embedding = clip_model.get_image_features(**inputs)
        embedding = F.normalize(embedding, p=2, dim=-1)
    return embedding[0].float().cpu().tolist()


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "yolo_loaded": yolo is not None,
        "clip_loaded": clip_model is not None,
    }


@app.post("/analyze-frame")
def analyze_frame(
    file: UploadFile = File(...),
    stream_id: str = Form(...),
    classes: str = Form("person,car,bicycle,motorcycle,bus,truck"),
    clip_descriptions: str = Form("[]"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    authenticate(x_api_key)
    image = load_image(file.file.read())
    labels = list(dict.fromkeys(item.strip() for item in classes.split(",") if item.strip()))
    if not labels:
        raise HTTPException(status_code=400, detail="At least one detector class is required")
    try:
        descriptions = json.loads(clip_descriptions)
        if not isinstance(descriptions, list) or not all(isinstance(x, str) for x in descriptions):
            raise ValueError("clip_descriptions must be a JSON array of strings")
        descriptions = descriptions[:20]
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with INFERENCE_LOCK:
        reset_tracker_for_new_stream(stream_id)
        yolo.set_classes(labels)
        with torch.inference_mode():
            result = yolo.track(
                source=image,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.15,
                verbose=False,
            )[0]

        detections = []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.detach().cpu().tolist()
            confidences = boxes.conf.detach().cpu().tolist()
            class_ids = boxes.cls.detach().cpu().tolist()
            track_ids = (
                boxes.id.detach().cpu().tolist()
                if boxes.id is not None else [None] * len(xyxy)
            )
            for bbox, confidence, class_id, track_id in zip(xyxy, confidences, class_ids, track_ids):
                class_index = int(class_id)
                label = str(result.names[class_index])
                match = clip_match_crop(image, bbox, descriptions)
                detections.append({
                    "label": label,
                    "yolo_confidence": float(confidence),
                    "bbox": [round(float(value), 2) for value in bbox],
                    "track_id": None if track_id is None else int(track_id),
                    **match,
                })

        embedding = image_embedding(image)

    return {
        "status": "success",
        "stream_id": stream_id,
        "image_width": image.width,
        "image_height": image.height,
        "classes_requested": labels,
        "total_detections": len(detections),
        "detections": detections,
        "frame_embedding": embedding,
    }


@app.post("/embed-text")
def embed_text(
    req: TextEmbeddingRequest,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    authenticate(x_api_key)
    with INFERENCE_LOCK:
        inputs = clip_processor(text=[req.text], return_tensors="pt", padding=True).to(DEVICE)
        with torch.inference_mode():
            embedding = clip_model.get_text_features(**inputs)
            embedding = F.normalize(embedding, p=2, dim=-1)
    return {
        "status": "success",
        "model": CLIP_NAME,
        "embedding_dimension": int(embedding.shape[-1]),
        "embedding": embedding[0].float().cpu().tolist(),
    }


# Backward-compatible diagnostic endpoints retained from the initial GPU deployment.
@app.post("/detect")
def detect(
    file: UploadFile = File(...),
    classes: str = Form("person,car,bicycle,motorcycle,bus,truck"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    authenticate(x_api_key)
    image = load_image(file.file.read())
    labels = list(dict.fromkeys(item.strip() for item in classes.split(",") if item.strip()))
    with INFERENCE_LOCK:
        yolo.set_classes(labels)
        with torch.inference_mode():
            results = yolo.predict(source=image, conf=0.15, verbose=False)
    detections = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls.item())
            detections.append({
                "class": result.names[class_id],
                "confidence": round(float(box.conf.item()), 4),
                "bbox": [round(float(value), 2) for value in box.xyxy[0].tolist()],
            })
    return {
        "status": "success", "image_width": image.width, "image_height": image.height,
        "classes_requested": labels, "total_detections": len(detections), "detections": detections,
    }


@app.post("/embed")
def embed(
    file: UploadFile = File(...),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    authenticate(x_api_key)
    image = load_image(file.file.read())
    with INFERENCE_LOCK:
        embedding = image_embedding(image)
    return {
        "status": "success", "model": CLIP_NAME,
        "embedding_dimension": len(embedding), "embedding": embedding,
    }
