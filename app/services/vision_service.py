import threading
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLOWorld
from transformers import CLIPModel, CLIPProcessor
from app.config import settings

class VisionService:
    def __init__(self):
        self.device = "cuda" if settings.device == "auto" and torch.cuda.is_available() else (
            "cpu" if settings.device == "auto" else settings.device
        )
        self.yolo = None
        self.clip = None
        self.clip_processor = None
        self._lock = threading.Lock()

    def load(self):
        if self.yolo is None:
            self.yolo = YOLOWorld(settings.yolo_world_weights)
        if self.clip is None:
            self.clip = CLIPModel.from_pretrained(settings.clip_model).to(self.device).eval()
            self.clip_processor = CLIPProcessor.from_pretrained(settings.clip_model)

    def configure_classes(self, labels: list[str]):
        self.load()
        labels = list(dict.fromkeys([x.strip() for x in labels if x.strip()]))
        if not labels:
            labels = ["person", "car", "truck"]
        with self._lock:
            self.yolo.set_classes(labels)
        return labels

    def detect_and_track(self, frame: np.ndarray, labels: list[str], persist=True):
        self.load()
        # Classes are configured once per monitoring job, not once per frame.
        with self._lock:
            result = self.yolo.track(
                frame, persist=persist, tracker="bytetrack.yaml",
                conf=settings.yolo_confidence, verbose=False
            )[0]
        detections = []
        if result.boxes is None:
            return detections
        names = result.names
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
        for box, conf, cls, track_id in zip(xyxy, confs, classes, ids):
            x1, y1, x2, y2 = [int(v) for v in box]
            detections.append({
                "bbox": [x1, y1, x2, y2],
                "label": str(names[int(cls)]),
                "yolo_confidence": float(conf),
                "track_id": None if track_id is None else int(track_id)
            })
        return detections

    @torch.inference_mode()
    def clip_match(self, frame: np.ndarray, bbox: list[int], descriptions: list[str]):
        self.load()
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return {"best_description": "", "score": 0.0, "scores": []}
        crop = Image.fromarray(frame[y1:y2, x1:x2, ::-1])
        texts = descriptions or ["an object"]
        inputs = self.clip_processor(text=texts, images=crop, return_tensors="pt", padding=True).to(self.device)
        outputs = self.clip(**inputs)
        image_emb = outputs.image_embeds
        text_emb = outputs.text_embeds
        image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        sims = (image_emb @ text_emb.T).squeeze(0).detach().cpu().numpy()
        best = int(np.argmax(sims))
        return {
            "best_description": texts[best],
            "score": float(sims[best]),
            "scores": [{"description": t, "score": float(s)} for t, s in zip(texts, sims)]
        }

    @torch.inference_mode()
    def embed_text(self, text: str) -> list[float]:
        self.load()
        inputs = self.clip_processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        emb = self.clip.get_text_features(**inputs)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb[0].cpu().numpy().astype(float).tolist()

    @torch.inference_mode()
    def embed_image(self, image: Image.Image) -> list[float]:
        self.load()
        inputs = self.clip_processor(images=image, return_tensors="pt").to(self.device)
        emb = self.clip.get_image_features(**inputs)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb[0].cpu().numpy().astype(float).tolist()

vision = VisionService()
