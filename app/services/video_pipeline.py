import os
import cv2
from PIL import Image
from sqlalchemy.orm import Session
from app.config import settings
from app.models import VideoRecord, FrameRecord, DetectionRecord, EventRecord, AlertRecord
from app.services.vision_service import vision
from app.schemas import MonitoringConfig

def analyze_video(path: str, filename: str, config: MonitoringConfig, db: Session):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open uploaded video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video = VideoRecord(filename=filename, fps=float(fps), frame_count=total_frames)
    db.add(video)
    db.commit()
    db.refresh(video)

    labels = config.detector_labels or [config.target_object]
    vision.configure_classes(labels)

    frame_idx = 0
    processed = 0
    track_first_seen = {}
    track_last_seen = {}
    target_counts = {}
    try:
        while processed < settings.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            current = frame_idx
            frame_idx += 1
            if current % max(1, settings.frame_stride) != 0:
                continue

            ts = current / fps
            detections = vision.detect_and_track(frame, labels, persist=True)
            frame_desc_parts = []
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            frame_obj = FrameRecord(
                video_id=video.id, frame_number=current,
                timestamp_seconds=float(ts), description=""
            )
            db.add(frame_obj)
            db.flush()

            accepted = []
            for det in detections:
                match = vision.clip_match(frame, det["bbox"], config.clip_descriptions)
                score = match["score"]
                # CLIP scores are cosine-like similarities, not probabilities.
                if score < settings.clip_threshold:
                    continue

                desc = match["best_description"]
                frame_desc_parts.append(f'{det["label"]}: {desc}')
                db.add(DetectionRecord(
                    frame_id=frame_obj.id,
                    track_id=det["track_id"],
                    label=det["label"],
                    requested_description=config.instruction,
                    clip_score=score,
                    yolo_confidence=det["yolo_confidence"],
                    bbox={"xyxy": det["bbox"]},
                    attributes={"clip_best_match": desc, "clip_scores": match["scores"]}
                ))
                accepted.append((det, desc, score))

                tid = det["track_id"]
                if tid is not None:
                    track_first_seen.setdefault(tid, ts)
                    track_last_seen[tid] = ts
                    target_counts[tid] = target_counts.get(tid, 0) + 1

            frame_obj.description = "; ".join(frame_desc_parts) if frame_desc_parts else "No target match above threshold"
            # Frame-level visual embedding for semantic search.
            pil = Image.fromarray(frame)
            frame_obj.embedding = vision.embed_image(pil)
            db.flush()

            for det, desc, score in accepted:
                db.add(EventRecord(
                    video_id=video.id, track_id=det["track_id"],
                    event_type="target_detected",
                    description=f'{desc} detected at {ts:.2f}s',
                    timestamp_seconds=float(ts), location="unknown",
                    metadata_json={"label": det["label"], "clip_score": score}
                ))

            processed += 1
            if processed % 25 == 0:
                db.commit()

        db.commit()

        # Repeated appearance alert: count distinct tracks observed for this video.
        distinct_tracks = len(track_counts := target_counts)
        for rule in config.alert_rules:
            if rule.kind == "repeat_appearances" and distinct_tracks >= rule.threshold:
                db.add(AlertRecord(
                    video_id=video.id, severity="medium",
                    message=f"Matching target appeared in {distinct_tracks} distinct tracker IDs.",
                    rule=rule.kind, timestamp_seconds=0.0
                ))
        db.commit()
        return {
            "video_id": video.id, "filename": filename,
            "total_frames": total_frames, "processed_frames": processed,
            "distinct_track_ids": distinct_tracks,
            "detections": db.query(DetectionRecord).join(FrameRecord).filter(FrameRecord.video_id == video.id).count(),
            "events": db.query(EventRecord).filter_by(video_id=video.id).count(),
            "alerts": db.query(AlertRecord).filter_by(video_id=video.id).count()
        }
    finally:
        cap.release()
        if os.path.exists(path):
            os.remove(path)
