import os

import cv2
from sqlalchemy.orm import Session

from app.config import settings
from app.models import VideoRecord, FrameRecord, DetectionRecord, EventRecord, AlertRecord
from app.services.inference_client import inference
from app.schemas import MonitoringConfig


def analyze_video(path: str, filename: str, config: MonitoringConfig, db: Session):
    """Decode locally on Render, sample at the configured interval, and delegate CV to AIC GPU."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open uploaded video")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video = VideoRecord(filename=filename, fps=fps, frame_count=total_frames)
    db.add(video)
    db.commit()
    db.refresh(video)

    labels = list(dict.fromkeys(config.detector_labels or [config.target_object]))
    interval = max(0.1, float(settings.frame_interval_seconds))
    next_sample_at = 0.0
    frame_idx = 0
    processed = 0
    target_counts: dict[int, int] = {}

    try:
        while processed < settings.max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            current = frame_idx
            frame_idx += 1
            timestamp = current / fps
            if timestamp + 1e-6 < next_sample_at:
                continue
            next_sample_at += interval

            encoded_ok, encoded = cv2.imencode(
                ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
            )
            if not encoded_ok:
                raise RuntimeError(f"Could not JPEG-encode sampled frame {current}.")

            # One request per sampled frame. AIC performs YOLO-World, ByteTrack,
            # CLIP crop matching, and the 512D frame embedding on the GPU.
            gpu_result = inference.analyze_frame(
                encoded.tobytes(),
                stream_id=str(video.id),
                classes=labels,
                clip_descriptions=config.clip_descriptions or [config.instruction],
            )

            frame_obj = FrameRecord(
                video_id=video.id,
                frame_number=current,
                timestamp_seconds=float(timestamp),
                description="",
                embedding=gpu_result["frame_embedding"],
            )
            db.add(frame_obj)
            db.flush()

            accepted = []
            frame_desc_parts = []
            for det in gpu_result.get("detections", []):
                score = float(det.get("clip_score", 0.0))
                if score < settings.clip_threshold:
                    continue

                description = str(det.get("clip_best_match") or det.get("label") or "object")
                frame_desc_parts.append(f'{det["label"]}: {description}')
                db.add(DetectionRecord(
                    frame_id=frame_obj.id,
                    track_id=det.get("track_id"),
                    label=str(det["label"]),
                    requested_description=config.instruction,
                    clip_score=score,
                    yolo_confidence=float(det["yolo_confidence"]),
                    bbox={"xyxy": det["bbox"]},
                    attributes={
                        "clip_best_match": description,
                        "clip_scores": det.get("clip_scores", []),
                    },
                ))
                accepted.append((det, description, score))
                track_id = det.get("track_id")
                if track_id is not None:
                    track_id = int(track_id)
                    target_counts[track_id] = target_counts.get(track_id, 0) + 1

            frame_obj.description = (
                "; ".join(frame_desc_parts)
                if frame_desc_parts else "No target match above threshold"
            )
            db.flush()

            for det, description, score in accepted:
                db.add(EventRecord(
                    video_id=video.id,
                    track_id=det.get("track_id"),
                    event_type="target_detected",
                    description=f"{description} detected at {timestamp:.2f}s",
                    timestamp_seconds=float(timestamp),
                    location="unknown",
                    metadata_json={"label": det["label"], "clip_score": score},
                ))

            processed += 1
            if processed % 25 == 0:
                db.commit()

        db.commit()
        distinct_tracks = len(target_counts)
        for rule in config.alert_rules:
            if rule.kind == "repeat_appearances" and distinct_tracks >= rule.threshold:
                db.add(AlertRecord(
                    video_id=video.id,
                    severity="medium",
                    message=f"Matching target appeared in {distinct_tracks} distinct tracker IDs.",
                    rule=rule.kind,
                    timestamp_seconds=0.0,
                ))
        db.commit()
        return {
            "video_id": video.id,
            "filename": filename,
            "total_frames": total_frames,
            "processed_frames": processed,
            "sampling_interval_seconds": interval,
            "distinct_track_ids": distinct_tracks,
            "detections": db.query(DetectionRecord).join(FrameRecord).filter(
                FrameRecord.video_id == video.id
            ).count(),
            "events": db.query(EventRecord).filter_by(video_id=video.id).count(),
            "alerts": db.query(AlertRecord).filter_by(video_id=video.id).count(),
        }
    except Exception:
        db.rollback()
        raise
    finally:
        cap.release()
        if os.path.exists(path):
            os.remove(path)
