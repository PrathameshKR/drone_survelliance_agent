# AIC GPU inference service

This service runs YOLO-World + ByteTrack + CLIP on the AIC GPU instance. Render must not install or load these model packages.

## Deploy on the existing AIC GPU

The existing instance already has a working environment and downloaded `yolov8s-worldv2.pt`. Keep its existing PyTorch 2.2.1 / TorchVision 0.17.1 / NumPy 1.26.3 installation; do not reinstall CUDA or PyTorch.

1. Copy `gpu_inference/app.py` from this repository to `~/surveillance-inference/app.py` on the GPU server.
2. Activate the already-created environment:

   ```bash
   cd ~/surveillance-inference
   source venv/bin/activate
   ```

3. Ensure `.env` contains the same `INFERENCE_API_KEY` configured on Render, plus the optional model settings:

   ```env
   INFERENCE_API_KEY=your-existing-secret
   YOLO_WORLD_WEIGHTS=yolov8s-worldv2.pt
   CLIP_MODEL=openai/clip-vit-base-patch32
   ```

4. Stop the old Uvicorn process and start the updated service:

   ```bash
   set -a; source .env; set +a
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```

5. Keep the persistent VPS-to-GPU SSH tunnel and VPS Nginx reverse proxy as already configured. The VPS should forward `127.0.0.1:8000` to the GPU's `127.0.0.1:8000`.

## API contract

- `GET /health`: liveness and loaded model state; intentionally unauthenticated for health checks.
- `POST /analyze-frame`: multipart fields `file`, `stream_id`, comma-separated `classes`, and JSON-array string `clip_descriptions`; header `X-API-Key`. Returns detections with ByteTrack IDs and CLIP crop similarities, plus a normalized 512D frame embedding.
- `POST /embed-text`: JSON `{"text":"..."}` and header `X-API-Key`; returns a normalized 512D CLIP text embedding for pgvector search.
- `POST /detect` and `POST /embed`: retained diagnostic endpoints.

Inference is serialized because Ultralytics tracking state is mutable. A change in `stream_id` resets tracker state before processing the next video. This first deployment supports one active video-analysis stream at a time.
