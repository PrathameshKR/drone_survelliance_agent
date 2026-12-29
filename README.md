# Natural Language Driven Open-Vocabulary Surveillance Agent

A surveillance analysis prototype using FastAPI, Gemini, YOLO-World, CLIP, ByteTrack, PostgreSQL + pgvector, and a small HTML dashboard.

## Current deployment split

- **Render application (CPU):** dashboard, FastAPI routes, Gemini instruction parsing and question answering, OpenCV video decoding, event/alert logic, and PostgreSQL persistence.
- **AIC GPU server:** YOLO-World detection, ByteTrack, CLIP crop matching, image embeddings, and text embeddings.
- **AIC Cloud VPS:** permanent HTTPS entry point, Nginx reverse proxy, and persistent SSH tunnel to the GPU server.
- **PostgreSQL with pgvector:** durable frames, detections, events, alerts, and 512-dimensional CLIP frame embeddings.

Render no longer loads PyTorch, Ultralytics, or Transformers. It samples video at one frame per second by default and sends sampled JPEG frames to the AIC GPU API. The GPU returns detections, tracker IDs, CLIP crop scores, and the full-frame embedding. Semantic-search text embeddings are also requested from the GPU service.

## GPU API setup

See [`gpu_inference/README.md`](gpu_inference/README.md). The existing AIC GPU environment should be retained; do not reinstall its verified PyTorch/CUDA stack. The GPU API requires `INFERENCE_API_KEY` and exposes `/analyze-frame` and `/embed-text` for the Render application.

## Render environment variables

Set these in the Render web service:

- `GEMINI_API_KEY`: Google AI Studio key.
- `GEMINI_MODEL`: optional; defaults to `gemini-2.5-flash`.
- `DATABASE_URL`: Neon/PostgreSQL connection URL. It is normalized to the psycopg SQLAlchemy driver.
- `INFERENCE_API_URL`: the AIC VPS public HTTPS URL, e.g. `https://your-vps.aiccloud.online` (no trailing slash).
- `INFERENCE_API_KEY`: exactly the same secret configured on the AIC GPU inference service.
- `INFERENCE_TIMEOUT_SECONDS`: defaults to `180`.
- `FRAME_INTERVAL_SECONDS`: defaults to `1.0` (one sampled frame per second).
- `MAX_VIDEO_MB`: defaults to `250`.
- `MAX_FRAMES`: defaults to `3000`.
- `CLIP_THRESHOLD`: defaults to `0.22`; CLIP similarity is not a probability.
- `APP_ENV`: `production`.

Do not commit `.env` or place secrets in frontend JavaScript. Set secrets in the Render dashboard.

## Local application setup

Python 3.11 recommended:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Configure PostgreSQL with pgvector and the environment variables above, then run:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open `/` for the dashboard, `/docs` for Swagger, `/health` for Render's health check, and `/api/health/inference` to inspect the GPU service connection.

## Video processing behaviour

- OpenCV decodes the uploaded video in the Render process.
- The default sampler sends one frame per second (`FRAME_INTERVAL_SECONDS=1.0`) to AIC.
- AIC performs YOLO-World detection, ByteTrack tracking, CLIP matching per detected crop, and a 512D CLIP embedding for the complete frame.
- Render applies the CLIP threshold and persists frame, detection, and event records. It evaluates the configured alert rules after the video.
- The AIC API serializes inference because Ultralytics tracking state is mutable. The initial deployment supports one active video-analysis stream at a time; a new stream ID resets tracker state.
- Tracker IDs are session-local and are not guaranteed real-world identities. CLIP scores are similarity scores, not calibrated probabilities. Human review is required for consequential alerts.

## API examples

```bash
curl -X POST https://YOUR_RENDER_URL/api/monitoring/config \\
  -H 'Content-Type: application/json' \\
  -d '{"instruction":"Track a blue sedan and alert if it appears more than twice"}'

curl -X POST https://YOUR_RENDER_URL/api/videos/analyze \\
  -F 'file=@sample.mp4'

curl https://YOUR_RENDER_URL/api/events?limit=50
curl -X POST https://YOUR_RENDER_URL/api/search \\
  -H 'Content-Type: application/json' \\
  -d '{"query":"blue sedan near gate","limit":10}'
```

## Render deployment

1. Create a Render Web Service from this repository using the Dockerfile.
2. Set the environment variables above; do not rely on the placeholder URL in `render.yaml`.
3. Use a persistent PostgreSQL provider such as Neon with the `vector` extension available (`CREATE EXTENSION IF NOT EXISTS vector`).
4. Deploy and check `/health` and `/api/health/inference`.
5. Configure a monitoring instruction in the dashboard, upload a short video, and verify processed frames, detections, events, and alerts.

Render's local filesystem is ephemeral. Videos are temporary and deleted after processing; all records are persisted in PostgreSQL. Keep model weights on the AIC GPU server, not on Render.

## Tests

```bash
pytest -q
```

Unit tests cover instruction parsing and similarity ranking without downloading GPU models. End-to-end tests require working Gemini, PostgreSQL/pgvector, the AIC GPU service, and a sample video.
