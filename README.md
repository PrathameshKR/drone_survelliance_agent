# Natural Language Driven Open-Vocabulary Surveillance Agent

A practical starter implementation using:
- FastAPI
- YOLO-World (Ultralytics)
- CLIP (Hugging Face Transformers)
- Gemini API (`google-genai`)
- PostgreSQL + pgvector
- OpenCV
- Render deployment

## What it does

1. Accepts a natural-language monitoring instruction, e.g. `Track a blue sedan`.
2. Uses Gemini to convert it into a validated monitoring configuration.
3. Configures YOLO-World with open-vocabulary object labels.
4. Runs CLIP on detected image crops to score the requested description.
5. Tracks detections with ByteTrack.
6. Stores frame records, detections, events, alerts, and CLIP embeddings in PostgreSQL.
7. Supports exact and semantic frame search, plus Gemini-assisted questions over retrieved events.

This is a prototype, not a certified security system. CLIP scores are similarity scores, not probabilities. Colour/model descriptions can be unreliable under poor lighting, occlusion, compression, or unusual camera angles. Human review is required for consequential alerts.

## Architecture

`Browser -> FastAPI -> Gemini instruction parser -> YOLO-World -> CLIP crop matcher -> ByteTrack -> PostgreSQL/pgvector`

Video analysis runs in the API process in this starter. For production, move it to a separate GPU worker and submit jobs through a queue. Do not deploy heavy model inference on a small CPU-only Render web service.

## Local setup

Python 3.10 or 3.11 recommended. PyTorch installation depends on your CUDA/CPU environment. Install the appropriate PyTorch build first from https://pytorch.org/get-started/locally/.

```bash
git clone <your-repository>
cd nl_open_vocab_surveillance
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:
- `GEMINI_API_KEY`: Google AI Studio API key
- `DATABASE_URL`: PostgreSQL URL. For local development, use a PostgreSQL instance with pgvector.
- `YOLO_WORLD_WEIGHTS`: defaults to `yolov8s-worldv2.pt`

Start PostgreSQL with pgvector. Example Docker command:

```bash
docker run --name surveillance-db \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=surveillance \
  -p 5432:5432 -d pgvector/pgvector:pg16
```

Set:
`DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/surveillance`

Run API:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 for the dashboard and http://localhost:8000/docs for Swagger.

## Use

1. In the dashboard, enter an instruction such as `Track a blue sedan`.
2. Click **Save monitoring instruction**.
3. Upload an MP4/MOV video and click **Analyze video**.
4. View detections, events, and alerts.
5. Search frames using text, e.g. `blue sedan near gate`.
6. Ask a question, e.g. `How many times did the blue sedan appear?`

API examples:

```bash
curl -X POST http://localhost:8000/api/monitoring/config \
  -H "Content-Type: application/json" \
  -d '{"instruction":"Track a blue sedan and alert if it appears more than twice"}'

curl -X POST http://localhost:8000/api/videos/analyze \
  -F "file=@sample.mp4"

curl "http://localhost:8000/api/events?limit=50"
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query":"blue sedan","limit":10}'
```

## Important implementation details

- Gemini extracts object category, candidate detector labels, CLIP text candidates, action, and simple alert conditions. The API validates the result with Pydantic and adds safe defaults.
- YOLO-World is configured with `set_classes()` for each monitoring configuration.
- CLIP scores each detected crop against candidate text descriptions. The requested description is included as a candidate.
- ByteTrack IDs are frame-local/track-session IDs, not guaranteed real-world identities. A new video analysis resets tracking.
- PostgreSQL stores 512-dimensional CLIP embeddings using pgvector. Semantic search uses cosine distance.
- The initial implementation analyses sampled frames (`FRAME_STRIDE`) to control runtime. Set `FRAME_STRIDE=1` to inspect every frame.
- Upload size and video duration should be limited in a real deployment.
- The starter's repeated-appearance alert is based on distinct tracker IDs within the analyzed video. For reliable vehicle re-identification across long gaps/camera changes, add a dedicated ReID model and validation.

## Render deployment

Render's filesystem is ephemeral by default. This app stores durable records in Render PostgreSQL; uploaded videos are temporary and deleted after processing.

1. Push this folder to a GitHub repository.
2. Create a Render PostgreSQL database with pgvector enabled. Confirm `CREATE EXTENSION vector;` is permitted.
3. Create a Render **Web Service** from the repository.
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
6. Add environment variables:
   - `GEMINI_API_KEY`
   - `DATABASE_URL` (Render's internal database URL, converted to `postgresql+psycopg://...`)
   - `APP_ENV=production`
   - `FRAME_STRIDE=5` initially
7. Deploy. Open `/health` and then `/`.

### GPU deployment warning

Render web services should not be assumed to have GPU access. Recommended split:
- Render: FastAPI + dashboard + PostgreSQL.
- GPU host/worker: YOLO-World + CLIP inference.
- Queue: Redis/Render Key Value or a managed queue.

For a two-day assignment prototype, run inference locally on a CUDA machine and deploy the app only if the selected Render instance can support your chosen inference workload. Do not expose an unauthenticated public surveillance endpoint for real property footage.

## Tests

```bash
pytest -q
```

Unit tests cover instruction normalization and CLIP similarity ranking without loading large models. End-to-end tests require API keys, PostgreSQL/pgvector, model weights, and a sample video.
