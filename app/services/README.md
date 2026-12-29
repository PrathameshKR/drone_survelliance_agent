Service modules:
- `gemini_service.py`: natural-language instruction parsing into a Pydantic monitoring config.
- `inference_client.py`: authenticated HTTP client for AIC GPU frame analysis and CLIP text embeddings.
- `video_pipeline.py`: OpenCV decoding, one-frame-per-second sampling, remote GPU inference, persistence, and basic alert generation.
- `query_service.py`: pgvector semantic search using GPU-generated CLIP text embeddings, plus Gemini Q&A over retrieved events.

YOLO-World, ByteTrack, and CLIP model code lives in `gpu_inference/` and runs only on the AIC GPU server.
