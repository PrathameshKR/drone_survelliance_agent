"""HTTP client for the AIC-hosted YOLO-World + CLIP inference service."""

from __future__ import annotations

from typing import Any
import json

import httpx

from app.config import settings


class InferenceServiceError(RuntimeError):
    """Raised when the remote GPU inference service cannot process a request."""


class InferenceClient:
    def __init__(self) -> None:
        self.base_url = settings.inference_api_url.rstrip("/")
        self.api_key = settings.inference_api_key
        self.timeout = httpx.Timeout(settings.inference_timeout_seconds, connect=15.0)
        self._client = httpx.Client(timeout=self.timeout, follow_redirects=True)

    def _ensure_configured(self) -> None:
        if not self.base_url:
            raise InferenceServiceError("INFERENCE_API_URL is not configured on Render.")
        if not self.api_key:
            raise InferenceServiceError("INFERENCE_API_KEY is not configured on Render.")

    def _headers(self) -> dict[str, str]:
        self._ensure_configured()
        return {"X-API-Key": self.api_key}

    def _json_request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._client.request(
                method, f"{self.base_url}{path}", headers=self._headers(), **kwargs
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise InferenceServiceError("GPU inference service returned a non-object JSON response.")
            return payload
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:1000]
            raise InferenceServiceError(
                f"GPU inference service returned HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except httpx.RequestError as exc:
            raise InferenceServiceError(f"Could not reach GPU inference service: {exc}") from exc

    def analyze_frame(
        self,
        image_bytes: bytes,
        *,
        stream_id: str,
        classes: list[str],
        clip_descriptions: list[str],
    ) -> dict[str, Any]:
        if not image_bytes:
            raise ValueError("Cannot submit an empty frame to the GPU service.")
        files = {"file": ("frame.jpg", image_bytes, "image/jpeg")}
        data = {
            "stream_id": stream_id,
            "classes": ",".join(classes),
            "clip_descriptions": json.dumps(clip_descriptions),
        }
        result = self._json_request("POST", "/analyze-frame", files=files, data=data)
        required = {"detections", "frame_embedding", "image_width", "image_height"}
        missing = required.difference(result)
        if missing:
            raise InferenceServiceError(
                f"GPU response is missing required fields: {', '.join(sorted(missing))}"
            )
        if len(result["frame_embedding"]) != 512:
            raise InferenceServiceError("GPU returned an unexpected frame embedding dimension (expected 512).")
        return result

    def embed_text(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Search text cannot be empty.")
        result = self._json_request("POST", "/embed-text", json={"text": text})
        embedding = result.get("embedding")
        if not isinstance(embedding, list) or len(embedding) != 512:
            raise InferenceServiceError("GPU returned an invalid text embedding (expected 512 values).")
        return [float(value) for value in embedding]

    def health(self) -> dict[str, Any]:
        if not self.base_url:
            return {"status": "not_configured"}
        try:
            response = self._client.get(f"{self.base_url}/health", timeout=10.0)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            return {"status": "unavailable", "detail": str(exc)}


inference = InferenceClient()
