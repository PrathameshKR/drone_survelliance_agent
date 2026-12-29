# Apply this integration patch

This archive is an overlay patch for the inspected `main` branch of `PrathameshKR/drone_survelliance_agent`. It does not contain a full clone of the repository and it has not been pushed to GitHub.

1. Clone the repository and create a feature branch:

   ```bash
   git clone https://github.com/PrathameshKR/drone_survelliance_agent.git
   cd drone_survelliance_agent
   git checkout -b gpu-inference-integration
   ```

2. Extract this archive into the repository root, preserving directories and allowing the included files to overwrite their existing counterparts.
3. Delete the obsolete local inference implementation:

   ```bash
   git rm app/services/vision_service.py
   ```

4. Review `.env.example`, `render.yaml`, and `gpu_inference/README.md`. Set secrets only in the service dashboards, never in Git.
5. Install and run local checks:

   ```bash
   pip install -r requirements.txt
   python -m compileall -q app gpu_inference
   pytest -q
   ```

6. Commit and push the feature branch, then open a pull request to `main`.

The AIC GPU source of truth is `gpu_inference/app.py`. Copy it to `~/surveillance-inference/app.py` on the existing GPU instance after the PR is reviewed/applied. Keep the existing AIC `.env`, virtual environment, YOLO weights, and VPS SSH tunnel. Restart Uvicorn only after the new Render-side and GPU-side files are ready to deploy together.

## Important deployment order

1. Apply and review this patch locally; do not merge it straight to `main` without testing.
2. Update the GPU `app.py` and verify `GET /health`, `POST /analyze-frame`, and `POST /embed-text` through the VPS HTTPS URL.
3. Deploy the Render application with `INFERENCE_API_URL` and the same `INFERENCE_API_KEY`.
4. Test the dashboard with a short video and confirm frame/detection/event rows in PostgreSQL.

The current GPU API serializes model inference and supports one active video stream at a time. This is appropriate for the initial prototype, not a multi-tenant production workload.
