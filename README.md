# GPUAlchemy

GPU image generation (FLUX.2-klein-4B) and Google Drive smart-crop processing on Modal + MCP.

**Modal app:** `GPUAlchemy` (same as repo name) · [DEPLOYMENT.md](DEPLOYMENT.md)

## Active Endpoints

- `generate_image_endpoint` (`POST`) — FLUX.2-klein-4B image generation on A10G GPU (with optional Google Drive output upload)
- `process_drive_async_endpoint` (`POST`) — Queue YOLO Pose smart-crop batch jobs on T4 GPU
- `process_drive_status_endpoint` (`GET`) — Poll async Drive processing job status
- `service_health_endpoint` (`GET`) — Verify endpoint authentication and Google Drive configuration

*(General-purpose Python sandbox execution is handled by `vijender935/PySandbox`, and Qwen RAG captioning is handled by `vijender935/OmniRecall`.)*

## Deploy

```bash
modal deploy app.py
```

Repo secrets: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`. Modal secrets: `google-drive`, `modal-endpoint-auth`, `huggingface`.
