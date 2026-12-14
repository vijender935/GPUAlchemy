# GPUAlchemy

GPU image generation (`FLUX.2-klein-4B`) and Google Drive smart-crop processing (`YOLOv8n-pose`) with a native Modal MCP gateway (no Render required).

**Modal app:** `GPUAlchemy` · [DEPLOYMENT.md](DEPLOYMENT.md)

## Active Endpoints & MCP Gateway

- `mcp_web` (`@modal.asgi_app()`) — Native FastMCP server at `https://vijender935--gpualchemy-mcp-web.modal.run/mcp/<MCP_PATH_TOKEN>` exposing:
  - `generate_image` — FLUX.2-klein-4B image generation on A10G GPU
  - `start_drive_processing` — Queue async YOLO Pose smart-crop batch on T4 GPU
  - `get_drive_processing_status` — Poll queued Drive processing job status
- `generate_image_endpoint` (`POST`) — Direct Bearer-authenticated REST endpoint for FLUX.2-klein-4B
- `process_drive_async_endpoint` (`POST`) — Direct REST endpoint to queue Drive smart-crop jobs
- `process_drive_status_endpoint` (`GET`) — Direct REST endpoint to check Drive job status
- `service_health_endpoint` (`GET`) — Verify auth and Google Drive connectivity

*(Python sandbox execution is handled by `vijender935/PySandbox`, and Qwen RAG captioning is handled by `vijender935/OmniRecall`.)*

## Deploy

```bash
modal deploy app.py
```

Repo secrets: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`.  
Modal secrets: `google-drive`, `modal-endpoint-auth` (`MODAL_ENDPOINT_TOKEN`, `MCP_PATH_TOKEN`), `huggingface` (`HF_TOKEN`).
