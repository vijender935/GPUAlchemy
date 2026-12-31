# GPUAlchemy

GPU image generation (`FLUX.2-klein-4B`) and Google Drive smart-crop processing (`YOLOv8n-pose`) with a native Modal MCP gateway.

**Modal app:** `GPUAlchemy` · [DEPLOYMENT.md](DEPLOYMENT.md) · [SECURITY.md](SECURITY.md)

`app.py` holds the Modal functions and the REST/MCP entry points. Auth, cropping, Drive I/O, validation, and limits live in the `gpualchemy/` package.

## Project structure

```
GPUAlchemy/
├── app.py                         # Modal app, REST endpoints, FastMCP gateway
├── gpualchemy/
│   ├── __init__.py
│   ├── auth.py                    # REST Bearer checks and MCP path-token middleware
│   ├── config.py                  # Prompt, image, Drive, and timeout limits
│   ├── crop.py                    # YOLOv8n-pose smart crop
│   ├── drive.py                   # Google Drive list, download, and upload
│   └── validation.py              # Shared request and image checks
├── scripts/staging_smoke_test.py  # Manual check against deployed endpoints
├── tests/test_app_mcp.py
├── DEPLOYMENT.md
├── SECURITY.md
└── README.md
```

## Active Endpoints & MCP Gateway

- `mcp_web` (`@modal.asgi_app()`) — Native FastMCP server at `https://vijender935--gpualchemy-mcp-web.modal.run/mcp/<MCP_PATH_TOKEN>` exposing:
  - `generate_image` — FLUX.2-klein-4B image generation on A10G GPU. A successful PNG is queued to `save_generated_image`, which uploads it to `OUTPUT_FOLDER_ID` when that key is set.
  - `start_drive_processing` — Queue async YOLO Pose smart-crop batch on T4 GPU
  - `get_drive_processing_status` — Poll queued Drive processing job status
  - Unauthenticated health check at `/health`
- `generate_image_endpoint` (`POST`) — Direct Bearer-authenticated REST endpoint for FLUX.2-klein-4B. Returns PNG bytes and queues the same Drive upload.
- `process_drive_async_endpoint` (`POST`) — Direct REST endpoint to queue Drive smart-crop jobs
- `process_drive_status_endpoint` (`GET`) — Direct REST endpoint to check Drive job status
- `service_health_endpoint` (`GET`) — Verify `MODAL_ENDPOINT_TOKEN`, `INPUT_FOLDER_ID` / `OUTPUT_FOLDER_ID`, and Google Drive connectivity

Drive processing downloads images from `INPUT_FOLDER_ID`, smart-crops with YOLOv8n-pose, and uploads results to `OUTPUT_FOLDER_ID`. Default crop size is `1080x2340`. Existing output names are skipped unless `force_reprocess` is true.

Python sandbox execution is handled by [`vijender935/PySandbox`](https://github.com/vijender935/PySandbox). Multimodal image search is handled by [`vijender935/OmniRecall`](https://github.com/vijender935/OmniRecall): it reads captions from an input JSONL and uses SigLIP + MiniLM embeddings with Qdrant on Modal.

## Secrets and environment variables

GitHub Actions deploy secrets: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`.

Modal secrets:

| Secret | Keys |
|--------|------|
| `huggingface` | `HF_TOKEN` (required). `HUGGING_FACE_HUB_TOKEN` is accepted as a fallback. |
| `modal-endpoint-auth` | `MODAL_ENDPOINT_TOKEN`, `MCP_PATH_TOKEN` (both required) |
| `google-drive` | `INPUT_FOLDER_ID`, `OUTPUT_FOLDER_ID`, and Drive credentials: `GOOGLE_OAUTH_TOKEN_JSON` (preferred) or `GOOGLE_SERVICE_ACCOUNT_JSON`. Optional: `DRIVE_ID` for a Shared Drive. |

`INPUT_FOLDER_ID` and `OUTPUT_FOLDER_ID` are required for Drive crop jobs and for a healthy `service_health_endpoint`. Generated-image upload skips Drive when `OUTPUT_FOLDER_ID` is unset.

Optional runtime override: `YOLO_MODEL_PATH` (default `/models/yolov8n-pose.pt` on the `gpu-agent-models` volume).

## Deploy

```bash
modal deploy app.py
```

Pushes to `main` also deploy through `.github/workflows/deploy.yml` after tests and lint.

Manual staging check:

```bash
MODAL_ENDPOINT_TOKEN=... \
IMAGE_ENDPOINT=https://... \
HEALTH_ENDPOINT=https://... \
python scripts/staging_smoke_test.py
```

`HEALTH_ENDPOINT` and `ASYNC_PROCESS_ENDPOINT` are optional. `IMAGE_ENDPOINT` is required.
