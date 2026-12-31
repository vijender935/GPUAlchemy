# Deployment map — GPUAlchemy → Modal

| Item | Value |
|------|--------|
| **GitHub repo** | `vijender935/GPUAlchemy` |
| **Modal app name** | `GPUAlchemy` |
| **Entry file** | `app.py` (packages `gpualchemy/` via `add_local_python_source`) |
| **Deploy** | `modal deploy app.py` |
| **CI** | `.github/workflows/deploy.yml` (tests and lint on PR/push; deploy on `main` push and `workflow_dispatch`) |
| **Native MCP Gateway** | `mcp_web` → `https://vijender935--gpualchemy-mcp-web.modal.run/mcp/<MCP_PATH_TOKEN>` |
| **MCP health** | `/health` on the same host (no token) |
| **Direct Web Endpoints** | `generate_image_endpoint`, `process_drive_async_endpoint`, `process_drive_status_endpoint`, `service_health_endpoint` |
| **GPU workers** | `ImageGenerator` (`A10G`), `process_drive_images` (`T4`) |
| **CPU worker** | `save_generated_image` (Drive upload of generated PNGs) |
| **Volume** | `gpu-agent-models` mounted at `/models` |

## Code layout

| Path | Role |
|------|------|
| `app.py` | Modal functions, REST endpoints, FastMCP tools |
| `gpualchemy/auth.py` | `MODAL_ENDPOINT_TOKEN` Bearer checks and `MCP_PATH_TOKEN` middleware |
| `gpualchemy/crop.py` | YOLOv8n-pose smart crop |
| `gpualchemy/drive.py` | Google Drive auth, listing, download, upload |
| `gpualchemy/validation.py` | Prompt, dimension, Drive-request, and image checks |
| `gpualchemy/config.py` | Shared limits |

## Secrets (Modal dashboard)

| Secret name | Keys | Used by |
|-------------|------|---------|
| `huggingface` | `HF_TOKEN` required. `HUGGING_FACE_HUB_TOKEN` accepted as a fallback. | `ImageGenerator` |
| `modal-endpoint-auth` | `MODAL_ENDPOINT_TOKEN`, `MCP_PATH_TOKEN` | REST endpoints and `mcp_web` |
| `google-drive` | `INPUT_FOLDER_ID`, `OUTPUT_FOLDER_ID`, `GOOGLE_OAUTH_TOKEN_JSON` (preferred) or `GOOGLE_SERVICE_ACCOUNT_JSON`. Optional: `DRIVE_ID`. | `process_drive_images`, `save_generated_image`, `service_health_endpoint`, `process_drive_async_endpoint` |

`process_drive_images` reads `INPUT_FOLDER_ID` and `OUTPUT_FOLDER_ID` from the environment and fails if either is missing. `save_generated_image` uploads to `OUTPUT_FOLDER_ID` and skips the upload when that key is unset. `gpualchemy/drive.py` uses OAuth user credentials when `GOOGLE_OAUTH_TOKEN_JSON` is present, otherwise `GOOGLE_SERVICE_ACCOUNT_JSON`. `DRIVE_ID` scopes listing to a Shared Drive.

Optional: `YOLO_MODEL_PATH` (default `/models/yolov8n-pose.pt`).

## GitHub Actions secrets

| Name | Purpose |
|------|---------|
| `MODAL_TOKEN_ID` | Modal CLI auth |
| `MODAL_TOKEN_SECRET` | Modal CLI auth |

## Staging smoke test

`scripts/staging_smoke_test.py` requires `MODAL_ENDPOINT_TOKEN` and `IMAGE_ENDPOINT`. `HEALTH_ENDPOINT` and `ASYNC_PROCESS_ENDPOINT` are optional.

## Related apps

| Repo | Role |
|------|------|
| `vijender935/PySandbox` | Python sandbox execution (`run_python`) |
| `vijender935/OmniRecall` | Multimodal image search on Modal: captions come from an input JSONL; embeddings use SigLIP + MiniLM; vectors live in Qdrant |
