# GPUAlchemy

GPUAlchemy is a Modal app named `GPUAlchemy`. It generates images with `black-forest-labs/FLUX.2-klein-4B` and smart-crops Google Drive images with YOLOv8n-pose. Callers use a native FastMCP gateway or authenticated REST endpoints.

`app.py` defines the Modal functions, REST endpoints, and MCP tools. Auth, Drive I/O, cropping, validation, and limits live in `gpualchemy/`.

## Features

- FLUX.2-klein-4B image generation on an A10G GPU. Defaults: `1024x1024`, 4 inference steps, guidance scale `1.0`. Output is PNG.
- Optional upload of each generated PNG to Google Drive folder `OUTPUT_FOLDER_ID` through the CPU function `save_generated_image`.
- Google Drive batch smart-crop on a T4 GPU. Images are read from `INPUT_FOLDER_ID`, cropped with YOLOv8n-pose, and written to `OUTPUT_FOLDER_ID`. Default crop size is `1080x2340`.
- Existing output filenames are skipped unless `force_reprocess` is true. Output names are `{stem}_{file_id}_{width}x{height}{ext}`.
- Bearer-token REST endpoints and an MCP gateway authenticated with `MCP_PATH_TOKEN`.
- Input checks for prompt length, image dimensions, pixel counts, inference steps, and guidance scale.

## Project structure

```
GPUAlchemy/
├── app.py
├── gpualchemy/
│   ├── __init__.py
│   ├── auth.py
│   ├── config.py
│   ├── crop.py
│   ├── drive.py
│   └── validation.py
├── scripts/staging_smoke_test.py
├── tests/test_app_mcp.py
├── requirements.txt
├── requirements-dev.txt
├── ruff.toml
├── .github/workflows/deploy.yml
├── .github/dependabot.yml
└── README.md
```

| Path | Role |
|------|------|
| `app.py` | Modal app, REST endpoints, FastMCP tools |
| `gpualchemy/auth.py` | REST Bearer checks and MCP path-token middleware |
| `gpualchemy/config.py` | Prompt, image, Drive, and timeout limits |
| `gpualchemy/crop.py` | YOLOv8n-pose smart crop |
| `gpualchemy/drive.py` | Google Drive auth, listing, download, and upload |
| `gpualchemy/validation.py` | Shared request and image checks |
| `scripts/staging_smoke_test.py` | Manual check against deployed endpoints |
| `tests/test_app_mcp.py` | Unit tests for validation, MCP auth, and MCP tools |

## Modal functions

| Name | Kind | Resources | Secrets |
|------|------|-----------|---------|
| `ImageGenerator` | class, GPU worker | A10G, 24 GiB RAM, volume `gpu-agent-models` at `/models` | `huggingface` |
| `save_generated_image` | function | CPU | `google-drive` |
| `process_drive_images` | function, GPU worker | T4, volume `gpu-agent-models` at `/models` | `google-drive` |
| `generate_image_endpoint` | `POST` web endpoint | CPU | `modal-endpoint-auth` |
| `process_drive_async_endpoint` | `POST` web endpoint | CPU | `google-drive`, `modal-endpoint-auth` |
| `process_drive_status_endpoint` | `GET` web endpoint | CPU | `modal-endpoint-auth` |
| `service_health_endpoint` | `GET` web endpoint | CPU | `google-drive`, `modal-endpoint-auth` |
| `mcp_web` | ASGI app | CPU | `modal-endpoint-auth` |

The Modal image uses Python 3.11, installs the packages listed in `app.py`, and adds the local `gpualchemy` package.

## REST endpoints

All REST endpoints require `Authorization: Bearer <MODAL_ENDPOINT_TOKEN>`. Exact hostnames appear in the Modal dashboard after deploy.

### `generate_image_endpoint` (`POST`)

JSON body:

| Field | Default | Notes |
|-------|---------|-------|
| `prompt` | `"a beautiful landscape"` | Non-empty, at most 2000 characters |
| `width` | `1024` | Integer, 256–2048, multiple of 16 |
| `height` | `1024` | Integer, 256–2048, multiple of 16 |
| `num_inference_steps` | `4` | Integer, 1–20 |
| `guidance_scale` | `1.0` | Number, 0–10 |
| `seed` | omitted | Optional integer |

Returns PNG bytes and `X-Request-ID`. After a successful generation it queues `save_generated_image`.

### `process_drive_async_endpoint` (`POST`)

JSON body:

| Field | Default | Notes |
|-------|---------|-------|
| `target_w` | `1080` | Integer, 256–4096 |
| `target_h` | `2340` | Integer, 256–4096 |
| `file_id` | omitted | Optional Drive file id in the input folder |
| `force_reprocess` | `false` | Boolean |

Returns `{"status": "queued", "job_id": "<id>"}`.

### `process_drive_status_endpoint` (`GET`)

Query parameter `job_id` (required, at most 200 characters). Status values: `running`, `succeeded`, `failed`. Unknown or expired jobs return HTTP 404.

### `service_health_endpoint` (`GET`)

Checks that `MODAL_ENDPOINT_TOKEN` is set, that `INPUT_FOLDER_ID` and `OUTPUT_FOLDER_ID` are set, and that Drive credentials can call the Drive API. Returns HTTP 200 when healthy and HTTP 503 when degraded.

## MCP gateway

`mcp_web` serves FastMCP at `/mcp`. Authenticate with `/mcp/<MCP_PATH_TOKEN>` or `Authorization: Bearer <MCP_PATH_TOKEN>`. `GET /health` is unauthenticated and returns `{"status": "healthy", "service": "gpualchemy-mcp"}`.

The gateway printed by `modal run app.py` is:

```
https://vijender935--gpualchemy-mcp-web.modal.run/mcp/<MCP_PATH_TOKEN>
```

Rate limit: 1 request per second, burst capacity 5, global.

| Tool | Purpose |
|------|---------|
| `generate_image` | Generate a PNG with FLUX.2-klein-4B. Same fields and defaults as the REST image endpoint. Queues Drive upload of the PNG. |
| `start_drive_processing` | Queue a Drive smart-crop job. Same fields and defaults as the async Drive REST endpoint. Returns JSON with `status` and `job_id`. |
| `get_drive_processing_status` | Return JSON status for a queued Drive job: `running`, `succeeded`, `failed`, or `not_found`. |

## Secrets and environment variables

### GitHub Actions

| Name | Required | Purpose |
|------|----------|---------|
| `MODAL_TOKEN_ID` | yes, for CI deploy | Modal CLI auth |
| `MODAL_TOKEN_SECRET` | yes, for CI deploy | Modal CLI auth |

### Modal secret `huggingface`

Attached to `ImageGenerator`.

| Key | Required | Purpose |
|-----|----------|---------|
| `HF_TOKEN` | yes | Hugging Face token for `black-forest-labs/FLUX.2-klein-4B` |
| `HUGGING_FACE_HUB_TOKEN` | fallback | Used when `HF_TOKEN` is unset |

### Modal secret `modal-endpoint-auth`

Attached to every REST endpoint and to `mcp_web`.

| Key | Required | Purpose |
|-----|----------|---------|
| `MODAL_ENDPOINT_TOKEN` | yes | Bearer token for REST endpoints |
| `MCP_PATH_TOKEN` | yes | MCP path token or Bearer token |

### Modal secret `google-drive`

Attached to `save_generated_image`, `process_drive_images`, `process_drive_async_endpoint`, and `service_health_endpoint`.

| Key | Required | Purpose |
|-----|----------|---------|
| `INPUT_FOLDER_ID` | yes for Drive crop jobs and health | Source Drive folder |
| `OUTPUT_FOLDER_ID` | yes for Drive crop jobs and health | Destination Drive folder. Generated-image upload skips Drive when this key is unset. |
| `GOOGLE_OAUTH_TOKEN_JSON` | one credential key | Preferred Drive credentials (OAuth user token JSON) |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | required when OAuth JSON is absent | Service-account JSON fallback |
| `DRIVE_ID` | no | Shared Drive id for listing |

### Optional runtime

| Key | Default | Purpose |
|-----|---------|---------|
| `YOLO_MODEL_PATH` | `/models/yolov8n-pose.pt` | Local path for the YOLOv8n-pose weights |

### Staging smoke test

`scripts/staging_smoke_test.py` reads:

| Key | Required |
|-----|----------|
| `MODAL_ENDPOINT_TOKEN` | yes |
| `IMAGE_ENDPOINT` | yes |
| `HEALTH_ENDPOINT` | no |
| `ASYNC_PROCESS_ENDPOINT` | no |

## Limits

From `gpualchemy/config.py` and `gpualchemy/validation.py`:

| Limit | Value |
|-------|-------|
| Prompt length | 2000 characters |
| Generation width/height | 256–2048, multiple of 16, at most 16,000,000 pixels |
| Drive crop width/height | 256–4096 |
| Inference steps | 1–20 |
| Guidance scale | 0–10 |
| Input image bytes | 25 MiB |
| Input image side | 8192 px |
| Input image pixels | 36,000,000 |
| Generated PNG bytes | 20 MiB |
| Drive input folder files | 500 |
| Web timeout | 15 minutes |

Drive crop accepts `.jpg`, `.jpeg`, `.png`, and `.webp` output extensions. Other source names are written as `.jpg`.

## Deploy

Install the Modal CLI and authenticate, then from the repo root:

```bash
pip install -r requirements.txt
modal deploy app.py
```

`requirements.txt` installs `fastmcp`, `fastapi[standard]`, and `modal`. The Modal image installs the ML, Drive, and MCP packages listed in `app.py`.

GitHub Actions workflow `.github/workflows/deploy.yml`:

- On pull requests and pushes to `main`: install `requirements.txt` and `requirements-dev.txt`, compile `app.py` and `scripts/staging_smoke_test.py`, run `pytest -q tests`, run `ruff check app.py tests scripts`.
- On push to `main` and `workflow_dispatch` on `main`: after tests pass, run `modal deploy app.py` with `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.

Local tests:

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q tests
ruff check app.py tests scripts
```

Manual staging check after deploy:

```bash
MODAL_ENDPOINT_TOKEN=... \
IMAGE_ENDPOINT=https://... \
HEALTH_ENDPOINT=https://... \
python scripts/staging_smoke_test.py
```
