# GPUAlchemy

GPUAlchemy is a Modal app named `GPUAlchemy`. It generates images with `Tongyi-MAI/Z-Image-Turbo` and smart-crops Google Drive images with YOLOv8n-pose. Callers use a native FastMCP gateway or authenticated REST endpoints.

`app.py` defines the Modal functions, REST endpoints, and MCP tools. Auth, Drive I/O, cropping, validation, sizing, and limits live in `gpualchemy/`.

## Features

- Z-Image-Turbo image generation on an A10G GPU. Defaults: `1024x1024`, 9 inference steps, guidance scale `0.0`. The model card uses 9 scheduler steps, which is 8 DiT forwards. Output is PNG.
- Custom sizes such as `1080x2340` and `944x2048` are accepted. The worker rounds each side up to a multiple of 16 for the model, then cover-resizes and center-crops so the returned PNG matches the requested width and height exactly.
- Optional upload of each generated PNG to Google Drive folder `OUTPUT_FOLDER_ID` through the CPU function `save_generated_image`.
- Google Drive batch smart-crop on a T4 GPU. Images are read from `INPUT_FOLDER_ID`, cropped with YOLOv8n-pose, and written to `OUTPUT_FOLDER_ID`. Default crop size is `1080x2340`.
- Existing output filenames are skipped unless `force_reprocess` is true. Output names are `{stem}_{file_id}_{width}x{height}{ext}`.
- Bearer-token REST endpoints and an MCP gateway authenticated with `MCP_PATH_TOKEN`.
- Input checks for prompt length, image dimensions, pixel counts, inference steps, and guidance scale.
- Generation uses the model's default pipeline. The previous FLUX.2-klein-4B worker also ran without a safety checker.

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
│   ├── sizing.py
│   └── validation.py
├── scripts/staging_smoke_test.py
├── tests/test_app_mcp.py
├── tests/test_sizing.py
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
| `gpualchemy/config.py` | Prompt, image, Drive, model, and timeout limits |
| `gpualchemy/crop.py` | YOLOv8n-pose smart crop |
| `gpualchemy/drive.py` | Google Drive auth, listing, download, and upload |
| `gpualchemy/sizing.py` | Round generation size to a multiple of 16 and fit the PNG to the requested size |
| `gpualchemy/validation.py` | Shared request and image checks |
| `scripts/staging_smoke_test.py` | Manual check against deployed endpoints |
| `tests/test_app_mcp.py` | Unit tests for validation, MCP auth, and MCP tools |
| `tests/test_sizing.py` | Unit tests for generation-size rounding and exact output dimensions |

## Modal functions

| Name | Kind | Resources | Secrets |
|------|------|-----------|---------|
| `ImageGenerator` | class, GPU worker | A10G, 32 GiB RAM, volume `gpu-agent-models` at `/models` | `huggingface` |
| `save_generated_image` | function | CPU | `google-drive` |
| `process_drive_images` | function, GPU worker | T4, volume `gpu-agent-models` at `/models` | `google-drive` |
| `generate_image_endpoint` | `POST` web endpoint | CPU | `modal-endpoint-auth` |
| `process_drive_async_endpoint` | `POST` web endpoint | CPU | `google-drive`, `modal-endpoint-auth` |
| `process_drive_status_endpoint` | `GET` web endpoint | CPU | `modal-endpoint-auth` |
| `service_health_endpoint` | `GET` web endpoint | CPU | `google-drive`, `modal-endpoint-auth` |
| `mcp_web` | ASGI app | CPU | `modal-endpoint-auth` |

The Modal image uses Python 3.11, installs the packages listed in `app.py`, and adds the local `gpualchemy` package. Model weights are cached on the `gpu-agent-models` volume through `HF_HOME=/models`.

## REST endpoints

All REST endpoints require `Authorization: Bearer <MODAL_ENDPOINT_TOKEN>`. Exact hostnames appear in the Modal dashboard after deploy.

### `generate_image_endpoint` (`POST`)

JSON body:

| Field | Default | Notes |
|-------|---------|-------|
| `prompt` | `"a beautiful landscape"` | Non-empty, at most 2000 characters |
| `width` | `1024` | Integer, 256–4096. Any integer in range is accepted. |
| `height` | `1024` | Integer, 256–4096. Any integer in range is accepted. |
| `num_inference_steps` | `9` | Integer, 1–20. Model card default is 9 steps / 8 DiT forwards. |
| `guidance_scale` | `0.0` | Number, 0–10. Turbo should stay at `0.0`. |
| `seed` | omitted | Optional integer |

Returns PNG bytes and `X-Request-ID`. The PNG width and height match the requested values. After a successful generation it queues `save_generated_image`.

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
| `generate_image` | Generate a PNG with Z-Image-Turbo. Same fields as the REST image endpoint. Defaults are 9 steps and guidance `0.0`. Queues Drive upload of the PNG. |
| `start_drive_processing` | Queue a Drive smart-crop job. Same fields and defaults as the async Drive REST endpoint. Returns JSON with `status` and `job_id`. |
| `get_drive_processing_status` | Return JSON status for a queued Drive job: `running`, `succeeded`, `failed`, or `not_found`. |

## Secrets and environment variables

No new Modal secrets are required. Existing secret names stay the same.

### GitHub Actions

| Name | Required | Purpose |
|------|----------|---------|
| `MODAL_TOKEN_ID` | yes, for CI deploy | Modal CLI auth |
| `MODAL_TOKEN_SECRET` | yes, for CI deploy | Modal CLI auth |

### Modal secret `huggingface`

Attached to `ImageGenerator`.

| Key | Required | Purpose |
|-----|----------|---------|
| `HF_TOKEN` | recommended | Hugging Face token. `Tongyi-MAI/Z-Image-Turbo` is public, so generation can start without it, but a token avoids Hub rate limits on cold start. |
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
| `HF_HOME` | `/models` | Hugging Face cache directory on the Modal volume |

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
| Generation width/height | 256–4096, at most 8,388,608 pixels. Sides are rounded up to a multiple of 16 for the model, then the PNG is fitted to the exact request. |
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

## Size handling

Z-Image-Turbo requires width and height to be multiples of 16. Requests such as `1080x2340` are generated at `1088x2352`, then cover-resized and center-cropped to `1080x2340`.

The previous worker passed caller sizes straight through to FLUX.2-klein-4B and saved the pipeline PNG unchanged. That worker enabled VAE tiling. FLUX.2 latents are 2×2 packed, so a tiled decode can emit half-size images. That matches a `944x2048` request coming back as `472x1024`. The new worker logs a warning if the pipeline size is unexpected and always fits the PNG to the requested size.

`generate_image` returns the generated frame at the requested size. Full-body framing depends on the prompt and the requested aspect ratio. A tall request such as `1080x2340` gives the model a phone-wallpaper canvas, which keeps feet in frame more reliably than a square or half-size image. Drive smart-crop is a separate job and is unchanged.

## Speed

On an A10G, expect roughly 8–20 seconds per `1024x1024` image after the container is warm. Tall sizes such as `1080x2340` take longer. The first cold start downloads Z-Image-Turbo, the Qwen3 text encoder, and the VAE into `/models`; later starts reuse that volume cache.

## Deploy

Install the Modal CLI and authenticate, then from the repo root:

```bash
pip install -r requirements.txt
modal deploy app.py
```

`requirements.txt` installs `fastmcp`, `fastapi[standard]`, and `modal`. The Modal image installs the ML, Drive, and MCP packages listed in `app.py`, including `diffusers==0.44.0` for `ZImagePipeline`.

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
