# Deployment map — GPUAlchemy → Modal

## Canonical mapping

| Item | Value |
|------|--------|
| **GitHub repo** | `vijender935/GPUAlchemy` |
| **Modal app name** | `gpu-agent` |
| **Entry file** | `app.py` |
| **Deploy command** | `modal deploy app.py` |
| **CI** | `.github/workflows/deploy.yml` (quality on PR/push; deploy on `main` push + workflow_dispatch) |

This is the **only** Modal app owned by this repo. Do not deploy other app names from here.

## Secrets (Modal dashboard)

| Secret name | Keys / notes | Used by |
|-------------|--------------|--------|
| `google-drive` | `GOOGLE_OAUTH_TOKEN_JSON` (preferred), optional `GOOGLE_SERVICE_ACCOUNT_JSON`, `INPUT_FOLDER_ID`, `OUTPUT_FOLDER_ID`, `DRIVE_ID` | Drive crop / process endpoints |
| `modal-endpoint-auth` | `MODAL_ENDPOINT_TOKEN` | All HTTP endpoints (`Authorization: Bearer ...`) |
| Volume | `gpu-agent-models` | Model cache |

## GitHub Actions secrets

| Name | Purpose |
|------|--------|
| `MODAL_TOKEN_ID` | Modal CLI auth |
| `MODAL_TOKEN_SECRET` | Modal CLI auth |

## Main endpoints (after deploy)

Names follow Modal’s `…-<function>-endpoint.modal.run` pattern under app `gpu-agent`, for example:

- generate-image
- check-gpu
- run-python-sandbox (CPU/GPU variants as defined in `app.py`)
- process-drive / process-drive-async / process-drive-status
- service-health

All require `Authorization: Bearer <MODAL_ENDPOINT_TOKEN>`.

## MCP gateway

See `mcp-server/README.md` (often hosted on Render). Gateway must use the same `MODAL_ENDPOINT_TOKEN`.

## Related Modal apps (other repos — do not deploy from here)

| Modal app | Repo | Status |
|-----------|------|--------|
| `dynamic-python-mcp` | `vijender935/PySandbox` | DEPLOYED |
| `multimodal-rag-search` | `vijender935/OmniRecall` | DEPLOYED |
| `rag-search-mcp` | legacy OmniRecall name | **STOPPED** — do not use |
