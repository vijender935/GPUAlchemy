# Modal GPU Agent

GPU compute on Modal + MCP for Grok:

- Image generation (Flux / diffusers stack)
- Arbitrary Python on GPU (sandboxed runner)
- **Google Drive smart crop** (YOLO Pose) – AI_Input → AI_Output

**Modal app:** `gpu-agent` · **Repo:** `vijender935/GPUAlchemy` · Full map: [DEPLOYMENT.md](DEPLOYMENT.md).

## One-time setup

### 1. Modal token (GitHub Actions deploy)

Repo → Settings → Secrets → Actions:

- `MODAL_TOKEN_ID`
- `MODAL_TOKEN_SECRET`

### 2. Google Drive secret (on Modal dashboard)

Modal → Secrets → create or update **`google-drive`** with:

| Key | Value |
|-----|--------|
| `GOOGLE_OAUTH_TOKEN_JSON` | Full contents of the user's OAuth `token.json` (preferred for My Drive) |
| `INPUT_FOLDER_ID` | Drive folder ID for input |
| `OUTPUT_FOLDER_ID` | Drive folder ID for output |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | Optional service-account JSON fallback |
| `DRIVE_ID` | Optional Shared Drive ID |

For the current `AI_Input` and `AI_Output` folders in My Drive, use `GOOGLE_OAUTH_TOKEN_JSON`. The application prefers OAuth user credentials when this key is present, so output files use the user's Drive quota. Keep the JSON only in the Modal secret; never commit it to GitHub. Shared Drive mode remains supported through the service account plus `DRIVE_ID`.

### 3. Endpoint auth secret

Modal secret **`modal-endpoint-auth`** with key `MODAL_ENDPOINT_TOKEN`. All HTTP endpoints require `Authorization: Bearer <token>`.

### 4. Deploy

Push to `main` → GitHub Actions runs `modal deploy app.py`.

Or manually: `modal deploy app.py`

## Endpoints (after deploy)

Under app **`gpu-agent`** (exact hostnames appear in the Modal dashboard after deploy):

- generate-image
- check-gpu
- run-python-sandbox
- service-health
- process-drive / process-drive-async / process-drive-status

The unrestricted code path was replaced by an isolated sandbox endpoint. Prefer preinstalled packages, bounded timeouts/output, and authenticated access only. The authenticated service-health endpoint checks configuration and Drive OAuth health without exposing secret values.

## MCP (Render)

See `mcp-server/README.md`. The Render service requires `MCP_GATEWAY_TOKEN`; configure the connector with the same bearer token. The unauthenticated health check is available at `/health`.

## Test from Grok

- "Check if GPU is working"
- "Generate an image of a cyberpunk city"
- "Run Python: check torch CUDA availability"
- "Start Drive processing and return a job ID"
- "Check Drive job status: <job ID>"
- "Process images from Drive" / "Run smart crop on AI_Input"

For large Drive batches, use the asynchronous start/status tools rather than holding one HTTP request open. Each endpoint response includes a request ID for log correlation. Before merging a production change, run a staging smoke test in this order: service health, wrong-token rejection, GPU health, small image generation, sandbox CPU/GPU execution, then one-image Drive processing.
