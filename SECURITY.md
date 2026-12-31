# Security Policy

## Supported deployment posture

The direct Modal REST endpoints require a bearer token (`MODAL_ENDPOINT_TOKEN`) stored in the Modal secret `modal-endpoint-auth`. The native Modal FastMCP gateway (`mcp_web`) authenticates connectors using `MCP_PATH_TOKEN` (stored in the same `modal-endpoint-auth` secret) via `/mcp/<MCP_PATH_TOKEN>` or a `Bearer` header. The MCP `/health` route is unauthenticated and returns only a service status payload. Do not place either token in source control, logs, or issue comments.

Google Drive access uses the Modal secret `google-drive`. Required keys:

- `INPUT_FOLDER_ID` and `OUTPUT_FOLDER_ID` for Drive crop jobs and the health check
- Drive credentials: `GOOGLE_OAUTH_TOKEN_JSON` (preferred for My Drive folders) or `GOOGLE_SERVICE_ACCOUNT_JSON` (supported for Shared Drives)

Optional key: `DRIVE_ID` for Shared Drive listing. Never commit `token.json`, service-account JSON, or client secrets.

Hugging Face tokens for model downloads must remain in the Modal secret `huggingface`. `ImageGenerator` reads `HF_TOKEN`, or `HUGGING_FACE_HUB_TOKEN` if `HF_TOKEN` is unset.

GitHub Actions deploy uses repository secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.

Token comparison for REST and MCP auth lives in `gpualchemy/auth.py`. Drive credential loading lives in `gpualchemy/drive.py`.

## Scope and isolation

`GPUAlchemy` exposes only bounded image-generation (`FLUX.2-klein-4B`) and Google Drive image smart-cropping (`YOLOv8n-pose`) endpoints and MCP tools, with strict input validation on prompt length, image dimensions, pixel counts, and inference steps. Arbitrary Python execution is isolated in `PySandbox`.

## Reporting

Please report suspected vulnerabilities privately to the repository owner rather than opening a public issue with credentials, tokens, or exploit details. Revoke any exposed token immediately and rotate the corresponding Modal secret.
