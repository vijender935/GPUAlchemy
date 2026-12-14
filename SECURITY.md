# Security Policy

## Supported deployment posture

The direct Modal REST endpoints require a bearer token (`MODAL_ENDPOINT_TOKEN`) stored in the Modal secret `modal-endpoint-auth`. The native Modal FastMCP gateway (`mcp_web`) authenticates connectors using `MCP_PATH_TOKEN` (stored in the same `modal-endpoint-auth` secret) via `/mcp/<MCP_PATH_TOKEN>` or a `Bearer` header. Do not place either token in source control, logs, or issue comments.

Google Drive credentials must remain in the Modal secret `google-drive`. OAuth user credentials are preferred for My Drive folders; service-account credentials are supported for Shared Drives. Never commit `token.json`, service-account JSON, or client secrets.

Hugging Face tokens (`HF_TOKEN`) for model downloads must remain in the Modal secret `huggingface`.

## Scope and isolation

`GPUAlchemy` exposes only bounded image-generation (`FLUX.2-klein-4B`) and Google Drive image smart-cropping (`YOLOv8n-pose`) endpoints and MCP tools, with strict input validation on prompt length, image dimensions, pixel counts, and inference steps. Arbitrary Python execution is intentionally excluded from this service and isolated in `PySandbox`.

## Reporting

Please report suspected vulnerabilities privately to the repository owner rather than opening a public issue with credentials, tokens, or exploit details. Revoke any exposed token immediately and rotate the corresponding Modal secret.
