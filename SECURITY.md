# Security Policy

## Supported deployment posture

The Modal endpoints require a bearer token stored in the Modal secret `modal-endpoint-auth`. The MCP gateway requires its own `MCP_GATEWAY_TOKEN` (if configured) and forwards the endpoint token only to the configured Modal web functions. Do not place either token in source control, URLs, logs, or issue comments.

Google Drive credentials must remain in the Modal secret `google-drive`. OAuth user credentials are preferred for My Drive folders; service-account credentials are supported for Shared Drives. Never commit `token.json`, service-account JSON, or client secrets.

Hugging Face tokens (`HF_TOKEN`) for model downloads must remain in the Modal secret `huggingface`.

## Scope and isolation

`GPUAlchemy` exposes only bounded image-generation (`FLUX.2-klein-4B`) and Google Drive image smart-cropping (`YOLOv8n-pose`) endpoints, with strict input validation on prompt length, image dimensions, pixel counts, and inference steps. Arbitrary Python execution is intentionally excluded from this service and isolated in `PySandbox`.

## Reporting

Please report suspected vulnerabilities privately to the repository owner rather than opening a public issue with credentials, tokens, or exploit details. Revoke any exposed token immediately and rotate the corresponding Modal or gateway secret.
