# MCP Server for GPUAlchemy

Control Modal GPU image generation and Drive smart-crop functions via MCP.

## Tools

- `generate_image` – FLUX.2-klein-4B image generation with an MCP image artifact response; supports `num_inference_steps` (1–20) and `guidance_scale` (0–10) controls
- `start_drive_processing` – queue a long-running Drive smart-crop batch and return a job ID
- `get_drive_processing_status` – poll an asynchronous Drive job by ID

*(Python sandbox execution is handled by `PySandbox`; Qwen RAG captioning is handled by `OmniRecall`.)*

For larger Drive batches, call `start_drive_processing` and then poll `get_drive_processing_status` with the returned job ID. Modal responses include a request ID, which should be retained when investigating logs or failures.

## Deploy

1. Connect repo `vijender935/GPUAlchemy`.
2. Root Directory: `mcp-server`.
3. Build: `pip install -r requirements.txt`.
4. Start: `python server.py`.
5. Required environment variables:
   - `MODAL_ENDPOINT_TOKEN` – token stored in the Modal `modal-endpoint-auth` secret; it protects calls from the gateway to Modal web functions.
6. Optional endpoint overrides:
   - `IMAGE_ENDPOINT`
   - `ASYNC_PROCESS_ENDPOINT`
   - `STATUS_ENDPOINT`
   - `HEALTH_ENDPOINT`

Health check: `GET https://YOUR-GATEWAY-URL/health`. The response reports whether the Modal endpoint token and endpoint URLs are configured without revealing secret values. For a pre-merge live test, use a temporary staging token and run `python scripts/staging_smoke_test.py` with the Modal endpoint URLs.

## Connector

URL: `https://YOUR-GATEWAY-URL/mcp`

Configure the connector with the MCP URL only; no Authorization header is required at the gateway. The gateway still authenticates every downstream Modal request with `MODAL_ENDPOINT_TOKEN`, which must remain in the Modal secret and never be committed to GitHub.

## Modal secrets required

- `google-drive` (`GOOGLE_OAUTH_TOKEN_JSON`, `INPUT_FOLDER_ID`, `OUTPUT_FOLDER_ID`, optional `GOOGLE_SERVICE_ACCOUNT_JSON`, optional `DRIVE_ID`)
- `modal-endpoint-auth` (`MODAL_ENDPOINT_TOKEN`)
- `huggingface` (`HF_TOKEN`)
