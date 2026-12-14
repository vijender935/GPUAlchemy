# Deployment map — GPUAlchemy → Modal

| Item | Value |
|------|--------|
| **GitHub repo** | `vijender935/GPUAlchemy` |
| **Modal app name** | `GPUAlchemy` |
| **Entry file** | `app.py` |
| **Deploy** | `modal deploy app.py` |
| **Native MCP Gateway** | `mcp_web` → `https://vijender935--gpualchemy-mcp-web.modal.run/mcp/<MCP_PATH_TOKEN>` |
| **Direct Web Endpoints** | `generate_image_endpoint`, `process_drive_async_endpoint`, `process_drive_status_endpoint`, `service_health_endpoint` |
| **Internal GPU Workers** | `ImageGenerator` (`A10G`), `process_drive_images` (`T4`) |

Render gateway dependency is retired; MCP runs natively on Modal. Related apps: `PySandbox`, `OmniRecall`.
