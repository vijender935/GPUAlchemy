# Deployment map — GPUAlchemy → Modal

| Item | Value |
|------|--------|
| **GitHub repo** | `vijender935/GPUAlchemy` |
| **Modal app name** | `GPUAlchemy` |
| **Entry file** | `app.py` |
| **Deploy** | `modal deploy app.py` |
| **Active Web Endpoints** | `generate_image_endpoint`, `process_drive_async_endpoint`, `process_drive_status_endpoint`, `service_health_endpoint` |
| **Internal GPU Workers** | `ImageGenerator` (`A10G`), `process_drive_images` (`T4`) |

Legacy name `gpu-agent` is retired. Related apps: `PySandbox` (Python sandbox execution), `OmniRecall` (multimodal RAG & captioning).
