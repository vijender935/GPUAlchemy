# GPUAlchemy

GPU compute on Modal + MCP for Grok.

**Modal app:** `GPUAlchemy` (same as repo name) · [DEPLOYMENT.md](DEPLOYMENT.md)

If `app.py` was corrupted, run the **Restore app.py** workflow once (Actions → Restore app.py → Run workflow), then deploy.

## Deploy

```bash
modal deploy app.py
```

Repo secrets: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`. Modal secrets: `google-drive`, `modal-endpoint-auth`.
