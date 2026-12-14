"""Manual staging smoke test for the deployed GPUAlchemy Modal endpoints.

Usage:
  MODAL_ENDPOINT_TOKEN=... \
  IMAGE_ENDPOINT=https://... \
  HEALTH_ENDPOINT=https://... \
  python scripts/staging_smoke_test.py

Drive submission is optional. Set ASYNC_PROCESS_ENDPOINT to exercise it.
"""

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

import httpx


def require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


def main() -> int:
    token = require("MODAL_ENDPOINT_TOKEN")
    endpoints = {
        "health": os.getenv("HEALTH_ENDPOINT"),
        "image": require("IMAGE_ENDPOINT"),
        "async_process": os.getenv("ASYNC_PROCESS_ENDPOINT"),
    }
    headers = {"Authorization": f"Bearer {token}"}
    invalid_headers = {"Authorization": f"Bearer {secrets.token_urlsafe(24)}"}
    # Modal answers requests longer than 150s with a 303 redirect, so follow redirects
    with httpx.Client(timeout=900, follow_redirects=True) as client:
        unauthorized = client.post(endpoints["image"], headers=invalid_headers, json={})
        print(f"wrong-token: {unauthorized.status_code} {unauthorized.text[:300]}")
        if unauthorized.status_code not in {401, 403}:
            raise SystemExit(
                "wrong-token check failed: expected HTTP 401 or 403 from the image endpoint"
            )

        if endpoints["health"]:
            response = client.get(endpoints["health"], headers=headers)
            print(f"health: {response.status_code} {response.text[:300]}")
            response.raise_for_status()

        response = client.post(
            endpoints["image"],
            headers=headers,
            json={"prompt": "a simple blue circle on a white background", "width": 512, "height": 512, "seed": 7},
        )
        print(f"image: {response.status_code} {len(response.content)} bytes")
        response.raise_for_status()
        Path("staging-smoke-output.png").write_bytes(response.content)

        if endpoints["async_process"]:
            response = client.post(endpoints["async_process"], headers=headers, json={})
            print(f"drive-async: {response.status_code} {response.text[:300]}")
            response.raise_for_status()

    print("staging smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
