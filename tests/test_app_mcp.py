import asyncio
import inspect
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp.server.middleware.rate_limiting import (
    RateLimitError,
    RateLimitingMiddleware,
)
from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app


async def _invoke_tool(tool, **arguments):
    if inspect.iscoroutinefunction(tool):
        return await tool(**arguments)
    function = getattr(tool, "fn", None) or getattr(tool, "__wrapped__", None)
    if function is not None:
        return await function(**arguments)
    result = await tool.run(arguments)
    structured = getattr(result, "structured_content", None)
    if structured:
        return structured
    content = getattr(result, "content", None)
    if content and hasattr(content[0], "text"):
        return content[0].text
    return result


def test_validate_dimensions_rejects_unsafe_values():
    with pytest.raises(ValueError):
        app._validate_dimensions(255, 1024)
    with pytest.raises(ValueError):
        app._validate_dimensions(1025, 1024)
    with pytest.raises(ValueError):
        app._validate_dimensions(1024, 1025)


def test_validate_dimensions_accepts_bounded_multiple():
    app._validate_dimensions(1024, 1024)


def test_generation_accepts_tall_custom_sizes():
    from gpualchemy.validation import validate_generation

    validate_generation("a test", 1080, 2340, 9, 0.0, None)
    validate_generation("a test", 944, 2048, 9, 0.0, 7)


def test_generation_rejects_oversized_custom_sizes():
    from gpualchemy.validation import validate_generation

    with pytest.raises(ValueError):
        validate_generation("a test", 4096, 4096, 9, 0.0, None)
    with pytest.raises(ValueError):
        validate_generation("a test", 1080, 4097, 9, 0.0, None)


def test_validate_prompt_is_bounded():
    with pytest.raises(ValueError):
        app._validate_prompt("")
    with pytest.raises(ValueError):
        app._validate_prompt("x" * (app.MAX_PROMPT_LENGTH + 1))


def test_rate_limit_middleware_rejects_burst_overflow():
    middleware = RateLimitingMiddleware(
        max_requests_per_second=0.01,
        burst_capacity=1,
        global_limit=True,
    )

    async def call_next(_context):
        return "ok"

    assert asyncio.run(middleware.on_request(None, call_next)) == "ok"
    with pytest.raises(RateLimitError, match="Global rate limit exceeded"):
        asyncio.run(middleware.on_request(None, call_next))


def test_mcp_path_token_middleware_enforces_auth(monkeypatch):
    monkeypatch.delenv("MCP_PATH_TOKEN", raising=False)
    client = TestClient(app.create_mcp_asgi_app())
    assert client.post("/mcp/any-token", json={}).status_code == 503

    monkeypatch.setenv("MCP_PATH_TOKEN", "secret-path-token")
    client = TestClient(app.create_mcp_asgi_app())
    assert client.get("/health").status_code == 200
    assert client.post("/mcp/wrong-token", json={}).status_code == 401


def test_async_drive_tool_rejects_invalid_input():
    res_id = asyncio.run(_invoke_tool(app.start_drive_processing, file_id=""))
    assert res_id.startswith("Error:")
    assert "file_id" in res_id

    res_flag = asyncio.run(
        _invoke_tool(app.start_drive_processing, force_reprocess="yes")
    )
    assert res_flag.startswith("Error:")
    assert "force_reprocess" in res_flag


def test_async_drive_tool_spawns_job(monkeypatch):
    fake_call = MagicMock()
    fake_call.object_id = "fc-test123"
    fake_fn = MagicMock()
    fake_fn.spawn.aio = AsyncMock(return_value=fake_call)
    monkeypatch.setattr(app, "process_drive_images", fake_fn)

    raw = asyncio.run(_invoke_tool(app.start_drive_processing, target_w=1080, target_h=2340))
    payload = json.loads(raw)
    assert payload == {"status": "queued", "job_id": "fc-test123"}


def test_generate_image_validates_generation_controls():
    invalid_steps = asyncio.run(
        _invoke_tool(app.generate_image, prompt="a test", num_inference_steps=0)
    )
    invalid_guidance = asyncio.run(
        _invoke_tool(app.generate_image, prompt="a test", guidance_scale=11)
    )
    assert invalid_steps.startswith("Error:")
    assert "num_inference_steps" in invalid_steps
    assert invalid_guidance.startswith("Error:")
    assert "guidance_scale" in invalid_guidance


def test_generate_image_returns_mcp_image(monkeypatch):
    fake_instance = MagicMock()
    fake_instance.generate.remote.aio = AsyncMock(return_value=b"fake-png")
    monkeypatch.setattr(app, "ImageGenerator", lambda: fake_instance)
    fake_save = MagicMock()
    fake_save.spawn.aio = AsyncMock()
    monkeypatch.setattr(app, "save_generated_image", fake_save)

    result = asyncio.run(
        _invoke_tool(
            app.generate_image,
            prompt="a test",
            width=1024,
            height=1024,
            num_inference_steps=8,
            guidance_scale=3,
            seed=123,
        )
    )
    assert result.__class__.__name__ == "Image"
    assert result.data == b"fake-png"
    fake_save.spawn.aio.assert_awaited_once_with(b"fake-png")
    fake_instance.generate.remote.aio.assert_awaited_once()
    forwarded = fake_instance.generate.remote.aio.await_args.kwargs
    assert forwarded["width"] == 1024
    assert forwarded["height"] == 1024


def test_generate_image_forwards_tall_custom_size(monkeypatch):
    fake_instance = MagicMock()
    fake_instance.generate.remote.aio = AsyncMock(return_value=b"fake-png")
    monkeypatch.setattr(app, "ImageGenerator", lambda: fake_instance)
    fake_save = MagicMock()
    fake_save.spawn.aio = AsyncMock()
    monkeypatch.setattr(app, "save_generated_image", fake_save)

    result = asyncio.run(
        _invoke_tool(
            app.generate_image,
            prompt="full body portrait",
            width=1080,
            height=2340,
        )
    )
    assert result.__class__.__name__ == "Image"
    forwarded = fake_instance.generate.remote.aio.await_args.kwargs
    assert forwarded["width"] == 1080
    assert forwarded["height"] == 2340
    assert forwarded["num_inference_steps"] == 9
    assert forwarded["guidance_scale"] == 0.0
