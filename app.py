import io
import json
import logging
import os
import tempfile
import time
import uuid
from pathlib import Path

import modal
from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials
from fastmcp import FastMCP
from fastmcp.server.middleware.rate_limiting import RateLimitingMiddleware
from fastmcp.utilities.types import Image as MCPImage

from gpualchemy.auth import (
    MCPPathTokenMiddleware,
    endpoint_auth_dependency,
    require_endpoint_auth,
)
from gpualchemy.config import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    DEFAULT_INFERENCE_STEPS,
    MAX_GENERATED_IMAGE_BYTES,
    MAX_IMAGE_BYTES,
    MAX_PROMPT_LENGTH,
    WEB_TIMEOUT_SECONDS,
    Z_IMAGE_MODEL_ID,
)
from gpualchemy.crop import smart_crop
from gpualchemy.drive import (
    download_file,
    get_drive_service,
    list_images,
    list_output_names,
    output_name,
    upload_file,
)
from gpualchemy.sizing import fit_exact_size, plan_generation_size
from gpualchemy.validation import (
    validate_dimensions as _validate_dimensions,
    validate_drive_request,
    validate_generation,
    validate_image_array,
    validate_prompt as _validate_prompt,
)

__all__ = ["MAX_PROMPT_LENGTH", "_validate_dimensions", "_validate_prompt"]

app = modal.App("GPUAlchemy")
logger = logging.getLogger(__name__)


def _new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def _log_request(request_id: str, operation: str, status_code: int, started_at: float) -> None:
    logger.info(
        "modal_request request_id=%s operation=%s status=%s duration_ms=%d",
        request_id,
        operation,
        status_code,
        round((time.monotonic() - started_at) * 1000),
    )


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch",
        "torchvision",
        "diffusers==0.44.0",
        "transformers>=4.51.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "Pillow",
        "numpy",
        "opencv-python-headless",
        "ultralytics",
        "fastapi[standard]",
        "fastmcp>=2.13.0",
        "python-multipart",
        "google-api-python-client",
        "google-auth",
        "google-auth-httplib2",
        "huggingface_hub",
    )
    .env({"HF_HOME": "/models", "HUGGINGFACE_HUB_CACHE": "/models"})
    .add_local_python_source("gpualchemy")
)

model_volume = modal.Volume.from_name("gpu-agent-models", create_if_missing=True)


@app.cls(
    image=image,
    gpu="A10G",
    timeout=12 * 60,
    scaledown_window=5 * 60,
    max_containers=2,
    volumes={"/models": model_volume},
    memory=32768,
    secrets=[modal.Secret.from_name("huggingface")],
)
class ImageGenerator:
    @modal.enter()
    def load_model(self):
        import torch
        from diffusers import ZImagePipeline

        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            logger.warning(
                "ImageGenerator: HF_TOKEN is unset. "
                "Z-Image-Turbo is public, but a token avoids Hub rate limits."
            )

        logger.info("ImageGenerator: starting Z-Image-Turbo model load on A10G...")
        try:
            load_kwargs = {
                "torch_dtype": torch.bfloat16,
                "cache_dir": "/models",
                "low_cpu_mem_usage": False,
            }
            if hf_token:
                load_kwargs["token"] = hf_token
            self.pipe = ZImagePipeline.from_pretrained(Z_IMAGE_MODEL_ID, **load_kwargs)
            self.pipe.to("cuda")
            if hasattr(self.pipe, "enable_vae_slicing"):
                self.pipe.enable_vae_slicing()
            if hasattr(self.pipe, "enable_vae_tiling"):
                self.pipe.enable_vae_tiling()

            try:
                model_volume.commit()
            except Exception:
                logger.exception("ImageGenerator: could not commit model volume")

            logger.info("ImageGenerator: Z-Image-Turbo loaded successfully on A10G")
        except Exception as exc:
            logger.exception("ImageGenerator: failed to load Z-Image-Turbo model")
            raise RuntimeError(f"Failed to load image generation model: {exc}") from exc

    @modal.method()
    def generate(
        self,
        prompt: str,
        width: int = DEFAULT_IMAGE_WIDTH,
        height: int = DEFAULT_IMAGE_HEIGHT,
        num_inference_steps: int = DEFAULT_INFERENCE_STEPS,
        seed: int | None = None,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    ) -> bytes:
        import torch

        if not hasattr(self, "pipe") or self.pipe is None:
            raise RuntimeError("Image generation model is not loaded")
        validate_generation(prompt, width, height, num_inference_steps, guidance_scale, seed)

        generator = None
        if seed is not None:
            generator = torch.Generator("cuda").manual_seed(seed)

        gen_width, gen_height = plan_generation_size(width, height)
        generated = self.pipe(
            prompt=prompt,
            width=gen_width,
            height=gen_height,
            num_inference_steps=num_inference_steps,
            guidance_scale=float(guidance_scale),
            generator=generator,
        ).images[0]

        if generated.size != (gen_width, gen_height):
            logger.warning(
                "ImageGenerator: pipeline returned %sx%s for requested generation size %sx%s",
                generated.size[0],
                generated.size[1],
                gen_width,
                gen_height,
            )

        generated = fit_exact_size(generated, width, height)
        if generated.size != (width, height):
            raise RuntimeError(
                f"generated image size {generated.size[0]}x{generated.size[1]} "
                f"does not match requested {width}x{height}"
            )

        buf = io.BytesIO()
        generated.save(buf, format="PNG")
        return buf.getvalue()


@app.function(
    image=image,
    timeout=5 * 60,
    secrets=[modal.Secret.from_name("google-drive")],
)
def save_generated_image(image_bytes: bytes) -> str | None:
    output_folder_id = os.environ.get("OUTPUT_FOLDER_ID")
    if not output_folder_id:
        logger.warning("OUTPUT_FOLDER_ID not set, skipping Drive upload")
        return None

    filename = f"generated_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.png"
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / filename
        path.write_bytes(image_bytes)
        file_id = upload_file(get_drive_service(), str(path), output_folder_id, filename)
    logger.info("Uploaded generated image to Drive as %s (id=%s)", filename, file_id)
    return file_id


@app.function(
    image=image,
    gpu="T4",
    timeout=15 * 60,
    scaledown_window=60,
    max_containers=1,
    volumes={"/models": model_volume},
    secrets=[modal.Secret.from_name("google-drive")],
)
def process_drive_images(
    target_w: int = 1080,
    target_h: int = 2340,
    file_id: str | None = None,
    force_reprocess: bool = False,
):
    import cv2

    input_folder_id = os.environ["INPUT_FOLDER_ID"]
    output_folder_id = os.environ["OUTPUT_FOLDER_ID"]

    validate_drive_request(target_w, target_h, file_id, force_reprocess)

    try:
        service = get_drive_service()
        files = list_images(service, input_folder_id, file_id=file_id)
        existing_outputs = set() if force_reprocess else list_output_names(service, output_folder_id)
    except Exception:
        logger.exception("Drive setup or listing failed")
        return {
            "success": False,
            "processed": 0,
            "failed": 0,
            "skipped": 0,
            "message": "Drive setup or listing failed",
            "details": [],
        }

    if not files:
        return {
            "success": True,
            "processed": 0,
            "failed": 0,
            "skipped": 0,
            "message": "No images found in input folder",
            "details": [],
        }

    details = []
    success_count = 0
    failed_count = 0
    skipped_count = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        for fmeta in files:
            name = fmeta["name"]
            fid = fmeta["id"]
            out_name = output_name(name, fid, target_w, target_h)

            if out_name in existing_outputs:
                details.append({"file": name, "ok": True, "skipped": True, "msg": "Output already exists"})
                skipped_count += 1
                continue

            try:
                file_size = int(fmeta.get("size") or 0)
            except (TypeError, ValueError):
                file_size = 0
            if file_size > MAX_IMAGE_BYTES:
                details.append({"file": name, "ok": False, "msg": "Image exceeds size limit"})
                failed_count += 1
                continue
            local_in = os.path.join(tmpdir, f"in_{fid}")

            try:
                download_file(service, fid, local_in)
                img = cv2.imread(local_in)
                if img is None:
                    details.append({"file": name, "ok": False, "msg": "Failed to read image"})
                    failed_count += 1
                    continue
                validate_image_array(img)

                ok, mode, cropped, msg = smart_crop(img, target_w, target_h)
                if not ok:
                    details.append({"file": name, "ok": False, "msg": msg})
                    failed_count += 1
                    continue

                ext = Path(out_name).suffix.lower()
                local_out = os.path.join(tmpdir, f"out_{fid}{ext}")
                if ext in (".jpg", ".jpeg"):
                    cv2.imwrite(local_out, cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
                else:
                    cv2.imwrite(local_out, cropped)

                upload_file(service, local_out, output_folder_id, out_name)
                details.append({"file": name, "output": out_name, "ok": True, "msg": msg, "mode": mode})
                success_count += 1

            except Exception:
                logger.exception("Drive processing failed for file %s", name)
                details.append({"file": name, "ok": False, "msg": "Processing failed"})
                failed_count += 1

    return {
        "success": failed_count == 0,
        "processed": success_count,
        "failed": failed_count,
        "skipped": skipped_count,
        "message": f"Done. Success: {success_count}, Failed: {failed_count}, Skipped: {skipped_count}",
        "details": details,
    }


def _job_missing_errors() -> tuple:
    return (
        modal.exception.NotFoundError,
        modal.exception.InvalidError,
        modal.exception.OutputExpiredError,
    )


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("modal-endpoint-auth")],
    timeout=WEB_TIMEOUT_SECONDS,
)
@modal.fastapi_endpoint(method="POST")
def generate_image_endpoint(
    item: dict,
    _credentials: HTTPAuthorizationCredentials | None = endpoint_auth_dependency,
):
    require_endpoint_auth(_credentials)
    request_id = _new_request_id()
    started_at = time.monotonic()
    prompt = item.get("prompt", "a beautiful landscape")
    width = item.get("width", DEFAULT_IMAGE_WIDTH)
    height = item.get("height", DEFAULT_IMAGE_HEIGHT)
    seed = item.get("seed")
    num_inference_steps = item.get("num_inference_steps", DEFAULT_INFERENCE_STEPS)
    guidance_scale = item.get("guidance_scale", DEFAULT_GUIDANCE_SCALE)
    try:
        validate_generation(prompt, width, height, num_inference_steps, guidance_scale, seed)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        generator = ImageGenerator()
        image_bytes = generator.generate.remote(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            seed=seed,
            guidance_scale=float(guidance_scale),
        )
    except Exception as exc:
        _log_request(request_id, "generate_image", 502, started_at)
        raise HTTPException(status_code=502, detail=f"image generation failed; request_id={request_id}") from exc
    if not image_bytes or len(image_bytes) > MAX_GENERATED_IMAGE_BYTES:
        _log_request(request_id, "generate_image", 502, started_at)
        raise HTTPException(status_code=502, detail=f"image output invalid; request_id={request_id}")

    try:
        save_generated_image.spawn(image_bytes)
    except Exception:
        logger.exception("Could not queue Drive upload")

    _log_request(request_id, "generate_image", 200, started_at)
    return Response(content=image_bytes, media_type="image/png", headers={"X-Request-ID": request_id})


@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("google-drive"),
        modal.Secret.from_name("modal-endpoint-auth"),
    ],
)
@modal.fastapi_endpoint(method="GET")
def service_health_endpoint(
    _credentials: HTTPAuthorizationCredentials | None = endpoint_auth_dependency,
):
    require_endpoint_auth(_credentials)
    checks = {
        "modal_endpoint_auth": bool(os.getenv("MODAL_ENDPOINT_TOKEN")),
        "drive_folder_config": bool(os.getenv("INPUT_FOLDER_ID") and os.getenv("OUTPUT_FOLDER_ID")),
        "drive_auth": "not_checked",
    }
    try:
        service = get_drive_service()
        service.about().get(fields="user(emailAddress)").execute()
        checks["drive_auth"] = "ok"
    except Exception:
        logger.exception("Drive health check failed")
        checks["drive_auth"] = "error"
    healthy = all(value in {True, "ok"} for value in checks.values())

    return JSONResponse(
        {
            "status": "healthy" if healthy else "degraded",
            "service": "gpualchemy",
            "checks": checks,
        },
        status_code=200 if healthy else 503,
    )


@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("google-drive"),
        modal.Secret.from_name("modal-endpoint-auth"),
    ],
)
@modal.fastapi_endpoint(method="POST")
def process_drive_async_endpoint(
    item: dict | None = None,
    _credentials: HTTPAuthorizationCredentials | None = endpoint_auth_dependency,
):
    require_endpoint_auth(_credentials)
    item = item or {}
    target_w = item.get("target_w", 1080)
    target_h = item.get("target_h", 2340)
    file_id = item.get("file_id")
    force_reprocess = item.get("force_reprocess", False)
    try:
        validate_drive_request(target_w, target_h, file_id, force_reprocess)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    call = process_drive_images.spawn(
        target_w=target_w,
        target_h=target_h,
        file_id=file_id,
        force_reprocess=force_reprocess,
    )
    return {"status": "queued", "job_id": call.object_id}


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("modal-endpoint-auth")],
)
@modal.fastapi_endpoint(method="GET")
def process_drive_status_endpoint(
    job_id: str,
    _credentials: HTTPAuthorizationCredentials | None = endpoint_auth_dependency,
):
    require_endpoint_auth(_credentials)
    if not isinstance(job_id, str) or not job_id.strip() or len(job_id) > 200:
        raise HTTPException(status_code=422, detail="job_id is invalid")
    try:
        call = modal.FunctionCall.from_id(job_id)
        result = call.get(timeout=0)
    except TimeoutError:
        return {"status": "running", "job_id": job_id}
    except _job_missing_errors() as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc
    except Exception:
        logger.exception("Drive job failed: %s", job_id)
        return {"status": "failed", "job_id": job_id}
    return {"status": "succeeded", "job_id": job_id, "result": result}


mcp = FastMCP("GPUAlchemy")
mcp.add_middleware(
    RateLimitingMiddleware(
        max_requests_per_second=1.0,
        burst_capacity=5,
        global_limit=True,
    )
)


@mcp.tool()
async def generate_image(
    prompt: str,
    width: int = DEFAULT_IMAGE_WIDTH,
    height: int = DEFAULT_IMAGE_HEIGHT,
    num_inference_steps: int = DEFAULT_INFERENCE_STEPS,
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    seed: int | None = None,
) -> MCPImage | str:
    """Generate a PNG with Z-Image-Turbo on Modal A10G GPU. Output matches width and height exactly."""
    try:
        validate_generation(prompt, width, height, num_inference_steps, guidance_scale, seed)
    except (ValueError, TypeError) as exc:
        return f"Error: {exc}"

    try:
        generator = ImageGenerator()
        image_bytes = await generator.generate.remote.aio(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            seed=seed,
            guidance_scale=float(guidance_scale),
        )
        if not image_bytes or len(image_bytes) > MAX_GENERATED_IMAGE_BYTES:
            return "Error: generated image output was empty or oversized."
    except Exception as exc:
        logger.exception("MCP generate_image failed")
        return f"Error generating image: {exc}"

    try:
        await save_generated_image.spawn.aio(image_bytes)
    except Exception:
        logger.exception("Could not queue Drive upload")
    return MCPImage(data=image_bytes, format="png")


@mcp.tool()
async def start_drive_processing(
    target_w: int = 1080,
    target_h: int = 2340,
    file_id: str | None = None,
    force_reprocess: bool = False,
) -> str:
    """Queue an asynchronous Google Drive batch smart-crop job (YOLOv8n-pose on T4 GPU)."""
    try:
        validate_drive_request(target_w, target_h, file_id, force_reprocess)
    except (ValueError, TypeError) as exc:
        return f"Error: {exc}"

    try:
        call = await process_drive_images.spawn.aio(
            target_w=target_w,
            target_h=target_h,
            file_id=file_id,
            force_reprocess=force_reprocess,
        )
        return json.dumps({"status": "queued", "job_id": call.object_id}, indent=2)
    except Exception as exc:
        logger.exception("MCP start_drive_processing failed")
        return f"Error starting Drive processing: {exc}"


@mcp.tool()
async def get_drive_processing_status(job_id: str) -> str:
    """Check the status or result of a queued Google Drive batch processing job."""
    if not isinstance(job_id, str) or not job_id.strip() or len(job_id) > 200:
        return "Error: job_id is invalid"
    job_id = job_id.strip()
    try:
        call = modal.FunctionCall.from_id(job_id)
        result = await call.get.aio(timeout=0)
        return json.dumps(
            {"status": "succeeded", "job_id": job_id, "result": result},
            indent=2,
        )
    except TimeoutError:
        return json.dumps({"status": "running", "job_id": job_id}, indent=2)
    except _job_missing_errors():
        return json.dumps({"status": "not_found", "job_id": job_id}, indent=2)
    except Exception:
        logger.exception("Drive job failed: %s", job_id)
        return json.dumps({"status": "failed", "job_id": job_id}, indent=2)


def create_mcp_asgi_app():
    mcp_http = mcp.http_app(path="/mcp", stateless_http=True)
    mcp_http.add_middleware(MCPPathTokenMiddleware)
    return mcp_http


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("modal-endpoint-auth")],
    scaledown_window=120,
    timeout=WEB_TIMEOUT_SECONDS,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def mcp_web():
    return create_mcp_asgi_app()


@app.local_entrypoint()
def main():
    print("GPUAlchemy ready (Native Modal MCP + Direct GPU Workers).")
    print("Deploy: modal deploy app.py")
    print("Secrets required:")
    print("  - google-drive (GOOGLE_OAUTH_TOKEN_JSON, INPUT_FOLDER_ID, OUTPUT_FOLDER_ID)")
    print("  - modal-endpoint-auth (MODAL_ENDPOINT_TOKEN, MCP_PATH_TOKEN)")
    print("  - huggingface (HF_TOKEN; optional for public Z-Image-Turbo, recommended)")
    print("MCP URL: https://vijender935--gpualchemy-mcp-web.modal.run/mcp/<MCP_PATH_TOKEN>")
