"""
GPUAlchemy - Image Generation (FLUX.2-klein-4B) + Google Drive Smart Crop + Native Modal MCP Gateway
"""

import hmac
import io
import json
import logging
import math
import os
import tempfile
import time
import uuid
from pathlib import Path

import modal
from fastapi import Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastmcp import FastMCP
from fastmcp.server.middleware.rate_limiting import RateLimitingMiddleware
from fastmcp.utilities.types import Image as MCPImage
from starlette.middleware.base import BaseHTTPMiddleware

app = modal.App("GPUAlchemy")
logger = logging.getLogger(__name__)

MAX_PROMPT_LENGTH = 2_000
MAX_DRIVE_FILES = 500
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 36_000_000
MAX_IMAGE_SIDE = 8_192
MAX_GENERATED_IMAGE_BYTES = 20 * 1024 * 1024
MAX_INFERENCE_STEPS = 20
MAX_GUIDANCE_SCALE = 10.0

endpoint_bearer = HTTPBearer(auto_error=False)
endpoint_auth_dependency = Depends(endpoint_bearer)
_pose_model = None


def _require_endpoint_auth(
    credentials: HTTPAuthorizationCredentials | None = endpoint_auth_dependency,
) -> None:
    expected = os.getenv("MODAL_ENDPOINT_TOKEN")
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Endpoint authentication is not configured",
        )
    if credentials is None or not hmac.compare_digest(credentials.credentials, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _validate_dimensions(
    width: int,
    height: int,
    *,
    max_side: int = 4096,
    require_multiple: bool = True,
) -> None:
    if isinstance(width, bool) or isinstance(height, bool):
        raise TypeError("width and height must be integers")
    if not isinstance(width, int) or not isinstance(height, int):
        raise TypeError("width and height must be integers")
    if not (256 <= width <= max_side and 256 <= height <= max_side):
        raise ValueError(f"width and height must be between 256 and {max_side}")
    if require_multiple and (width % 8 or height % 8):
        raise ValueError("width and height must be multiples of 8")
    if width * height > 16_000_000:
        raise ValueError("requested image is too large")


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


def _validate_image_array(img) -> None:
    height, width = img.shape[:2]
    if height <= 0 or width <= 0 or height > MAX_IMAGE_SIDE or width > MAX_IMAGE_SIDE:
        raise ValueError("image dimensions exceed the allowed limit")
    if height * width > MAX_IMAGE_PIXELS:
        raise ValueError("image pixel count exceeds the allowed limit")


def _validate_prompt(prompt: str) -> None:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise ValueError(f"prompt must be at most {MAX_PROMPT_LENGTH} characters")


# Base image with ML + Drive + OpenCV + YOLO + FastMCP deps
# git is required because we install diffusers from GitHub (Flux2KleinPipeline)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "git")
    .pip_install(
        "torch",
        "torchvision",
        "git+https://github.com/huggingface/diffusers.git",
        "transformers",
        "accelerate",
        "safetensors",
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
)

model_volume = modal.Volume.from_name("gpu-agent-models", create_if_missing=True)


def _get_drive_service():
    """Build Google Drive service using OAuth user credentials or service account fallback."""
    from googleapiclient.discovery import build

    scopes = ["https://www.googleapis.com/auth/drive"]
    oauth_json = os.environ.get("GOOGLE_OAUTH_TOKEN_JSON")

    if oauth_json:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        token_info = json.loads(oauth_json)
        creds = Credentials.from_authorized_user_info(token_info, scopes=scopes)
        if not creds.valid and creds.refresh_token:
            creds.refresh(Request())
        if not creds.valid:
            raise RuntimeError("Google OAuth credentials are invalid or expired")
    else:
        from google.oauth2 import service_account

        sa_info = json.loads(os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"])
        creds = service_account.Credentials.from_service_account_info(
            sa_info,
            scopes=scopes,
        )

    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _shared_drive_params():
    """Return Google Drive API parameters needed for My Drive and Shared Drives."""
    params = {
        "supportsAllDrives": True,
        "includeItemsFromAllDrives": True,
    }
    drive_id = os.environ.get("DRIVE_ID")
    if drive_id:
        params.update({"corpora": "drive", "driveId": drive_id})
    return params


def _list_images(service, folder_id: str, file_id: str | None = None):
    """List image files in a Drive folder, optionally selecting one file."""
    if file_id:
        q = f"id = '{file_id}' and trashed = false and mimeType contains 'image/'"
    else:
        q = (
            f"'{folder_id}' in parents and trashed = false and "
            "(mimeType contains 'image/' or "
            "name contains '.jpg' or name contains '.jpeg' or "
            "name contains '.png' or name contains '.webp')"
        )
    files = []
    page_token = None
    while True:
        params = {
            "q": q,
            "fields": "nextPageToken, files(id, name, mimeType, size)",
            "pageSize": 100,
            **_shared_drive_params(),
        }
        if page_token:
            params["pageToken"] = page_token
        results = service.files().list(**params).execute()
        files.extend(results.get("files", []))
        if len(files) > MAX_DRIVE_FILES:
            raise RuntimeError(f"input folder exceeds the {MAX_DRIVE_FILES}-file limit")
        page_token = results.get("nextPageToken")
        if not page_token:
            return files


def _list_output_names(service, folder_id: str) -> set[str]:
    """Return existing output filenames so repeated runs can be skipped safely."""
    names: set[str] = set()
    page_token = None
    while True:
        params = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": "nextPageToken, files(name)",
            "pageSize": 100,
            **_shared_drive_params(),
        }
        if page_token:
            params["pageToken"] = page_token
        result = service.files().list(**params).execute()
        names.update(item["name"] for item in result.get("files", []) if item.get("name"))
        page_token = result.get("nextPageToken")
        if not page_token:
            return names


def _download_file(service, file_id: str, dest_path: str):
    from googleapiclient.http import MediaIoBaseDownload

    request = service.files().get_media(
        fileId=file_id,
        supportsAllDrives=True,
    )
    with open(dest_path, "wb") as f:
        downloader = MediaIoBaseDownload(f, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()


def _upload_file(service, local_path: str, folder_id: str, filename: str):
    from googleapiclient.http import MediaFileUpload

    safe_filename = filename.replace("'", "\\'")
    q = f"name = '{safe_filename}' and '{folder_id}' in parents and trashed = false"
    existing = (
        service.files()
        .list(
            q=q,
            fields="files(id)",
            pageSize=10,
            **_shared_drive_params(),
        )
        .execute()
        .get("files", [])
    )

    media = MediaFileUpload(local_path, resumable=True)
    if existing:
        service.files().update(
            fileId=existing[0]["id"],
            media_body=media,
            supportsAllDrives=True,
        ).execute()
        return existing[0]["id"]
    else:
        meta = {"name": filename, "parents": [folder_id]}
        created = (
            service.files()
            .create(
                body=meta,
                media_body=media,
                fields="id",
                supportsAllDrives=True,
            )
            .execute()
        )
        return created["id"]


def _get_pose_model():
    global _pose_model
    if _pose_model is not None:
        return _pose_model

    import shutil

    from ultralytics import YOLO

    model_path = Path(os.getenv("YOLO_MODEL_PATH", "/models/yolov8n-pose.pt"))
    if model_path.exists():
        _pose_model = YOLO(str(model_path))
        return _pose_model

    _pose_model = YOLO("yolov8n-pose.pt")
    downloaded_path = getattr(_pose_model, "ckpt_path", None)
    if downloaded_path and Path(downloaded_path).exists():
        try:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded_path, model_path)
        except OSError:
            logger.warning("Could not persist YOLO model at %s", model_path)
    return _pose_model


def _smart_crop(img, target_w=1080, target_h=2340):
    """
    YOLO Pose based smart crop.
    Returns (success, mode, cropped_bgr_image, message)
    """
    import cv2
    import numpy as np

    _validate_image_array(img)
    h, w = img.shape[:2]

    model = _get_pose_model()
    results = model(img, verbose=False)

    if (
        len(results) == 0
        or results[0].keypoints is None
        or len(results[0].keypoints.xy) == 0
    ):
        return False, None, None, "No pose detected"

    person_index = 0
    if results[0].boxes is not None and results[0].boxes.conf is not None:
        person_index = int(results[0].boxes.conf.argmax().item())
    kpts = results[0].keypoints.xy[person_index].cpu().numpy()
    confs = (
        results[0].keypoints.conf[person_index].cpu().numpy()
        if results[0].keypoints.conf is not None
        else np.zeros(17)
    )

    if len(kpts) < 13:
        return False, None, None, "Insufficient keypoints"

    mode = "closeup"
    knees_visible = confs[13] > 0.5 or confs[14] > 0.5
    ankles_visible = confs[15] > 0.5 or confs[16] > 0.5

    if knees_visible or ankles_visible:
        mode = "portrait"
    else:
        hips_visible = confs[11] > 0.5 or confs[12] > 0.5
        if hips_visible and confs[0] > 0.5:
            face_y_real = kpts[0][1]
            l_hip_y = kpts[11][1]
            r_hip_y = kpts[12][1]
            midriff_y_real = (
                (l_hip_y + r_hip_y) / 2
                if confs[11] > 0.5 and confs[12] > 0.5
                else max(l_hip_y, r_hip_y)
            )
            body_ratio = h / (midriff_y_real - face_y_real + 1)
            if body_ratio >= 3.0:
                mode = "portrait"

    face_y = int(kpts[0][1]) if kpts[0][1] > 0 else h // 6
    l_shoulder_x = kpts[5][0]
    r_shoulder_x = kpts[6][0]
    l_hip_y = kpts[11][1]
    r_hip_y = kpts[12][1]

    midriff_y = (
        int((l_hip_y + r_hip_y) / 2)
        if l_hip_y > 0 and r_hip_y > 0
        else h // 2
    )
    center_x = (
        int((l_shoulder_x + r_shoulder_x) / 2)
        if l_shoulder_x > 0 and r_shoulder_x > 0
        else w // 2
    )

    desired_ratio = target_w / target_h
    body_segment_height = midriff_y - face_y
    if body_segment_height <= 0:
        body_segment_height = h // 4

    if mode == "closeup":
        crop_h = int(body_segment_height * 1.45)
        headroom_ratio = 0.18
        noise_level = 1.5
        sharp_blend = 0.2
    else:
        crop_h = int(body_segment_height * 2.6)
        headroom_ratio = 0.15
        noise_level = 1.2
        sharp_blend = 0.3

    crop_w = int(crop_h * desired_ratio)

    if crop_h > h or crop_w > w:
        scale = min(h / crop_h, w / crop_w)
        crop_h = int(crop_h * scale)
        crop_w = int(crop_w * scale)

    ymin = face_y - int(crop_h * headroom_ratio)
    xmin = center_x - int(crop_w / 2)

    if ymin < 0:
        ymin = 0
    elif ymin + crop_h > h:
        ymin = h - crop_h

    if xmin < 0:
        xmin = 0
    elif xmin + crop_w > w:
        xmin = w - crop_w

    ymax = ymin + crop_h
    xmax = xmin + crop_w

    cropped = img[ymin:ymax, xmin:xmax]
    if cropped.size == 0:
        return False, None, None, "Crop failed"

    final = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    sharpen_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(final, -1, sharpen_kernel)
    final = cv2.addWeighted(final, 1.0 - sharp_blend, sharpened, sharp_blend, 0)

    noise = np.random.normal(0, noise_level, final.shape)
    final = np.clip(final.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return True, mode, final, f"Processed with {mode} mode"


# -----------------------------
# 1. Image Generation (FLUX.2 [klein] 4B)
# -----------------------------
@app.cls(
    image=image,
    gpu="A10G",
    timeout=12 * 60,
    scaledown_window=5 * 60,
    max_containers=2,
    volumes={"/models": model_volume},
    memory=24576,
    secrets=[
        modal.Secret.from_name("huggingface"),
        modal.Secret.from_name("google-drive"),
    ],
)
class ImageGenerator:
    @modal.enter()
    def load_model(self):
        import torch
        from diffusers import Flux2KleinPipeline

        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            logger.error(
                "ImageGenerator: HF_TOKEN is missing. "
                "Create a Modal secret named 'huggingface' with key HF_TOKEN."
            )
            raise RuntimeError(
                "HF_TOKEN is required. Create a Modal secret named 'huggingface' "
                "containing HF_TOKEN=<your_hugging_face_token>. "
                "Model: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B"
            )

        logger.info("ImageGenerator: starting FLUX.2 [klein] 4B model load on A10G...")
        try:
            self.pipe = Flux2KleinPipeline.from_pretrained(
                "black-forest-labs/FLUX.2-klein-4B",
                torch_dtype=torch.bfloat16,
                cache_dir="/models",
                token=hf_token,
            )

            self.pipe.enable_model_cpu_offload()
            self.pipe.enable_attention_slicing()
            if hasattr(self.pipe, "enable_vae_slicing"):
                self.pipe.enable_vae_slicing()
            if hasattr(self.pipe, "enable_vae_tiling"):
                self.pipe.enable_vae_tiling()

            if self.pipe is None:
                raise RuntimeError("Flux2KleinPipeline loaded as None")
            logger.info("ImageGenerator: FLUX.2 [klein] 4B loaded successfully on A10G")
        except Exception as exc:
            logger.exception("ImageGenerator: failed to load FLUX.2-klein-4B model")
            raise RuntimeError(f"Failed to load image generation model: {exc}") from exc

    @modal.method()
    def generate(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 4,
        seed: int | None = None,
        guidance_scale: float = 1.0,
        save_to_drive: bool = True,
    ) -> bytes:
        import torch

        if not hasattr(self, "pipe") or self.pipe is None:
            raise RuntimeError("Image generation model is not loaded")
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int):
            raise TypeError("num_inference_steps must be an integer")
        if not 1 <= num_inference_steps <= MAX_INFERENCE_STEPS:
            raise ValueError(
                f"num_inference_steps must be between 1 and {MAX_INFERENCE_STEPS}"
            )
        if isinstance(guidance_scale, bool) or not isinstance(guidance_scale, (int, float)):
            raise TypeError("guidance_scale must be a number")
        if not math.isfinite(float(guidance_scale)) or not 0.0 <= float(guidance_scale) <= MAX_GUIDANCE_SCALE:
            raise ValueError(
                f"guidance_scale must be between 0 and {MAX_GUIDANCE_SCALE}"
            )

        generator = None
        if seed is not None:
            generator = torch.Generator("cuda").manual_seed(seed)

        generated = self.pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=float(guidance_scale),
            generator=generator,
        ).images[0]

        buf = io.BytesIO()
        generated.save(buf, format="PNG")
        image_bytes = buf.getvalue()

        if save_to_drive:
            output_folder_id = os.environ.get("OUTPUT_FOLDER_ID")
            if output_folder_id:
                try:
                    service = _get_drive_service()
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    short_id = uuid.uuid4().hex[:8]
                    filename = f"generated_{timestamp}_{short_id}.png"

                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        tmp.write(image_bytes)
                        tmp_path = tmp.name

                    try:
                        file_id = _upload_file(service, tmp_path, output_folder_id, filename)
                        logger.info(
                            "ImageGenerator: uploaded generated image to Drive as %s (id=%s)",
                            filename,
                            file_id,
                        )
                    finally:
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
                except Exception:
                    logger.exception(
                        "ImageGenerator: failed to upload generated image to Drive "
                        "(image still returned to caller)"
                    )
            else:
                logger.warning(
                    "ImageGenerator: OUTPUT_FOLDER_ID not set, skipping Drive upload"
                )

        return image_bytes


# -----------------------------
# 2. Google Drive smart crop processor
# -----------------------------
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
    """
    Download images from Drive INPUT folder, smart-crop with YOLO Pose,
    upload results to OUTPUT folder.
    """
    import cv2

    input_folder_id = os.environ["INPUT_FOLDER_ID"]
    output_folder_id = os.environ["OUTPUT_FOLDER_ID"]

    _validate_dimensions(target_w, target_h, require_multiple=False)
    if file_id is not None and (not isinstance(file_id, str) or not file_id.strip()):
        raise ValueError("file_id must be a non-empty string when provided")

    try:
        service = _get_drive_service()
        files = _list_images(service, input_folder_id, file_id=file_id)
        existing_outputs = set() if force_reprocess else _list_output_names(service, output_folder_id)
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
            try:
                file_size = int(fmeta.get("size") or 0)
            except (TypeError, ValueError):
                file_size = 0
            if file_size > MAX_IMAGE_BYTES:
                details.append({"file": name, "ok": False, "msg": "Image exceeds size limit"})
                failed_count += 1
                continue
            local_in = os.path.join(tmpdir, f"in_{fid}{Path(name).suffix.lower()}")

            if name in existing_outputs:
                details.append({"file": name, "ok": True, "skipped": True, "msg": "Output already exists"})
                skipped_count += 1
                continue

            try:
                _download_file(service, fid, local_in)
                img = cv2.imread(local_in)
                if img is None:
                    details.append({"file": name, "ok": False, "msg": "Failed to read image"})
                    failed_count += 1
                    continue
                _validate_image_array(img)

                ok, mode, cropped, msg = _smart_crop(img, target_w, target_h)
                if not ok:
                    details.append({"file": name, "ok": False, "msg": msg})
                    failed_count += 1
                    continue

                out_name = name
                if not out_name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    out_name = out_name + ".jpg"
                local_out = os.path.join(tmpdir, f"out_{fid}{Path(out_name).suffix.lower()}")

                ext = Path(out_name).suffix.lower()
                if ext in (".jpg", ".jpeg"):
                    cv2.imwrite(local_out, cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
                else:
                    cv2.imwrite(local_out, cropped)

                _upload_file(service, local_out, output_folder_id, out_name)
                details.append({"file": name, "ok": True, "msg": msg, "mode": mode})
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


# -----------------------------
# 3. Direct REST Web Endpoints
# -----------------------------
@app.function(
    image=image,
    secrets=[modal.Secret.from_name("modal-endpoint-auth")],
)
@modal.fastapi_endpoint(method="POST")
def generate_image_endpoint(
    item: dict,
    _credentials: HTTPAuthorizationCredentials | None = endpoint_auth_dependency,
):
    _require_endpoint_auth(_credentials)
    request_id = _new_request_id()
    started_at = time.monotonic()
    prompt = item.get("prompt", "a beautiful landscape")
    width = item.get("width", 1024)
    height = item.get("height", 1024)
    seed = item.get("seed")
    num_inference_steps = item.get("num_inference_steps", 4)
    guidance_scale = item.get("guidance_scale", 1.0)
    try:
        _validate_prompt(prompt)
        _validate_dimensions(width, height, max_side=2048)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer")
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int):
            raise TypeError("num_inference_steps must be an integer")
        if not 1 <= num_inference_steps <= MAX_INFERENCE_STEPS:
            raise ValueError(
                f"num_inference_steps must be between 1 and {MAX_INFERENCE_STEPS}"
            )
        if isinstance(guidance_scale, bool) or not isinstance(guidance_scale, (int, float)):
            raise TypeError("guidance_scale must be a number")
        if not math.isfinite(float(guidance_scale)) or not 0.0 <= float(guidance_scale) <= MAX_GUIDANCE_SCALE:
            raise ValueError(
                f"guidance_scale must be between 0 and {MAX_GUIDANCE_SCALE}"
            )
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
    _require_endpoint_auth(_credentials)
    checks = {
        "modal_endpoint_auth": bool(os.getenv("MODAL_ENDPOINT_TOKEN")),
        "drive_folder_config": bool(os.getenv("INPUT_FOLDER_ID") and os.getenv("OUTPUT_FOLDER_ID")),
        "drive_auth": "not_checked",
    }
    try:
        service = _get_drive_service()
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
    _require_endpoint_auth(_credentials)
    item = item or {}
    target_w = item.get("target_w", 1080)
    target_h = item.get("target_h", 2340)
    file_id = item.get("file_id")
    force_reprocess = item.get("force_reprocess", False)
    try:
        _validate_dimensions(target_w, target_h, require_multiple=False)
        if file_id is not None and (not isinstance(file_id, str) or not file_id.strip()):
            raise ValueError("file_id must be a non-empty string when provided")
        if not isinstance(force_reprocess, bool):
            raise TypeError("force_reprocess must be a boolean")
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
    _require_endpoint_auth(_credentials)
    if not isinstance(job_id, str) or not job_id.strip() or len(job_id) > 200:
        raise HTTPException(status_code=422, detail="job_id is invalid")
    try:
        call = modal.FunctionCall.from_id(job_id)
        result = call.get(timeout=0)
    except TimeoutError:
        return {"status": "running", "job_id": job_id}
    except Exception as exc:
        logger.exception("Drive job lookup failed for %s", job_id)
        raise HTTPException(status_code=404, detail="job not found") from exc
    return {"status": "succeeded", "job_id": job_id, "result": result}


# -----------------------------
# 4. Native Modal FastMCP Server (Replaces Render)
# -----------------------------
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
    width: int = 1024,
    height: int = 1024,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    seed: int | None = None,
) -> MCPImage | str:
    """Generate an image using FLUX.2-klein-4B on Modal A10G GPU."""
    try:
        _validate_prompt(prompt)
        _validate_dimensions(width, height, max_side=2048)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer")
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int):
            raise TypeError("num_inference_steps must be an integer")
        if not 1 <= num_inference_steps <= MAX_INFERENCE_STEPS:
            raise ValueError(
                f"num_inference_steps must be between 1 and {MAX_INFERENCE_STEPS}"
            )
        if isinstance(guidance_scale, bool) or not isinstance(guidance_scale, (int, float)):
            raise TypeError("guidance_scale must be a number")
        if not math.isfinite(float(guidance_scale)) or not 0.0 <= float(guidance_scale) <= MAX_GUIDANCE_SCALE:
            raise ValueError(
                f"guidance_scale must be between 0 and {MAX_GUIDANCE_SCALE}"
            )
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
        return MCPImage(data=image_bytes, format="png")
    except Exception as exc:
        logger.exception("MCP generate_image failed")
        return f"Error generating image: {exc}"


@mcp.tool()
async def start_drive_processing(
    target_w: int = 1080,
    target_h: int = 2340,
    file_id: str | None = None,
    force_reprocess: bool = False,
) -> str:
    """Queue an asynchronous Google Drive batch smart-crop job (YOLOv8n-pose on T4 GPU)."""
    try:
        _validate_dimensions(target_w, target_h, require_multiple=False)
        if file_id is not None and (not isinstance(file_id, str) or not file_id.strip()):
            raise ValueError("file_id must be a non-empty string when provided")
        if not isinstance(force_reprocess, bool):
            raise TypeError("force_reprocess must be a boolean")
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
    try:
        call = modal.FunctionCall.from_id(job_id.strip())
        result = await call.get.aio(timeout=0)
        return json.dumps(
            {"status": "succeeded", "job_id": job_id.strip(), "result": result},
            indent=2,
        )
    except TimeoutError:
        return json.dumps({"status": "running", "job_id": job_id.strip()}, indent=2)
    except Exception as exc:
        logger.exception("MCP get_drive_processing_status failed for %s", job_id)
        return f"Error checking job status: {exc}"


class _MCPPathTokenMiddleware(BaseHTTPMiddleware):
    """Authenticate MCP requests using MCP_PATH_TOKEN in URL path (/mcp/<token>) or Bearer header."""

    async def dispatch(self, request: Request, call_next):
        if request.url.path == "/health":
            return JSONResponse(
                {
                    "status": "healthy",
                    "service": "gpualchemy-mcp",
                    "mcp_path_token_configured": bool(os.getenv("MCP_PATH_TOKEN")),
                }
            )

        expected = os.getenv("MCP_PATH_TOKEN")
        if not expected:
            return JSONResponse(
                {"detail": "MCP_PATH_TOKEN is not configured on Modal"},
                status_code=503,
            )

        prefix = f"/mcp/{expected}"
        if request.url.path == prefix or request.url.path.startswith(f"{prefix}/"):
            suffix = request.url.path[len(prefix) :] or "/"
            request.scope["path"] = f"/mcp{suffix}" if suffix != "/" else "/mcp"
            request.scope["raw_path"] = request.scope["path"].encode("utf-8")
            return await call_next(request)

        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer ") and hmac.compare_digest(
            auth_header[7:], expected
        ):
            return await call_next(request)

        return JSONResponse({"detail": "Unauthorized"}, status_code=401)


def create_mcp_asgi_app():
    mcp_http = mcp.http_app(path="/mcp")
    mcp_http.add_middleware(_MCPPathTokenMiddleware)
    return mcp_http


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("modal-endpoint-auth")],
    scaledown_window=120,
)
@modal.asgi_app()
def mcp_web():
    """Native Modal ASGI gateway exposing FastMCP at /mcp/<MCP_PATH_TOKEN>."""
    return create_mcp_asgi_app()


@app.local_entrypoint()
def main():
    print("GPUAlchemy ready (Native Modal MCP + Direct GPU Workers).")
    print("Deploy: modal deploy app.py")
    print("Secrets required:")
    print("  - google-drive (GOOGLE_OAUTH_TOKEN_JSON, INPUT_FOLDER_ID, OUTPUT_FOLDER_ID)")
    print("  - modal-endpoint-auth (MODAL_ENDPOINT_TOKEN, MCP_PATH_TOKEN)")
    print("  - huggingface (HF_TOKEN)")
    print("MCP URL: https://vijender935--gpualchemy-mcp-web.modal.run/mcp/<MCP_PATH_TOKEN>")
