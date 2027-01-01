import math

from .config import (
    GENERATION_MAX_SIDE,
    GENERATION_SIDE_MULTIPLE,
    MAX_GENERATION_PIXELS,
    MAX_GUIDANCE_SCALE,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_INFERENCE_STEPS,
    MAX_PROMPT_LENGTH,
)


def validate_dimensions(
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
    if require_multiple and (
        width % GENERATION_SIDE_MULTIPLE or height % GENERATION_SIDE_MULTIPLE
    ):
        raise ValueError(f"width and height must be multiples of {GENERATION_SIDE_MULTIPLE}")
    if width * height > 16_000_000:
        raise ValueError("requested image is too large")


def validate_generation_dimensions(width: int, height: int) -> None:
    validate_dimensions(
        width,
        height,
        max_side=GENERATION_MAX_SIDE,
        require_multiple=False,
    )
    if width * height > MAX_GENERATION_PIXELS:
        raise ValueError("requested image is too large")


def validate_prompt(prompt: str) -> None:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise ValueError(f"prompt must be at most {MAX_PROMPT_LENGTH} characters")


def validate_generation(prompt, width, height, num_inference_steps, guidance_scale, seed) -> None:
    validate_prompt(prompt)
    validate_generation_dimensions(width, height)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("seed must be an integer")
    if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int):
        raise TypeError("num_inference_steps must be an integer")
    if not 1 <= num_inference_steps <= MAX_INFERENCE_STEPS:
        raise ValueError(f"num_inference_steps must be between 1 and {MAX_INFERENCE_STEPS}")
    if isinstance(guidance_scale, bool) or not isinstance(guidance_scale, (int, float)):
        raise TypeError("guidance_scale must be a number")
    if (
        not math.isfinite(float(guidance_scale))
        or not 0.0 <= float(guidance_scale) <= MAX_GUIDANCE_SCALE
    ):
        raise ValueError(f"guidance_scale must be between 0 and {MAX_GUIDANCE_SCALE}")


def validate_drive_request(target_w, target_h, file_id, force_reprocess) -> None:
    validate_dimensions(target_w, target_h, require_multiple=False)
    if file_id is not None and (not isinstance(file_id, str) or not file_id.strip()):
        raise ValueError("file_id must be a non-empty string when provided")
    if not isinstance(force_reprocess, bool):
        raise TypeError("force_reprocess must be a boolean")


def validate_image_array(img) -> None:
    height, width = img.shape[:2]
    if height <= 0 or width <= 0 or height > MAX_IMAGE_SIDE or width > MAX_IMAGE_SIDE:
        raise ValueError("image dimensions exceed the allowed limit")
    if height * width > MAX_IMAGE_PIXELS:
        raise ValueError("image pixel count exceeds the allowed limit")
