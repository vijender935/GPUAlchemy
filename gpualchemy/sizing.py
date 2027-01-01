from .config import GENERATION_SIDE_MULTIPLE


def round_up_to_multiple(value: int, multiple: int = GENERATION_SIDE_MULTIPLE) -> int:
    if multiple <= 0:
        raise ValueError("multiple must be positive")
    return ((int(value) + multiple - 1) // multiple) * multiple


def plan_generation_size(
    width: int,
    height: int,
    *,
    multiple: int = GENERATION_SIDE_MULTIPLE,
) -> tuple[int, int]:
    """Return a model-legal size that is at least the requested width and height."""
    return round_up_to_multiple(width, multiple), round_up_to_multiple(height, multiple)


def fit_exact_size(image, width: int, height: int):
    """Scale to cover the target box, then center-crop to the exact requested size."""
    from PIL import Image

    if image.mode not in {"RGB", "RGBA"}:
        image = image.convert("RGB")
    if image.size == (width, height):
        return image

    src_w, src_h = image.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError("generated image has invalid dimensions")

    scale = max(width / src_w, height / src_h)
    resized_w = max(width, round(src_w * scale))
    resized_h = max(height, round(src_h * scale))
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    resized = image.resize((resized_w, resized_h), resampling)
    left = max(0, (resized_w - width) // 2)
    top = max(0, (resized_h - height) // 2)
    cropped = resized.crop((left, top, left + width, top + height))
    if cropped.size != (width, height):
        raise RuntimeError(
            f"failed to fit image to {width}x{height}; got {cropped.size[0]}x{cropped.size[1]}"
        )
    return cropped
