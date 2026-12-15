"""YOLO pose based smart crop. Knows nothing about Drive."""

import logging
import os
from pathlib import Path

from .validation import validate_image_array

logger = logging.getLogger(__name__)
_pose_model = None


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


def smart_crop(img, target_w=1080, target_h=2340):
    """Return (success, mode, cropped_bgr_image, message)."""
    import cv2
    import numpy as np

    validate_image_array(img)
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

    if len(kpts) < 17:
        return False, None, None, "Insufficient keypoints"

    # Only trust keypoints the model is reasonably confident about
    visible = confs > 0.5
    hip_ys = [kpts[i][1] for i in (11, 12) if visible[i]]
    shoulder_xs = [kpts[i][0] for i in (5, 6) if visible[i]]

    face_y = int(kpts[0][1]) if visible[0] else h // 6
    midriff_y = int(sum(hip_ys) / len(hip_ys)) if hip_ys else h // 2
    center_x = int(sum(shoulder_xs) / len(shoulder_xs)) if shoulder_xs else w // 2

    mode = "closeup"
    if any(visible[i] for i in (13, 14, 15, 16)):
        mode = "portrait"
    elif hip_ys and visible[0]:
        body_ratio = h / max(midriff_y - face_y + 1, 1)
        if body_ratio >= 3.0:
            mode = "portrait"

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

    cropped = img[ymin : ymin + crop_h, xmin : xmin + crop_w]
    if cropped.size == 0:
        return False, None, None, "Crop failed"

    final = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    sharpen_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(final, -1, sharpen_kernel)
    final = cv2.addWeighted(final, 1.0 - sharp_blend, sharpened, sharp_blend, 0)

    noise = np.random.normal(0, noise_level, final.shape)
    final = np.clip(final.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return True, mode, final, f"Processed with {mode} mode"
