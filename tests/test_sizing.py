import io
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpualchemy.sizing import fit_exact_size, plan_generation_size, round_up_to_multiple


def test_round_up_to_multiple_of_16():
    assert round_up_to_multiple(1080) == 1088
    assert round_up_to_multiple(2340) == 2352
    assert round_up_to_multiple(1024) == 1024
    assert round_up_to_multiple(944) == 944


def test_plan_generation_size_for_phone_wallpaper():
    assert plan_generation_size(1080, 2340) == (1088, 2352)
    assert plan_generation_size(944, 2048) == (944, 2048)
    assert plan_generation_size(1024, 1024) == (1024, 1024)


def test_fit_exact_size_upsamples_half_resolution_output():
    source = Image.new("RGB", (472, 1024), color=(12, 34, 56))
    fitted = fit_exact_size(source, 944, 2048)
    assert fitted.size == (944, 2048)


def test_fit_exact_size_crops_rounded_generation_to_requested_size():
    source = Image.new("RGB", (1088, 2352), color=(200, 10, 10))
    fitted = fit_exact_size(source, 1080, 2340)
    assert fitted.size == (1080, 2340)


def test_fit_exact_size_png_roundtrip_keeps_requested_dimensions():
    source = Image.new("RGB", (1088, 2352), color=(1, 2, 3))
    fitted = fit_exact_size(source, 1080, 2340)
    buf = io.BytesIO()
    fitted.save(buf, format="PNG")
    buf.seek(0)
    with Image.open(buf) as decoded:
        assert decoded.size == (1080, 2340)
