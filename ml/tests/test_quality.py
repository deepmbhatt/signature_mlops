from PIL import Image, ImageDraw

from signature_mlops.ml.src.quality import assess_quality


def test_blank_image_is_invalid() -> None:
    report = assess_quality(Image.new("L", (200, 100), 255))
    assert report.status == "invalid"
    assert "no_signature_detected" in report.reason_codes


def test_signature_foreground_is_detected() -> None:
    image = Image.new("L", (200, 100), 255)
    ImageDraw.Draw(image).line((20, 50, 180, 55), fill=0, width=3)
    assert "no_signature_detected" not in assess_quality(image).reason_codes
