from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.main import app


def signature_image() -> bytes:
    image = Image.new("L", (240, 100), 255)
    ImageDraw.Draw(image).line((20, 45, 210, 60), fill=0, width=4)
    output = BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def test_enrollment_verification_feedback_flow() -> None:
    with TestClient(app) as client:
        person = client.post(
            "/api/v1/persons", json={"person_id": "P001", "display_name": "Person One"}
        ).json()
        enrolled = client.post(
            f"/api/v1/persons/{person['id']}/signatures",
            files={"file": ("reference.png", signature_image(), "image/png")},
        )
        assert enrolled.status_code == 201, enrolled.text
        profile = client.get(f"/api/v1/persons/{person['id']}/verification-profile")
        assert profile.status_code == 200, profile.text
        assert profile.json()["reference_count"] == 1
        recalculated = client.post(
            f"/api/v1/persons/{person['id']}/verification-profile/recalculate"
        )
        assert recalculated.json()["profile_version"] == 2
        verification = client.post(
            "/api/v1/verifications",
            params={"person_id": person["id"]},
            files={"file": ("query.png", signature_image(), "image/png")},
        )
        assert verification.status_code == 201, verification.text
        assert verification.json()["threshold_source"] == "global_fallback"
        assert verification.json()["profile_version"] == 2
        assert (
            verification.json()["global_threshold_decision"]
            == verification.json()["adaptive_threshold_decision"]
        )
        feedback = client.post(
            f"/api/v1/verifications/{verification.json()['id']}/feedback",
            json={"correctness": "correct", "actual_label": "genuine"},
        )
        assert feedback.status_code == 201


def test_blank_reference_is_rejected() -> None:
    with TestClient(app) as client:
        person = client.post(
            "/api/v1/persons", json={"person_id": "BLANK", "display_name": "Blank"}
        ).json()
        blank = BytesIO()
        Image.new("L", (200, 100), 255).save(blank, "PNG")
        response = client.post(
            f"/api/v1/persons/{person['id']}/signatures",
            files={"file": ("blank.png", blank.getvalue(), "image/png")},
        )
        assert response.status_code == 422
