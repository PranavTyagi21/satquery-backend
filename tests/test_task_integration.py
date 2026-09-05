from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


client = TestClient(app)


def create_test_image():
    image = Image.new("RGB", (100, 100), "green")

    image_bytes = BytesIO()
    image.save(image_bytes, format="JPEG")
    image_bytes.seek(0)

    return image_bytes


def analyze(question):
    image_bytes = create_test_image()

    return client.post(
        "/analyze",
        files={
            "image": (
                "test_satellite.jpg",
                image_bytes,
                "image/jpeg",
            )
        },
        data={
            "question": question,
        },
    )


def test_vqa_task_integration():
    response = analyze("Is there water in this image?")

    assert response.status_code == 200
    assert response.json()["analysis"]["task"] == "vqa"


def test_captioning_task_integration():
    response = analyze("Describe this satellite image")

    assert response.status_code == 200
    assert response.json()["analysis"]["task"] == "captioning"


def test_change_detection_task_integration():
    response = analyze("What changed between these images?")

    assert response.status_code == 200
    assert response.json()["analysis"]["task"] == "change_detection"


def test_ndvi_task_integration():
    response = analyze("Calculate the NDVI for this image")

    assert response.status_code == 200
    assert response.json()["analysis"]["task"] == "ndvi"