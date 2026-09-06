from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


client = TestClient(app)


def test_analyze_image():
    # Create a small valid JPEG image in memory
    image = Image.new("RGB", (100, 100), "green")

    image_bytes = BytesIO()
    image.save(image_bytes, format="JPEG")
    image_bytes.seek(0)

    response = client.post(
        "/analyze",
        files={
            "image": (
                "test_satellite.jpg",
                image_bytes,
                "image/jpeg",
            )
        },
        data={
            "question": "Is there vegetation in this image?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert "answer" in data
    assert "analysis" in data
    assert "metadata" in data

    assert "land_cover" in data["analysis"]
    assert "vegetation" in data["analysis"]
    assert "gis" in data["analysis"]

    assert data["metadata"]["filename"] == "test_satellite.jpg"
    assert data["metadata"]["question"] == "Is there vegetation in this image?"
    assert data["metadata"]["file_size_bytes"] > 0


def test_analyze_missing_question():
    image = Image.new("RGB", (100, 100), "green")

    image_bytes = BytesIO()
    image.save(image_bytes, format="JPEG")
    image_bytes.seek(0)

    response = client.post(
        "/analyze",
        files={
            "image": (
                "test_satellite.jpg",
                image_bytes,
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 422

def test_analyze_missing_image():
    response = client.post(
        "/analyze",
        data={
            "question": "Is there vegetation in this image?"
        },
    )

    assert response.status_code == 422

def test_analyze_invalid_file_type():
    response = client.post(
        "/analyze",
        files={
            "image": (
                "test.txt",
                b"This is not an image.",
                "text/plain",
            )
        },
        data={
            "question": "Is there vegetation in this image?"
        },
    )

    assert response.status_code == 400

def test_analyze_file_too_large():
    large_file = b"0" * (10 * 1024 * 1024 + 1)

    response = client.post(
        "/analyze",
        files={
            "image": (
                "large_image.jpg",
                large_file,
                "image/jpeg",
            )
        },
        data={
            "question": "Is there vegetation in this image?"
        },
    )

    assert response.status_code == 400

def test_analyze_includes_service_results():
    image = Image.new("RGB", (100, 100), "green")

    image_bytes = BytesIO()
    image.save(image_bytes, format="JPEG")
    image_bytes.seek(0)

    response = client.post(
        "/analyze",
        files={
            "image": (
                "test_satellite.jpg",
                image_bytes,
                "image/jpeg",
            )
        },
        data={
            "question": "Is there vegetation in this image?"
        },
    )

    assert response.status_code == 200

    data = response.json()
    analysis = data["analysis"]

    assert "ai" in analysis
    assert "vis" in analysis
    assert "geospatial" in analysis

    assert analysis["ai"]["status"] == "not_connected"
    assert analysis["vis"]["status"] == "not_connected"
    assert analysis["geospatial"]["status"] == "unsupported_task"