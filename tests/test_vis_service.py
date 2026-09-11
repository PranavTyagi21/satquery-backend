import io

from PIL import Image

from app.services.vis_service import(
    run_visual_analysis,
    run_change_detection,
)

def create_test_image(color, size=(100, 100)):
    """
    Create a simple in-memory RGB image for testing.
    """
    image = Image.new("RGB", size, color)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return buffer


def test_green_image_detects_vegetation():
    image = create_test_image((0, 180, 0))

    result = run_visual_analysis(
        image=image,
        task="general_analysis",
        question="Is there vegetation?",
    )

    assert result["status"] == "success"
    assert result["result"]["image_statistics"]["width"] == 100
    assert result["result"]["image_statistics"]["height"] == 100

    vegetation = result["result"]["land_features"]["vegetation"]

    assert vegetation["detected"] is True
    assert vegetation["estimated_coverage_percentage"] > 0


def test_blue_image_detects_water():
    image = create_test_image((0, 0, 200))

    result = run_visual_analysis(
        image=image,
        task="vqa",
        question="Is there water?",
    )

    assert result["status"] == "success"

    water = result["result"]["land_features"]["water"]

    assert water["detected"] is True
    assert water["estimated_coverage_percentage"] > 0


def test_brown_image_detects_barren_soil():
    image = create_test_image((150, 100, 50))

    result = run_visual_analysis(
        image=image,
        task="general_analysis",
        question="Is there barren land?",
    )

    assert result["status"] == "success"

    barren = result["result"]["land_features"]["barren_soil"]

    assert barren["detected"] is True
    assert barren["estimated_coverage_percentage"] > 0


def test_grey_image_detects_built_up_visual():
    image = create_test_image((120, 120, 120))

    result = run_visual_analysis(
        image=image,
        task="general_analysis",
        question="Is there an urban area?",
    )

    assert result["status"] == "success"

    built_up = result["result"]["land_features"]["built_up_visual"]

    assert built_up["detected"] is True
    assert built_up["estimated_coverage_percentage"] > 0


def test_image_statistics():
    image = create_test_image((100, 150, 50), size=(200, 100))

    result = run_visual_analysis(
        image=image,
        task="captioning",
        question="Describe this image.",
    )

    assert result["status"] == "success"

    statistics = result["result"]["image_statistics"]

    assert statistics["width"] == 200
    assert statistics["height"] == 100
    assert statistics["aspect_ratio"] == 2.0
    assert statistics["mode"] == "RGB"


def test_visual_analysis_contains_evidence():
    image = create_test_image((0, 180, 0))

    result = run_visual_analysis(
        image=image,
        task="general_analysis",
        question="Analyze this image.",
    )

    assert result["status"] == "success"
    assert isinstance(result["evidence"], list)
    assert len(result["evidence"]) > 0


def test_visual_analysis_contains_confidence():
    image = create_test_image((0, 180, 0))

    result = run_visual_analysis(
        image=image,
        task="general_analysis",
        question="Analyze this image.",
    )

    assert result["status"] == "success"
    assert result["confidence"] is not None
    assert 0.0 <= result["confidence"] <= 1.0


def test_invalid_image_returns_error():
    invalid_image = io.BytesIO(b"this is not a valid image")

    result = run_visual_analysis(
        image=invalid_image,
        task="general_analysis",
        question="Analyze this image.",
    )

    assert result["status"] == "error"
    assert result["result"] is None
    assert result["confidence"] is None

def test_change_detection_no_change():
    before = create_test_image((100, 100, 100))
    after = create_test_image((100, 100, 100))

    result = run_change_detection(
        before_image=before,
        after_image=after,
        question="Did anything change?",
    )

    assert result["status"] == "success"
    assert result["result"]["change_detected"] is False
    assert result["result"]["changed_area_percentage"] == 0.0
    assert result["result"]["changed_pixels"] == 0


def test_change_detection_detects_change():
    before = create_test_image((100, 100, 100))
    after = create_test_image((200, 200, 200))

    result = run_change_detection(
        before_image=before,
        after_image=after,
        question="Did anything change?",
    )

    assert result["status"] == "success"
    assert result["result"]["change_detected"] is True
    assert result["result"]["changed_area_percentage"] == 100.0
    assert result["result"]["changed_pixels"] == 10000


def test_change_detection_handles_different_image_sizes():
    before = create_test_image((100, 100, 100), size=(100, 100))
    after = create_test_image((200, 200, 200), size=(50, 50))

    result = run_change_detection(
        before_image=before,
        after_image=after,
        question="Compare these images.",
    )

    assert result["status"] == "success"
    assert result["result"]["change_detected"] is True
    assert result["result"]["image_size"]["width"] == 100
    assert result["result"]["image_size"]["height"] == 100


def test_change_detection_contains_evidence():
    before = create_test_image((100, 100, 100))
    after = create_test_image((200, 200, 200))

    result = run_change_detection(
        before_image=before,
        after_image=after,
    )

    assert result["status"] == "success"
    assert isinstance(result["evidence"], list)
    assert len(result["evidence"]) > 0


def test_change_detection_invalid_image():
    before = create_test_image((100, 100, 100))
    after = io.BytesIO(b"not a valid image")

    result = run_change_detection(
        before_image=before,
        after_image=after,
    )

    assert result["status"] == "error"
    assert result["result"] is None