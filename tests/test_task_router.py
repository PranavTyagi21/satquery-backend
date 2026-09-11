from app.services.task_router import detect_task


def test_change_detection_task():
    assert detect_task("What changed between these images?") == {
        "task": "change_detection",
        "services": ["vis", "gis"],
    }


def test_ndvi_task():
    assert detect_task("Calculate the NDVI for this image") == {
        "task": "ndvi",
        "services": ["gis"],
    }


def test_captioning_task():
    assert detect_task("Describe this satellite image") == {
        "task": "captioning",
        "services": ["ai", "vis"],
    }


def test_vqa_task():
    assert detect_task("Is there water in this image?") == {
        "task": "vqa",
        "services": ["vis", "ai"],
    }


def test_general_analysis_task():
    assert detect_task("Analyze this satellite image") == {
        "task": "general_analysis",
        "services": ["ai", "vis", "gis"],
    }