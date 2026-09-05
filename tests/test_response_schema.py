from app.schemas.response import AnalysisResponse


def test_analysis_response_structure():
    response = AnalysisResponse(
        success=True,
        answer="Test analysis",
        analysis={
            "task": "vqa",
            "land_cover": {},
            "vegetation": {},
            "gis": {
                "image_width": 700,
                "image_height": 475,
                "image_format": "JPEG",
                "image_mode": "RGB",
            },
            "ai": {
                "status": "not_connected",
            },
            "vis": {
                "status": "not_connected",
            },
            "geospatial": {},
        },
        metadata={
            "filename": "test.jpg",
            "question": "Is there vegetation?",
            "file_size_bytes": 1000,
        },
    )

    assert response.success is True
    assert response.analysis.task == "vqa"
    assert response.analysis.gis.image_width == 700
    assert response.analysis.ai.status == "not_connected"
    assert response.analysis.vis.status == "not_connected"


def test_service_result_defaults():
    response = AnalysisResponse(
        success=True,
        answer="Test",
        analysis={
            "task": "general_analysis",
            "gis": {},
            "ai": {"status": "not_connected"},
            "vis": {"status": "not_connected"},
        },
        metadata={},
    )

    assert response.analysis.ai.result is None
    assert response.analysis.ai.confidence is None
    assert response.analysis.ai.evidence == []


def test_response_serialization():
    response = AnalysisResponse(
        success=True,
        answer="Test",
        analysis={
            "task": "vqa",
            "gis": {},
            "ai": {"status": "not_connected"},
            "vis": {"status": "not_connected"},
        },
        metadata={},
    )

    data = response.model_dump()

    assert data["success"] is True
    assert data["analysis"]["task"] == "vqa"