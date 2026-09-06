from app.services.gis_service import run_gis_analysis


def test_ndvi_insufficient_data():
    result = run_gis_analysis(
        None,
        "ndvi",
        {}
    )

    assert result["status"] == "insufficient_data"
    assert result["result"] is None


def test_change_detection_not_supported():
    result = run_gis_analysis(
        None,
        "change_detection",
        {}
    )

    assert result["status"] == "not_supported"


def test_general_analysis():
    result = run_gis_analysis(
        "../data/B04.tiff",
        "general_analysis"
    )

    assert result["status"] == "success"
    assert result["result"]["width"] == 1250
    assert result["result"]["height"] == 1020
    assert result["result"]["bands"] == 1


def test_unknown_task():
    result = run_gis_analysis(
        None,
        "random_task",
        {}
    )

    assert result["status"] == "unsupported_task"