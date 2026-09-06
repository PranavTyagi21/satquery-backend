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

def test_ndvi_multispectral_raster(tmp_path):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    raster_path = tmp_path / "multispectral.tif"

    data = np.zeros((8, 10, 10), dtype="uint16")

    # Band 4 = Red
    data[3] = 100

    # Band 8 = NIR
    data[7] = 300

    profile = {
        "driver": "GTiff",
        "height": 10,
        "width": 10,
        "count": 8,
        "dtype": "uint16",
        "crs": "EPSG:4326",
        "transform": from_origin(0, 10, 1, 1),
    }

    with rasterio.open(raster_path, "w", **profile) as dst:
        dst.write(data)

    result = run_gis_analysis(
        str(raster_path),
        "ndvi",
        {
            "red_path": str(raster_path),
            "nir_path": str(raster_path),
            "red_band": 4,
            "nir_band": 8,
            "output_dir": str(tmp_path),
        },
    )

    assert result["status"] == "success"
    assert result["result"]["average_ndvi"] == 0.5
def test_general_analysis_metadata():
    result = run_gis_analysis(
        "../data/B04.tiff",
        "general_analysis"
    )

    assert result["status"] == "success"
    assert result["result"]["crs"] == "EPSG:4326"
    assert "bounds" in result["result"]
    assert "transform" in result["result"]
    assert "band_descriptions" in result["result"]
    assert "tags" in result["result"]

def test_ndvi_without_required_bands():
    result = run_gis_analysis(
        "../data/sample.tif",
        "ndvi",
        {}
    )

    assert result["status"] == "insufficient_data"
    assert result["result"] is None