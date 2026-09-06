from app.services.ndvi import calculate_ndvi
import rasterio


def _get_raster_source(image):
    if hasattr(image, "file"):
        image.file.seek(0)
        return image.file

    return image


def run_gis_analysis(image, task, parameters=None):
    """
    Run GIS/geospatial analysis for the requested task.
    """

    parameters = parameters or {}

    # -------------------------
    # NDVI ANALYSIS
    # -------------------------
    if task == "ndvi":
        red_path = parameters.get("red_path")
        nir_path = parameters.get("nir_path")

        if not red_path or not nir_path:
            return {
                "status": "insufficient_data",
                "result": None,
                "confidence": None,
                "evidence": [],
                "metadata": {
                    "task": task,
                    "message": (
                        "Red and NIR paths are required "
                        "for NDVI analysis."
                    ),
                },
            }

        try:
            result = calculate_ndvi(
                red_path,
                nir_path,
                output_dir=parameters.get(
                    "output_dir",
                    "outputs",
                ),
                red_band=parameters.get(
                    "red_band",
                    4,
                ),
                nir_band=parameters.get(
                    "nir_band",
                    8,
                ),
            )

        except (FileNotFoundError, ValueError) as e:
            return {
                "status": "insufficient_data",
                "result": None,
                "confidence": None,
                "evidence": [],
                "metadata": {
                    "task": task,
                    "message": str(e),
                },
            }

        return {
            "status": "success",
            "result": result,
            "confidence": None,
            "evidence": [
                "NDVI calculated from Red and NIR bands."
            ],
            "metadata": {
                "task": task,
            },
        }

    # -------------------------
    # CHANGE DETECTION
    # -------------------------
    if task == "change_detection":
        return {
            "status": "not_supported",
            "result": None,
            "confidence": None,
            "evidence": [],
            "metadata": {
                "task": task,
                "message": (
                    "Change detection requires two "
                    "comparable images from different "
                    "time periods."
                ),
            },
        }

    # -------------------------
    # GENERAL GIS ANALYSIS
    # -------------------------
    if task == "general_analysis":
        try:
            with rasterio.open(
                _get_raster_source(image)
            ) as src:
                result = {
                    "width": src.width,
                    "height": src.height,
                    "bands": src.count,
                    "crs": str(src.crs),
                    "resolution": src.res,
                    "data_type": src.dtypes[0],
                    "bounds": {
                        "left": src.bounds.left,
                        "bottom": src.bounds.bottom,
                        "right": src.bounds.right,
                        "top": src.bounds.top,
                    },
                    "transform": list(src.transform),
                    "band_descriptions": list(
                        src.descriptions
                    ),
                    "tags": src.tags(),
                }

            return {
                "status": "success",
                "result": result,
                "confidence": None,
                "evidence": [
                    "Raster metadata extracted "
                    "from the input image."
                ],
                "metadata": {
                    "task": task,
                },
            }

        except Exception as e:
            return {
                "status": "invalid_input",
                "result": None,
                "confidence": None,
                "evidence": [],
                "metadata": {
                    "task": task,
                    "message": str(e),
                },
            }

    # -------------------------
    # UNKNOWN TASK
    # -------------------------
    return {
        "status": "unsupported_task",
        "result": None,
        "confidence": None,
        "evidence": [],
        "metadata": {
            "task": task,
            "message": "GIS does not support this task.",
        },
    }