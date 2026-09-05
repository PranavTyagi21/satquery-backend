def run_gis_analysis(image, task, parameters=None):
    """
    Interface for the GIS/geospatial analysis module.

    This is currently a placeholder. The actual GIS processing
    can be connected here later.
    """

    parameters = parameters or {}

    return {
        "status": "not_connected",
        "result": None,
        "confidence": None,
        "evidence": [],
        "metadata": {
            "task": task,
            "parameters": parameters,
        },
    }