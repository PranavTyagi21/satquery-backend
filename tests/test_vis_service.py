def run_visual_analysis(image, task, question=None):
    """
    Interface for the VIS/CV module.

    The actual computer-vision pipeline will be integrated here later.
    """

    return {
        "task": task,
        "status": "not_connected",
        "result": None,
        "confidence": None,
        "evidence": [],
    }